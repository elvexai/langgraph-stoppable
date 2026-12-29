"""Runs the examples in the docs."""

import asyncio
import re
import runpy
import sys
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START
from langgraph.graph import MessagesState, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import interrupt

from fakes import Scripted, ai, problem, tc
from helpers import CONFIG, until
from langgraph_stoppable import Stop, ThreadBusy, aopen_interrupts, aresume, astop, current_stop, mark_of, stopped
from langgraph_stoppable.middleware import RepairMiddleware, StoppableMiddleware, deepagents_middleware
from test_providers import CASES, Server

sys.path.append(str(Path(__file__).parent.parent.parent / "docs"))

from examples import (
    agent,
    approvals,
    background_tasks,
    custom_graph,
    emails,
    queueing,
    repair,
    shutdown,
    subagents,
    sync,
    sync_tools,
    tokens,
    web,
)

DOCS = Path(__file__).parent.parent.parent / "docs"


def build_agent(model, tools, saver):
    return create_agent(model, tools, middleware=[StoppableMiddleware(saver)], checkpointer=saver)


def test_getting_started(monkeypatch, capsys):
    story = ai(" ".join(f"word{i}" for i in range(2000)))
    model = Scripted(turns=[story, ai("It was word something.")], seen=[], delay=0.005)
    monkeypatch.setattr("langchain.agents.factory.init_chat_model", lambda name: model)
    sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: sleep(min(seconds, 0.5)))  # the example waits 2 seconds
    runpy.run_path(str(DOCS / "examples/getting_started.py"), run_name="__main__")
    first, second = capsys.readouterr().out.split("--- next message ---")
    assert "word20 " in first and "word1999" not in first and "word something" in second
    assert "word20 " in model.seen[1][1].text  # the model knows what it had said


async def test_agent():
    turns = [ai(" ".join(f"word{i}" for i in range(2000))), ai("fine")]
    graph = build_agent(Scripted(turns=turns, seen=[], delay=0.005), [], InMemorySaver())
    seen = ""
    async for text in agent.send(graph, "1", "a", "hi"):
        seen += text
        if text.startswith("word20"):
            assert await agent.stop_run(graph, "1", "a")
    messages = (await graph.aget_state(CONFIG)).values["messages"]
    assert "word20" in messages[1].text and "word1999" not in seen
    assert "fine" in "".join([t async for t in agent.send(graph, "1", "b", "go on")])
    await asyncio.sleep(0.01)
    assert len(asyncio.all_tasks()) == 1  # nobody listens any more


async def test_counts_tokens(monkeypatch):
    counts, new = [], tokens.TokenCount
    monkeypatch.setattr(tokens, "TokenCount", lambda: counts.append(new()) or counts[-1])
    make, script, _ = CASES["responses"]
    async with Server() as server, asyncio.timeout(10), asyncio.TaskGroup() as group:
        graph = build_agent(make(server.url), [], InMemorySaver())
        events = list(script(1, []))
        server.reset([events], 999)
        assert await tokens.send(graph, "1", "hi", Stop()) == (5, 5), "what the provider said"
        text = (await graph.aget_state(CONFIG)).values["messages"][1].text
        server.reset([events], len(events) - 2)  # all of the text, but not the end
        control = Stop()
        run = group.create_task(tokens.send(graph, "2", "x" * 400, control))
        await until(lambda: len(counts) == 2 and sum(counts[1].output.values()) == len(text) / 4 > 0)
        control.stop()
        input, output = await run
    messages = (await graph.aget_state({"configurable": {"thread_id": "2"}})).values["messages"]
    assert messages[1].text == text and not messages[1].usage_metadata, "a stop loses the numbers"
    assert 100 <= input <= 110 and output == round(len(text) / 4)


async def test_counts_tokens_of_a_provider_that_sends_no_numbers():
    model = GenericFakeChatModel(messages=iter([ai("a complete reply")]), disable_streaming=True)
    graph = build_agent(model, [], InMemorySaver())
    input, output = await tokens.send(graph, "1", "hi", Stop())
    assert input > 0 and output == len("a complete reply") / 4


async def test_stop_before_the_run_begins():
    graph = build_agent(Scripted(turns=[ai("fine")], seen=[]), [], InMemorySaver())
    assert await agent.stop_run(graph, "1", "a") is False
    assert "fine" not in "".join([t async for t in agent.send(graph, "1", "a", "hi")])
    assert "fine" in "".join([t async for t in agent.send(graph, "1", "b", "go on")])


async def test_approvals():
    for build in (build_agent, custom_graph.build):
        model = Scripted(turns=[ai("", tc("pay", amount=1), tc("pay", amount=2)), ai("done")], seen=[])
        graph = build(model, [approvals.pay], InMemorySaver())
        await graph.ainvoke({"messages": [("user", "pay")]}, CONFIG, control=Stop())
        one, two = await approvals.get_approvals(graph, CONFIG)
        assert await approvals.decide(graph, CONFIG, two["id"], "yes", "a")
        assert not await approvals.decide(graph, CONFIG, two["id"], "yes", "b")
        await approvals.after_a_crash(graph, CONFIG, "c")
        assert await approvals.decide(graph, CONFIG, one["id"], "no", "d")
        messages = (await graph.aget_state(CONFIG)).values["messages"]
        assert [m.text for m in messages if m.type == "tool"] == ["The user said no.", "Paid 2."]


async def test_carry_on():
    model = Scripted(turns=[ai("one two three four five"), ai("done")], seen=[], delay=0.01)
    graph = custom_graph.build(model, [approvals.pay], InMemorySaver())
    run = asyncio.create_task(graph.ainvoke({"messages": [("user", "hi")]}, CONFIG, control=Stop()))
    await until(lambda: model.seen)
    run.cancel()
    await asyncio.wait([run])
    assert run.cancelled() and len(model.seen) == 1
    await approvals.after_a_crash(graph, CONFIG, "a")
    assert (await graph.aget_state(CONFIG)).values["messages"][-1].text == "done"


MAYBE = "This email may already have been sent. Ask the user to check."


class Crash(BaseException):
    pass


@pytest.mark.parametrize(
    ("dies", "sent", "result"),
    [("before", 1, "Sent."), ("sending", 0, MAYBE), ("in send", 1, MAYBE), ("sent", 1, "Sent.")],
)
@pytest.mark.parametrize("reply_lost", [False, True])
async def test_an_email_never_goes_out_twice(dies, sent, result, reply_lost):
    """The server dies at each point of the tool, and then the run goes on.

    With `durability="async"`, the model's reply can be lost too. The model is then asked again, and its call has a
    new id.
    """
    emails_sent, alive = [], {"yes": True}

    def die(at):
        if at == dies and not died:
            died.append(at)
            alive["yes"] = False
            raise Crash

    died: list[str] = []

    class Saver(InMemorySaver):
        async def aput(self, config, checkpoint, *args):
            if (
                reply_lost
                and not died
                and any(m.type == "ai" for m in checkpoint["channel_values"].get("messages", []))
            ):
                return {"configurable": {**config["configurable"], "checkpoint_id": checkpoint["id"]}}
            return await super().aput(config, checkpoint, *args)

        async def aput_writes(self, config, writes, *args, **kwargs):
            if alive["yes"] and not (reply_lost and not died and any(channel == "messages" for channel, _ in writes)):
                await super().aput_writes(config, writes, *args, **kwargs)

    class Store(InMemoryStore):
        async def aget(self, *args, **kwargs):
            die("before")
            return await super().aget(*args, **kwargs)

        async def aput(self, namespace, key, value, *args, **kwargs):
            await super().aput(namespace, key, value, *args, **kwargs)
            die(value["status"])

    async def send(invoice):
        emails_sent.append(invoice)
        die("in send")

    asks = [ai("", tc("email_invoice", invoice="7")) for _ in range(1 + reply_lost)]
    graph = build_agent(Scripted(turns=[*asks, ai("done")], seen=[]), [emails.invoice_tool(Store(), send)], Saver())
    with pytest.raises(Crash):
        await graph.ainvoke({"messages": [("user", "Send invoice 7.")]}, CONFIG, control=Stop())
    alive["yes"] = True
    await approvals.after_a_crash(graph, CONFIG, "b")
    messages = (await graph.aget_state(CONFIG)).values["messages"]
    assert died and len(emails_sent) == sent
    assert [m.text for m in messages[-2:]] == [result, "done"]


@pytest.mark.parametrize("new_message", [False, True])
async def test_after_a_crash_only_a_new_message_does_not_run_a_tool_again(new_message):
    ran, alive = [], {"yes": True}

    class Saver(InMemorySaver):
        async def aput_writes(self, *args, **kwargs):
            if alive["yes"]:
                await super().aput_writes(*args, **kwargs)

    @tool
    async def work() -> str:
        """Work."""
        ran.append(1)
        if len(ran) == 1:
            alive["yes"] = False
            raise Crash
        return "worked"

    graph = build_agent(Scripted(turns=[ai("", tc("work")), ai("done")], seen=[]), [work], Saver())
    with pytest.raises(Crash):
        await graph.ainvoke({"messages": [("user", "hi")]}, CONFIG, control=Stop())
    alive["yes"] = True
    if new_message:
        await graph.ainvoke({"messages": [("user", "go on")]}, CONFIG, control=Stop())
    else:
        await approvals.after_a_crash(graph, CONFIG, "b")
    [result] = [m for m in (await graph.aget_state(CONFIG)).values["messages"] if m.type == "tool"]
    assert (len(ran), result.text, mark_of(result)) == (
        (1, "Stopped before it finished. It may or may not have taken effect.", "unfinished")
        if new_message
        else (2, "worked", None)
    )


@pytest.mark.parametrize("stopped", [False, True])
async def test_shutdown(stopped):
    """The step that works ends, and another server goes on after it. Unless the user had stopped the run."""
    ran = []

    @tool
    async def slow() -> str:
        """Work."""
        ran.append(1)
        await asyncio.sleep(0.1)
        return "worked"

    later = AsyncMock()
    graph = build_agent(Scripted(turns=[ai("", tc("slow")), ai("done")], seen=[]), [slow], InMemorySaver())
    message = {"messages": [("user", "hi")]}
    run = asyncio.create_task(shutdown.run(graph, CONFIG, message, "a", later))
    await until(lambda: ran)
    shutdown.shut_down()
    if stopped:
        await astop(graph, CONFIG, run_id="a")
    await run
    later.assert_awaited_once_with(CONFIG)
    assert not shutdown.running
    await approvals.after_a_crash(graph, CONFIG, "b")
    texts = [m.text for m in (await graph.aget_state(CONFIG)).values["messages"]]
    assert ran == [1] and texts[-1] == ("[The user stopped you here.]" if stopped else "done")


MANY = "one two three four five six seven eight nine ten"
NOTE = "[The user stopped you here.]"
DONE = "<job>The export of 2025 is done: orders.csv</job>"


@pytest.mark.parametrize("when", ["the model writes", "a tool waits for it", "never, and it's collected"])
async def test_jobs_for_one_reply(when):
    """They end with the reply, also after a stop, and have the time to clean up."""
    log, go = [], asyncio.Event()

    async def export_orders(year: int) -> str:
        log.append("start")
        await go.wait()
        return "orders.csv"

    async def delete_file(year: int) -> None:
        await asyncio.sleep(0.2)
        log.append(f"deleted {year}")

    tools, send = background_tasks.for_one_reply(export_orders, delete_file)
    collect = ai("", tc("get_export", year=2025), tc("get_export", year=1))
    turns = [ai("", tc("start_export", year=2025)), ai(MANY) if when == "the model writes" else collect, ai("fine")]
    model = Scripted(turns=turns, seen=[], delay=0.01)
    graph = build_agent(model, tools, InMemorySaver())
    run = asyncio.create_task(send(graph, "1", "a", "hi"))
    await until(lambda: len(model.seen) == 2)
    await asyncio.sleep(0.05)
    if when.startswith("never"):
        go.set()
    else:
        await astop(graph, CONFIG, run_id="a")
    await run
    texts = [m.text for m in (await graph.aget_state(CONFIG)).values["messages"]]
    if when.startswith("never"):
        assert log == ["start"] and texts[-3:] == ["orders.csv", "You haven't started this export.", "fine"]
    else:
        assert log == ["start", "deleted 2025"] and texts[-1] == NOTE
    await send(graph, "1", "b", "go on")


def later(turns, more=()):
    """The agent of the second example. Each export waits for an event with its year."""
    model, steps = Scripted(turns=turns, seen=[], delay=0.01), {}

    async def export_orders(year: int) -> str:
        steps[year] = asyncio.Event()
        await steps[year].wait()
        assert not stopped() and current_stop() is None  # it isn't part of the run
        if year == 1:
            raise ValueError("secret")
        return "orders.csv"

    def build(tools):
        return build_agent(model, [*tools, *more], InMemorySaver())

    graph, queues, start_loop = background_tasks.for_later(export_orders, build)

    def say(text):
        queues["1"].messages.append(HumanMessage(text, id=text))
        start_loop("1")

    async def humans():
        messages = (await graph.aget_state(CONFIG)).values["messages"]
        assert not (p := problem(messages)), p
        return [m.text for m in messages if m.type == "human"]

    return model, graph, steps, queues["1"], say, humans


async def test_a_job_that_ends_later_or_fails():
    turns = [ai("", tc("start_export", year=2025), tc("start_export", year=1)), ai("started"), ai("one"), ai("two")]
    model, _, steps, _, say, humans = later(turns)
    say("a")
    await until(lambda: len(model.seen) == 2)
    await asyncio.sleep(0.05)
    steps[2025].set()
    await until(lambda: len(model.seen) == 3)
    steps[1].set()  # during that reply, so it comes right after it
    await until(lambda: len(model.seen) == 4)
    await asyncio.sleep(0.05)
    assert await humans() == ["a", DONE, "<job>The export of 1 failed: ValueError</job>"]


async def test_a_job_that_ends_after_a_stop():
    """It outlives the stop, and doesn't start the agent again."""
    model, graph, steps, queue, say, humans = later([ai("", tc("start_export", year=2025)), ai(MANY), ai("fine")])
    say("a")
    await until(lambda: len(model.seen) == 2)
    await queueing.stop_all(graph, CONFIG, queue)
    await asyncio.sleep(0.05)
    steps[2025].set()
    await until(lambda: queue.messages)
    await asyncio.sleep(0.05)
    assert len(model.seen) == 2
    say("b")
    await until(lambda: len(model.seen) == 4)
    await asyncio.sleep(0.05)
    assert await humans() == ["a", NOTE, DONE, "b"]


async def test_a_job_that_ends_during_an_approval():
    """It doesn't close the question."""
    turns = [ai("", tc("start_export", year=2025)), ai("", tc("pay", amount=1)), ai("paid"), ai("fine")]
    _, graph, steps, queue, say, humans = later(turns, [approvals.pay])
    say("a")
    await until(lambda: steps)
    for _ in range(200):
        if questions := await aopen_interrupts(graph, CONFIG):
            break
        await asyncio.sleep(0.01)
    steps[2025].set()
    await until(lambda: queue.messages)
    await asyncio.sleep(0.05)
    assert await aopen_interrupts(graph, CONFIG) == questions
    await graph.ainvoke(await aresume(graph, {questions[0].id: "yes"}, CONFIG), CONFIG, control=Stop())
    await queueing.send_all(graph, CONFIG, queue)
    assert await humans() == ["a", DONE]


async def test_queue(capsys):
    turns = [ai("one two three four five six"), ai("seven"), ai("eight")]
    graph = build_agent(Scripted(turns=turns, seen=[], delay=0.01), [], InMemorySaver())
    a, b, c = (HumanMessage(text, id=text) for text in "abc")
    queue = queueing.Queue([a, b])
    run = asyncio.create_task(queueing.send_all(graph, CONFIG, queue))
    await until(lambda: "two" in capsys.readouterr().out)
    await queueing.send_now(graph, CONFIG, queue, c)
    await run
    messages = (await graph.aget_state(CONFIG)).values["messages"]
    assert [m.text for m in messages if m.type == "human"] == ["a", "[The user stopped you here.]", "c", "b"]
    assert "six" not in messages[1].text and not queue.messages


async def test_a_queue_that_the_user_stops(capsys):
    turns = [ai("one two three four five six"), ai("seven")]
    graph = build_agent(Scripted(turns=turns, seen=[], delay=0.01), [], InMemorySaver())
    queue = queueing.Queue([HumanMessage(text, id=text) for text in "ab"])
    run = asyncio.create_task(queueing.send_all(graph, CONFIG, queue))
    await until(lambda: "two" in capsys.readouterr().out)
    await queueing.stop_all(graph, CONFIG, queue)
    await run
    assert [m.text for m in queue.messages] == ["b"] and "seven" not in capsys.readouterr().out
    await queueing.send_all(graph, CONFIG, queue)
    assert not queue.messages and "seven" in capsys.readouterr().out


async def test_a_queue_waits_for_a_decision():
    model = Scripted(turns=[ai("", tc("pay", amount=1)), ai("done"), ai("next")], seen=[])
    graph = build_agent(model, [approvals.pay], InMemorySaver())
    queue = queueing.Queue([HumanMessage(text, id=text) for text in "ab"])
    await queueing.send_all(graph, CONFIG, queue)
    [one] = await approvals.get_approvals(graph, CONFIG)
    assert await approvals.decide(graph, CONFIG, one["id"], "yes", "c") and len(queue.messages) == 1
    await queueing.send_all(graph, CONFIG, queue)
    assert (await graph.aget_state(CONFIG)).values["messages"][-1].text == "next"


@pytest.mark.parametrize("answer", ["yes", "no"])
async def test_approvals_with_langchains_middleware(answer, monkeypatch):
    ran = []

    @tool
    def quick(n: int) -> str:
        """Quick."""
        ran.append(n)
        return "ok"

    model = Scripted(turns=[ai("", tc("quick", n=1), tc("quick", n=2)), ai("done")], seen=[])
    saver = InMemorySaver()
    middleware = [HumanInTheLoopMiddleware(interrupt_on={"quick": True}), StoppableMiddleware(saver)]
    graph = create_agent(model, [quick], middleware=middleware, checkpointer=saver)
    await graph.ainvoke({"messages": [("user", "hi")]}, CONFIG, control=Stop())
    asked = []
    monkeypatch.setattr("builtins.input", lambda text: asked.append(text) or answer)
    decisions = await approvals.ask_about_tool_calls(graph, CONFIG)
    assert asked == [f"Run quick with {{'n': {n}}}? (yes or no) " for n in (1, 2)]
    await graph.ainvoke(await aresume(graph, decisions, CONFIG), CONFIG, control=Stop())
    assert sorted(ran) == ([1, 2] if answer == "yes" else [])


async def test_web():
    writes = asyncio.Event()
    model = Scripted(turns=[ai(LONG), ai("fine")], seen=[], delay=0.005, at=(20, writes.set))
    graph = build_agent(model, [], InMemorySaver())
    transport = httpx.ASGITransport(web.create_app(graph))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        reply = asyncio.create_task(client.post("/threads/1/messages", json={"run_id": "a", "text": "hi"}))
        await asyncio.wait_for(writes.wait(), 5)
        assert (await client.post("/threads/1/runs/a/stop")).status_code == 200
        text = (await asyncio.wait_for(reply, 3)).text
        assert text.startswith("one two") and len(text) < len(LONG) and "stopped" not in text
        assert (await client.post("/threads/1/messages", json={"run_id": "b", "text": "go on"})).text.strip() == "fine"


async def test_web_goes_on_when_the_page_is_closed():
    graph = build_agent(Scripted(turns=[ai("one two three four five")], seen=[], delay=0.02), [], InMemorySaver())
    [send] = [r for r in web.create_app(graph).routes if getattr(r, "name", "") == "send"]
    response = await send.endpoint("1", web.Message(run_id="a", text="hi"))
    assert (await anext(response.body_iterator)).strip() == "one"
    await response.body_iterator.aclose()  # as when the page is closed
    while len(asyncio.all_tasks()) > 1:  # noqa: ASYNC110
        await asyncio.sleep(0.01)
    assert (await graph.aget_state(CONFIG)).values["messages"][-1].text.strip() == "one two three four five"


@pytest.mark.parametrize("stopped", [True, False])
async def test_a_node_of_your_own(stopped):
    custom_graph.sent.clear()

    async def node(state):
        return await custom_graph.email_reply(state)

    builder = StateGraph(MessagesState).add_node("email", node).add_edge(START, "email")
    stop = Stop()
    if stopped:
        stop.stop()
    await builder.compile().ainvoke({"messages": [("ai", "a reply")]}, control=stop)
    assert custom_graph.sent == ([] if stopped else ["a reply"])


@pytest.mark.parametrize("missing", ["middleware", "control", "checkpointer"])
async def test_a_stop_that_does_nothing(missing):
    model = Scripted(turns=[ai("one two three four five six seven eight")], seen=[], delay=0.02)
    saver = InMemorySaver()
    middleware = [] if missing == "middleware" else [StoppableMiddleware(saver)]
    graph = create_agent(model, [], middleware=middleware, checkpointer=saver)
    control = {} if missing == "control" else {"control": Stop(run_id="a")}
    run = asyncio.create_task(graph.ainvoke({"messages": [("user", "hi")]}, CONFIG, **control))
    await until(lambda: model.seen)
    other = build_agent(model, [], InMemorySaver()) if missing == "checkpointer" else graph
    assert not await astop(other, CONFIG, run_id="a")
    await run
    assert (await graph.aget_state(CONFIG)).values["messages"][-1].text.strip().endswith("eight")


async def test_what_the_stream_sends_after_a_stop():
    stop, seen = Stop(), []
    graph = build_agent(Scripted(turns=[ai(LONG)], seen=[], delay=0.005, at=(20, stop.stop)), [], InMemorySaver())
    async for token, _ in graph.astream({"messages": [("user", "hi")]}, CONFIG, control=stop, stream_mode="messages"):
        seen.append(token)
    assert mark_of(seen[-1]) == "note" and stop.stopped and not any(map(mark_of, seen[:-1]))


async def test_approvals_in_a_terminal(monkeypatch, capsys):
    model = Scripted(turns=[ai("", tc("pay", amount=1), tc("pay", amount=2)), ai("done")], seen=[])
    graph = build_agent(model, [approvals.pay], InMemorySaver())
    await graph.ainvoke({"messages": [("user", "pay")]}, CONFIG, control=Stop())
    monkeypatch.setattr("builtins.input", lambda text: "yes" if "Pay 2?" in text else "no")
    await approvals.ask_and_resume(graph, CONFIG, "a")
    messages = (await graph.aget_state(CONFIG)).values["messages"]
    assert [m.text for m in messages if m.type == "tool"] == ["The user said no.", "Paid 2."]
    assert "done" in capsys.readouterr().out
    await approvals.ask_and_resume(graph, CONFIG, "a")  # when nothing waits


async def test_two_decisions_at_once():
    model = Scripted(turns=[ai("", tc("pay", amount=1), tc("pay", amount=2)), ai("done")], seen=[])
    graph = build_agent(model, [approvals.pay], InMemorySaver())
    await graph.ainvoke({"messages": [("user", "pay")]}, CONFIG, control=Stop())
    one, two = await approvals.get_approvals(graph, CONFIG)
    decisions = [approvals.decide(graph, CONFIG, q["id"], "yes", str(i)) for i, q in enumerate((one, one, two))]
    assert await asyncio.gather(*decisions) == [True, False, True]
    messages = (await graph.aget_state(CONFIG)).values["messages"]
    assert [m.text for m in messages if m.type == "tool"] == ["Paid 1.", "Paid 2."] and not approvals.locks


def test_sync(monkeypatch):
    calls = [tc("export", rows=1000), tc("wait_for_build", build="new"), tc("wait_for_build", build="old")]
    model = Scripted(turns=[ai("look", *calls), ai("fine")], seen=[])
    graph = build_agent(model, [sync_tools.export, sync_tools.wait_for_build], InMemorySaver())
    write_row = sync_tools.write_row

    def stop_at_row_20(i):
        write_row(i)
        if i == 20:
            sync.stop_run(graph, "1", "a")

    monkeypatch.setattr(sync_tools, "write_row", stop_at_row_20)
    assert "look" in "".join(sync.send(graph, "1", "a", "hi"))
    results = [m.text for m in graph.get_state(CONFIG).values["messages"] if m.type == "tool"]
    assert re.fullmatch(r"Stopped after \d+ of 1000 rows\.", results[0])
    assert results[1:] == ["Build new is still running.", "Build old is done."]
    assert "fine" in "".join(sync.send(graph, "1", "b", "go on"))


@pytest.mark.parametrize("approved", [{"to": "Ann", "amount": 5}, {"to": "Bob", "amount": 5}, None])
async def test_a_tool_that_checks_what_was_approved(approved):
    model = Scripted(turns=[ai("", tc("transfer", to="Ann", amount=5)), ai("done")], seen=[])
    graph = build_agent(model, [approvals.transfer], InMemorySaver())
    await graph.ainvoke({"messages": [("user", "pay")]}, CONFIG, control=Stop())
    [pending] = await aopen_interrupts(graph, CONFIG)
    command = await aresume(graph, {pending.id: {"approved": approved}}, CONFIG)
    await graph.ainvoke(command, CONFIG, control=Stop())
    [result] = [m.text for m in (await graph.aget_state(CONFIG)).values["messages"] if m.type == "tool"]
    assert result == ("Sent 5 to Ann." if approved == pending.value else "The user didn't approve this.")


class Quiet(Scripted):
    """Like a real model: it only streams when somebody listens."""

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return await super()._agenerate(messages, stop, None, **kwargs)


@pytest.mark.parametrize("mode", ["messages", ["updates", "messages"], "updates", "values", "ainvoke", "events"])
async def test_streaming_modes(mode):
    stop, story = Stop(), " ".join(f"word{i}" for i in range(2000))
    model = Quiet(turns=[ai(story)], seen=[], delay=0.005, at=(20, stop.stop))
    graph = build_agent(model, [], InMemorySaver())
    message = {"messages": [("user", "hi")]}
    if mode == "ainvoke":
        await graph.ainvoke(message, CONFIG, control=stop)
    elif mode == "events":
        async for _ in graph.astream_events(message, CONFIG, control=stop, version="v2"):
            pass
    else:
        async for _ in graph.astream(message, CONFIG, control=stop, stream_mode=mode):
            pass
    replies = [m.text for m in (await graph.aget_state(CONFIG)).values["messages"] if m.type == "ai"]
    assert bool("".join(replies)) == (mode in ("messages", ["updates", "messages"], "events"))


LONG = "one two three four five " * 300  # takes 7 seconds, at 5 ms for each word


async def stop_when(graph, condition):
    stop = Stop()
    run = asyncio.create_task(graph.ainvoke({"messages": [("user", "hi")]}, CONFIG, control=stop))
    await until(condition)
    await asyncio.sleep(0.05)
    stop.stop()
    await asyncio.wait_for(run, 3)
    return (await graph.aget_state(CONFIG)).values["messages"]


@pytest.mark.parametrize("deep", [True, False])
async def test_subagents(deep):
    call = tc("task", description="d", subagent_type="researcher") if deep else tc("research", question="q")
    model = Scripted(turns=[ai("", call), ai("fine")], seen=[])
    small = Scripted(turns=[ai(LONG)], seen=[], delay=0.005)
    build = subagents.build_deep_agent if deep else subagents.build_agent
    graph = build(model, small, InMemorySaver())
    messages = await stop_when(graph, lambda: small.seen)
    assert "may or may not" in messages[2].text and len(asyncio.all_tasks()) == 1
    await graph.ainvoke({"messages": [("user", "go on")]}, CONFIG, control=Stop())
    assert (await graph.aget_state(CONFIG)).values["messages"][-1].text == "fine"


async def test_a_subagent_returns_what_it_has():
    small = Scripted(turns=[ai(LONG)], seen=[], delay=0.005)
    research = subagents.research_tool(create_agent(small, []))
    graph = build_agent(Scripted(turns=[ai("", tc("research", question="q"))], seen=[]), [research], InMemorySaver())
    messages = await stop_when(graph, lambda: small.seen)
    assert messages[2].text.startswith("Cut off by the user. So far: one two")


async def test_a_subagent_of_a_sync_tool_returns_what_it_has():
    @tool
    def quick() -> str:
        """Quick."""
        return "sent two emails"

    speaks = threading.Event()  # set by the sixth word. The first turn is shorter
    small = Scripted(turns=[ai("", tc("quick")), ai(LONG)], seen=[], delay=0.005, at=(5, speaks.set))
    research = subagents.sync_research_tool(small, [quick])
    graph = build_agent(Scripted(turns=[ai("", tc("research", question="q"))], seen=[]), [research], InMemorySaver())
    messages = await stop_when(graph, speaks.is_set)
    text = messages[2].text
    assert text.startswith("Cut off by the user. So far:\n") and "sent two emails" in text and "one two" in text


async def test_a_subagent_with_a_memory():
    working = asyncio.Event()

    @tool
    async def slow() -> str:
        """Slow."""
        working.set()
        await asyncio.sleep(5)
        return "never"

    small = Scripted(turns=[ai("", tc("slow")), ai("second")], seen=[])
    research = subagents.research_tool(subagents.researcher_with_memory(small, [slow]))
    turns = [ai("", tc("research", question="one")), ai("", tc("research", question="two")), ai("fine")]
    graph = build_agent(Scripted(turns=turns, seen=[]), [research], InMemorySaver())
    await stop_when(graph, working.is_set)
    await graph.ainvoke({"messages": [("user", "again")]}, CONFIG, control=Stop())
    assert [m.type for m in small.seen[1]] == ["human", "ai", "tool", "human"] and not problem(small.seen[1])


async def test_a_subagent_with_a_stop_of_its_own_is_refused():
    inner = create_agent(Scripted(turns=[ai("short")], seen=[]), [], middleware=[StoppableMiddleware()])

    @tool
    async def research() -> str:
        """Research."""
        return str(await inner.ainvoke({"messages": [("user", "q")]}, control=Stop()))

    graph = build_agent(Scripted(turns=[ai("", tc("research"))], seen=[]), [research], InMemorySaver())
    with pytest.raises(ThreadBusy):
        await graph.ainvoke({"messages": [("user", "hi")]}, CONFIG, control=Stop())


async def test_a_deepagents_subagent_asks():
    from deepagents import create_deep_agent

    ran = []

    @tool
    async def send() -> str:
        """Send."""
        ran.append(interrupt("Send?"))
        return "sent"

    small = Scripted(turns=[ai("", tc("send")), ai("done")], seen=[])
    model = Scripted(turns=[ai("", tc("task", description="d", subagent_type="mailer")), ai("fine")], seen=[])
    saver = InMemorySaver()
    mailer = {"name": "mailer", "description": "d", "system_prompt": "s", "model": small, "tools": [send]}
    graph = create_deep_agent(model, middleware=deepagents_middleware(saver), subagents=[mailer], checkpointer=saver)
    await graph.ainvoke({"messages": [("user", "hi")]}, CONFIG, control=Stop())
    [question] = await aopen_interrupts(graph, CONFIG)
    assert question.value == "Send?"
    await graph.ainvoke(await aresume(graph, {question.id: "yes"}, CONFIG), CONFIG, control=Stop())
    assert ran == ["yes"] and (await graph.aget_state(CONFIG)).values["messages"][-1].text == "fine"


@pytest.mark.parametrize("on_disk", [True, False])
async def test_files_of_a_stopped_subagent(on_disk, tmp_path):
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend

    small = Scripted(turns=[ai("", tc("write_file", file_path="/a.txt", content="x")), ai(LONG)], seen=[], delay=0.005)
    model = Scripted(turns=[ai("", tc("task", description="d", subagent_type="writer"))], seen=[])
    saver = InMemorySaver()
    writer = {"name": "writer", "description": "d", "system_prompt": "s", "model": small}
    backend = {"backend": FilesystemBackend(root_dir=tmp_path, virtual_mode=True)} if on_disk else {}
    middleware = deepagents_middleware(saver)
    graph = create_deep_agent(model, middleware=middleware, subagents=[writer], checkpointer=saver, **backend)
    await stop_when(graph, lambda: len(small.seen) > 1)
    assert not (await graph.aget_state(CONFIG)).values.get("files")
    assert (tmp_path / "a.txt").exists() == on_disk


@tool
async def broken() -> str:
    """Look something up."""
    raise RuntimeError("401 Unauthorized")


@pytest.mark.parametrize("already_broken", [True, False])
@pytest.mark.parametrize("build", [repair.build, lambda model, tools, saver: repair.build_graph(model, saver)])
async def test_repairs_a_thread(build, already_broken):
    saver = InMemorySaver()
    model = Scripted(turns=[ai("", tc("broken")), ai("fine"), ai("fine")], seen=[])
    plain = create_agent(model, [broken], checkpointer=saver)
    with pytest.raises(RuntimeError, match="401"):
        await plain.ainvoke({"messages": [("user", "hi")]}, CONFIG)
    if already_broken:  # somebody has tried again since
        await plain.ainvoke({"messages": [("user", "hello?")]}, CONFIG)
        assert problem(model.seen[-1])
    await build(model, [broken], saver).ainvoke({"messages": [("user", "again")]}, CONFIG)
    messages = (await plain.aget_state(CONFIG)).values["messages"]
    assert not problem(model.seen[-1]) and not problem(messages)
    assert messages[2].text == "Stopped before it finished. It may or may not have taken effect."


async def test_the_error_of_a_tool_still_reaches_the_app():
    graph = repair.build(Scripted(turns=[ai("", tc("broken"))], seen=[]), [broken], InMemorySaver())
    with pytest.raises(RuntimeError, match="401"):
        await graph.ainvoke({"messages": [("user", "hi")]}, CONFIG)


@pytest.mark.parametrize("middleware, mark", [(RepairMiddleware, "unfinished"), (StoppableMiddleware, "waiting")])
async def test_who_knows_that_a_tool_only_waited(middleware, mark):
    """The guide on repairs says so."""

    @tool
    async def ask() -> str:
        """Ask."""
        return interrupt("Sure?")

    saver = InMemorySaver()
    model = Scripted(turns=[ai("", tc("ask")), ai("fine")], seen=[])
    graph = create_agent(model, [ask], middleware=[middleware(saver)], checkpointer=saver)
    await graph.ainvoke({"messages": [("user", "hi")]}, CONFIG)
    await graph.ainvoke({"messages": [("user", "something else")]}, CONFIG)
    assert mark_of(model.seen[-1][2]) == mark


async def test_gives_errors_to_the_model():
    @tool
    async def ask() -> str:
        """Ask."""
        return interrupt("Sure?")

    saver = InMemorySaver()
    model = Scripted(turns=[ai("", tc("broken")), ai("", tc("ask")), ai("done")], seen=[])
    middleware = [repair.return_errors, StoppableMiddleware(saver)]
    graph = create_agent(model, [broken, ask], middleware=middleware, checkpointer=saver)
    await graph.ainvoke({"messages": [("user", "hi")]}, CONFIG, control=Stop())
    assert model.seen[1][-1].text == "The tool failed: 401 Unauthorized"
    [question] = await aopen_interrupts(graph, CONFIG)
    assert question.value == "Sure?"


def test_the_logging_guide_has_every_line():
    """Of both packages. In the guide, the names that a line can have are filled in."""
    root = DOCS.parent
    guide = (DOCS / "content/guides/logging.mdx").read_text().split("## All lines")[1]
    listed = {m for m in re.findall(r"^\| ([^|`]+?) \|", guide, re.M) if m != "Message" and " " in m}
    python = "".join(p.read_text() for p in (root / "python/src/langgraph_stoppable").glob("*.py"))
    logged = set(re.findall(r'log\.(?:debug|info|warning)\(\s*"([^"]+)"', python))
    filled = {m.replace("state: %s", "state: working").replace("source: %s", "source: checkpointer") for m in logged}
    assert {m.replace("%s", "export") for m in filled} == listed
    typescript = "".join(p.read_text() for p in (root / "js/src").glob("*.ts"))
    for message in logged:
        start, _, end = message.replace("Decision refused, because ", "").partition("%s")
        assert start in typescript and end in typescript, message

"""Stops and runs that several servers know about, through the checkpointer."""

import asyncio
import contextlib
import json
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

import langgraph_stoppable._shared as shared
from fakes import Scripted, ai, problem, tc
from helpers import CONFIG, SLOW, messages_of, results, say, until
from langgraph_stoppable import (
    Stop,
    StopNotices,
    ThreadBusy,
    acarry_on,
    aopen_interrupts,
    areply,
    aresume,
    astop,
    atool_call,
    mark_of,
    reply,
    stop,
    stopped,
    tool_call,
)
from langgraph_stoppable._shared import NAMESPACE, Runs
from langgraph_stoppable.middleware import StoppableMiddleware
from savers import POSTGRES, database, open_sync_saver

FAST = 0.01


pytestmark = pytest.mark.usefixtures("other_servers")


def agent(saver, turns, tools=(), before=()):
    model = Scripted(turns=turns, seen=[], delay=0.005)
    return create_agent(model, list(tools), middleware=[*before, StoppableMiddleware(saver)], checkpointer=saver)


async def run(graph, input=None, seen=None, run_id=None, **options):
    """Calls `seen` with each streamed message."""
    control = Stop(check_every=FAST, run_id=run_id)
    async for part in graph.astream(input or say(), CONFIG, control=control, stream_mode="messages", **options):
        if seen:
            await seen(part[0])
    return control


def clicking(graph, when="two"):
    clicks = []

    async def seen(message):
        if when in message.text and not clicks:
            clicks.append(await astop(graph, CONFIG))

    return clicks, seen


async def last_run(saver):
    return await Runs(saver, "1").read()


# --- a stop


async def test_stops_a_reply(saver):
    graph = agent(saver, [ai(SLOW * 20), ai("fine")])
    clicks, seen = clicking(graph)
    await run(graph, seen=seen)
    _, cut, note = await messages_of(graph)
    assert clicks == [True] and mark_of(note) == "note" and len(cut.text) < len(SLOW * 20) / 2
    await run(graph, say("next"))
    assert [m.text for m in await messages_of(graph)][-2:] == ["next", "fine"]


async def test_stops_parallel_tools(saver):
    started = []

    @tool
    async def work(n: int) -> str:
        """Works."""
        started.append(n)
        await asyncio.sleep(30)
        return "done"

    graph = agent(saver, [ai("", tc("work", n=1), tc("work", n=2), tc("work", n=3)), ai("no")], [work])
    task = asyncio.create_task(run(graph))
    await until(lambda: len(started) == 3)
    assert await astop(graph, CONFIG)
    await asyncio.wait_for(task, 5)
    messages = await messages_of(graph)
    assert [mark_of(m) for m in messages[2:]] == ["unfinished"] * 3 + ["note"] and problem(messages) is None


async def test_nothing_to_stop(saver):
    graph = agent(saver, [ai("fine")])
    assert await astop(graph, CONFIG) is False
    await run(graph)
    assert await astop(graph, CONFIG) is False
    await run(graph, say("next"))  # the late click doesn't count for this one
    assert [m.text for m in await messages_of(graph)] == ["hi", "fine", "next", "fine"]


async def test_a_click_between_two_steps(saver):
    """No model or tool works, so it says `False`. The run stops anyway."""
    graph_saver, clicks = saver, []

    async def between(state):
        clicks.append(await astop(graph, CONFIG))

    graph = own_graph(graph_saver, [ai("", tc("nothing")), ai("no")], between)
    await run(graph)
    messages = await messages_of(graph)
    assert clicks == [False] and mark_of(messages[-1]) == "note"
    assert "no" not in [m.text for m in messages]


def own_graph(saver, turns, between=None):
    model = Scripted(turns=turns, seen=[], delay=0.005)

    @tool
    async def nothing() -> str:
        """Does nothing."""
        return "ok"

    async def llm(state):
        return {"messages": await areply(model.ainvoke, state["messages"], saver=saver)}

    builder = StateGraph(MessagesState)
    builder.add_node("llm", llm)
    builder.add_node("tools", ToolNode([nothing], awrap_tool_call=atool_call))
    builder.add_node("between", between or (lambda state: None))
    builder.add_edge(START, "llm")
    builder.add_conditional_edges("llm", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "between")
    builder.add_edge("between", "llm")
    return builder.compile(checkpointer=saver)


async def test_stops_a_subagent(saver):
    """It has a namespace of its own, but it's one run."""
    model = Scripted(turns=[ai(SLOW * 20)], seen=[], delay=0.005)
    inner = create_agent(model, [], middleware=[StoppableMiddleware()])

    @tool
    async def ask() -> str:
        """Asks another agent."""
        return (await inner.ainvoke(say()))["messages"][-1].text

    graph = agent(saver, [ai("", tc("ask")), ai("no")], [ask])
    task = asyncio.create_task(run(graph))
    await until(lambda: model.seen)
    assert await astop(graph, CONFIG)
    await asyncio.wait_for(task, 5)
    messages = await messages_of(graph)
    assert mark_of(messages[-1]) == "note" and "no" not in [m.text for m in messages] and problem(messages) is None


async def test_stops_only_its_own_thread(saver):
    """Two conversations at the same time."""
    graph, other = agent(saver, [ai(SLOW * 8)]), {"configurable": {"thread_id": "2"}}
    going = asyncio.create_task(graph.ainvoke(say(), other, control=Stop(check_every=FAST)))
    clicks, seen = clicking(graph)
    assert (await run(graph, seen=seen)).stopped and clicks == [True]
    assert (await going)["messages"][-1].text == SLOW * 8
    assert mark_of((await messages_of(graph))[-1]) == "note"


def test_sync(kind):
    started = threading.Event()

    @tool
    def work() -> str:
        """Works."""
        started.set()
        return "early" if stopped(wait=30) else "done"

    with open_sync_saver(kind) as saver:
        model = Scripted(turns=[ai("", tc("work")), ai("no")], seen=[])

        def llm(state):
            return {"messages": reply(model.invoke, state["messages"], saver=saver)}

        builder = StateGraph(MessagesState)
        builder.add_node("llm", llm)
        builder.add_node("tools", ToolNode([work], wrap_tool_call=tool_call))
        builder.add_edge(START, "llm")
        builder.add_conditional_edges("llm", tools_condition)
        builder.add_edge("tools", "llm")
        graph = builder.compile(checkpointer=saver)
        assert stop(graph, CONFIG) is False
        control = Stop(check_every=FAST)
        thread = threading.Thread(target=lambda: graph.invoke(say(), CONFIG, control=control))
        thread.start()
        assert started.wait(5)
        with pytest.raises(ThreadBusy):
            graph.invoke(say("me too"), CONFIG, control=Stop())
        assert stop(graph, CONFIG) is True
        thread.join(5)
        assert not thread.is_alive()
        messages = graph.get_state(CONFIG).values["messages"]
        assert messages[2].text == "early" and mark_of(messages[-1]) == "note"
        assert stop(graph, CONFIG) is False


# --- a stop for one certain run


async def test_a_click_for_an_earlier_run(saver):
    graph = agent(saver, [ai("fine"), ai(SLOW), ai(SLOW * 20)])
    await run(graph, run_id="a")
    clicks = []

    async def late(message):
        if "two" in message.text and not clicks:
            clicks.append(await astop(graph, CONFIG, run_id="a"))

    assert not (await run(graph, say("next"), late, run_id="b")).stopped
    assert clicks == [False] and (await messages_of(graph))[-1].text == SLOW

    async def right(message):
        if "two" in message.text and len(clicks) == 1:
            clicks.append(await astop(graph, CONFIG, run_id="c"))

    assert (await run(graph, say("next"), right, run_id="c")).stopped
    assert clicks == [False, True] and mark_of((await messages_of(graph))[-1]) == "note"


async def test_a_click_before_the_run(saver):
    graph = agent(saver, [ai("fine")])
    assert await astop(graph, CONFIG, run_id="a") is False
    assert (await run(graph, run_id="a")).stopped
    assert [mark_of(m) for m in await messages_of(graph)] == [None, "note"]  # the model wasn't even called
    assert not (await run(graph, say("next"), run_id="b")).stopped
    assert (await messages_of(graph))[-1].text == "fine"


async def test_a_click_for_the_next_run_while_one_works(saver):
    graph = agent(saver, [ai(SLOW), ai("no")])
    clicks = []

    async def early(message):
        if "two" in message.text and not clicks:
            clicks.append(await astop(graph, CONFIG, run_id="b"))
            assert (await last_run(saver)).working  # still the row of the first one

    assert not (await run(graph, seen=early, run_id="a")).stopped
    assert clicks == [False] and (await messages_of(graph))[-1].text == SLOW
    assert (await run(graph, say("next"), run_id="b")).stopped


async def test_a_click_while_the_run_begins(saver):
    """At any moment, also between saving the run and looking whether it was stopped before."""
    for wait in range(12):
        graph = agent(saver, [ai(SLOW * 20)])
        task = asyncio.create_task(run(graph, run_id=f"run {wait}"))
        await asyncio.sleep(wait / 1000)
        await astop(graph, CONFIG, run_id=f"run {wait}")
        assert (await asyncio.wait_for(task, 5)).stopped


def test_sync_for_one_run(kind):
    with open_sync_saver(kind) as saver:
        model = Scripted(turns=[ai("fine")], seen=[])
        graph = create_agent(model, [], middleware=[StoppableMiddleware(saver)], checkpointer=saver)
        assert stop(graph, CONFIG, run_id="a") is False
        first, second = Stop(check_every=FAST, run_id="a"), Stop(check_every=FAST, run_id="b")
        graph.invoke(say(), CONFIG, control=first)
        graph.invoke(say(), CONFIG, control=second)
        assert first.stopped and not second.stopped


# --- two runs, because a server was so slow that everybody thought it had died


async def test_a_slow_run_leaves_the_next_one_alone(saver):
    """A shallow checkpointer has one place for both."""
    graph = agent(saver, [ai(SLOW * 3)])
    runs, newer = Runs(saver, "1"), "ffffffff-ffff-6fff-8000-000000000000"
    began = []

    async def another_begins(message):
        if "two" in message.text and not began:
            began.append(newer)
            # The slow one may just be saving, and write over it once more. A real one puts itself back then
            for _ in range(5):
                await runs.write(newer, 0, working=True)
                await asyncio.sleep(shared.BEAT * 2)
                if (last := await runs.read()) and last.id == newer:
                    break
            await runs.stop(newer)

    control = await run(graph, seen=another_begins)
    last = await runs.read()
    assert began and not control.stopped, "took the stop of the other one"
    assert last.id == newer and last.working and last.stopped, "wrote over the other one"


async def test_comes_back_after_a_slow_run(saver):
    """The slow one had written over it before it knew."""
    graph = agent(saver, [ai(SLOW * 20)])
    runs, older = Runs(saver, "1"), "00000000-0000-6000-8000-000000000000"
    clicks, control = [], Stop(check_every=FAST)

    async for part in graph.astream(say(), CONFIG, control=control, stream_mode="messages"):
        if "two" in part[0].text and not clicks:
            await runs.write(older, 0, working=False)
            await asyncio.sleep(0.1)
            clicks.append(await astop(graph, CONFIG))
    assert clicks == [True] and control.stopped


async def test_in_this_process_it_does_not_wait(monkeypatch):
    monkeypatch.setattr(shared, "_HERE", {})
    saver = InMemorySaver()
    graph = agent(saver, [ai(SLOW * 200)])  # 8 seconds
    took = []

    async def seen(message):
        if "two" in message.text and not took:
            await astop(graph, CONFIG)
            took.append(time.monotonic())

    async for part in graph.astream(say(), CONFIG, control=Stop(check_every=30), stream_mode="messages"):
        await seen(part[0])
    assert time.monotonic() - took[0] < 3
    assert not shared._HERE


async def test_right_after_a_cancelled_run_in_this_process(monkeypatch):
    monkeypatch.setattr(shared, "_HERE", {})
    monkeypatch.setattr(shared, "BEAT", 2.0)  # or it can renew itself while it cleans up, and then it does work
    monkeypatch.setattr(shared, "DEAD", 6.0)

    @tool
    async def slow() -> str:
        """Takes a moment to clean up."""
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(0.02)
        return "done"

    graph = agent(InMemorySaver(), [ai("", tc("slow")), ai("fine")], [slow])
    first = asyncio.create_task(run(graph))
    await asyncio.sleep(0.2)
    first.cancel()
    await run(graph, say("next"))
    assert (await graph.aget_state(CONFIG)).values["messages"][-1].text == "fine"
    assert not shared._HERE


# --- when a run counts as over


async def test_an_interrupt_is_not_work(saver):
    @tool
    def pay() -> str:
        """Pays."""
        return "paid"

    asks = HumanInTheLoopMiddleware(interrupt_on={"pay": True})
    graph = agent(saver, [ai("", tc("pay")), ai("done")], [pay], [asks])
    await run(graph, durability="sync")
    [pending] = await aopen_interrupts(graph, CONFIG)
    assert await astop(graph, CONFIG) is False
    began = time.monotonic()
    command = await aresume(graph, {pending.id: {"decisions": [{"type": "approve"}]}}, CONFIG)
    await run(graph, command)  # neither refused nor stopped by the click before `aresume`
    assert [m.text for m in await messages_of(graph)][-2:] == ["paid", "done"]
    assert time.monotonic() - began < shared.DEAD


@pytest.mark.parametrize("how", ["error", "cancel"])
async def test_a_broken_run_is_not_work(saver, how):
    started = asyncio.Event()

    @tool
    async def work() -> str:
        """Works."""
        started.set()
        if how == "error":
            raise RuntimeError("broken")
        await asyncio.sleep(30)
        return ""

    graph = agent(saver, [ai("", tc("work")), ai("fine")], [work])
    task = asyncio.create_task(run(graph))
    await started.wait()
    if how == "cancel":
        task.cancel()
    with pytest.raises((RuntimeError, asyncio.CancelledError)):
        await task
    assert not (await last_run(saver)).working
    assert await astop(graph, CONFIG) is False
    await run(graph, say("next"))
    assert (await messages_of(graph))[-1].text == "fine"


async def test_a_second_run_is_refused(saver):
    first, second = agent(saver, [ai(SLOW * 8)]), agent(saver, [ai("me too")])
    refused = []

    async def seen(message):
        if "two" in message.text and not refused:
            with pytest.raises(ThreadBusy) as error:
                await run(second, say("again"))
            refused.append(str(error.value))

    await run(first, seen=seen)
    messages = await messages_of(first)
    assert refused == ["Another run works in thread 1"] and [m.text for m in messages] == ["hi", SLOW * 8]
    await run(second, say("again"))
    assert [m.text for m in await messages_of(first)][-2:] == ["again", "me too"]


async def test_a_second_run_is_refused_with_all_its_tools(saver):
    """Only the first of them looks for another run. The others wait for what it finds."""
    did = []

    @tool
    async def pay(n: int) -> str:
        """Pays."""
        did.append(n)
        return "paid"

    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([pay], awrap_tool_call=atool_call))
    builder.add_edge(START, "tools")
    second, refused = builder.compile(checkpointer=saver), []

    async def seen(message):
        if "two" in message.text and not refused:
            with pytest.raises(ThreadBusy) as error:
                await run(second, {"messages": [ai("", *[tc("pay", n=n) for n in range(4)])]})
            refused.append(error.value)

    await run(agent(saver, [ai(SLOW * 8)]), seen=seen)
    assert refused and not did


# --- tools that had finished before a run broke off


@pytest.mark.parametrize("durability", ["sync", "exit"])
@pytest.mark.parametrize("how", ["stop", "cancel"])
async def test_real_results(kind, saver, how, durability):
    done = asyncio.Event()

    @tool
    async def quick() -> str:
        """Ends at once."""
        done.set()
        return "real"

    @tool
    async def slow() -> str:
        """Takes long."""
        await asyncio.sleep(30)
        return ""

    graph = agent(saver, [ai("", tc("quick"), tc("slow")), ai("fine")], [quick, slow])
    task = asyncio.create_task(run(graph, durability=durability))
    await done.wait()
    await asyncio.sleep(0.05)  # LangGraph saves the result
    if how == "stop":
        assert await astop(graph, CONFIG)
    else:
        task.cancel()
    await asyncio.wait([task])
    await run(graph, say("next"), durability=durability)
    messages = await messages_of(graph)
    # A known limitation. If this one fails, it's better than the docs say
    lost = "shallow" in kind and how == "cancel" and durability == "sync"
    unfinished = StopNotices().unfinished
    assert results(messages) == {"quick": unfinished if lost else "real", "slow": unfinished}
    assert messages[-1].text == "fine" and problem(messages) is None


async def test_a_cancelled_run_works_until_its_tools_end():
    """The tool ignores it, and a cancelled run waits for its tools. So the next one is refused until then."""
    began, over = asyncio.Event(), asyncio.Event()

    @tool
    async def deaf() -> str:
        """Can't be cancelled."""
        began.set()
        while not over.is_set():
            with contextlib.suppress(asyncio.CancelledError):
                await over.wait()
        return "done"

    graph = agent(InMemorySaver(), [ai("", tc("deaf")), ai("fine")], [deaf])
    task = asyncio.create_task(run(graph))
    await began.wait()
    task.cancel()
    with pytest.raises(ThreadBusy):
        await run(graph, say("next"))
    over.set()
    await asyncio.wait([task])
    await run(graph, say("next"))
    assert (await messages_of(graph))[-1].text == "fine"


async def die(graph, saver, stop_it=True, run_id=None):
    """A server that dies in the middle of a tool, maybe after the user pressed stop."""
    task = asyncio.create_task(run(graph, run_id=run_id))
    await until(DIED.is_set)
    live, last = saver.aput, await last_run(saver)
    if stop_it:
        await Runs(saver, "1").stop(last.id)

    async def lost(*a, **k):
        raise ConnectionError

    saver.aput = lost
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    saver.aput = live
    assert (await last_run(saver)).working
    shared.DEAD = 0.1  # no other server lives here. `other_servers` puts it back


DIED = threading.Event()


@tool
async def deadly(again: bool = False) -> str:
    """Never ends the first time."""
    if DIED.is_set():
        return "worked"
    DIED.set()
    await asyncio.sleep(30)
    return ""


async def test_goes_on_after_a_crash(saver):
    DIED.clear()
    graph = agent(saver, [ai("", tc("deadly")), ai("done")], [deadly])
    await die(graph, saver, stop_it=False)
    began = time.monotonic()
    control = Stop(check_every=FAST)
    await graph.ainvoke(await acarry_on(graph, CONFIG), CONFIG, control=control, durability="sync")
    assert [m.text for m in await messages_of(graph)][-2:] == ["worked", "done"]
    assert time.monotonic() - began >= shared.DEAD * 0.9  # it made sure that nobody works there


async def test_a_stop_survives_a_crash(saver):
    """Also if the server that carries on dies as well."""
    DIED.clear()
    graph = agent(saver, [ai("", tc("deadly")), ai("no")], [deadly])
    await die(graph, saver)
    for _ in range(2):
        await acarry_on(graph, CONFIG)
    await graph.ainvoke(await acarry_on(graph, CONFIG), CONFIG, control=Stop(check_every=FAST))
    messages = await messages_of(graph)
    assert [mark_of(m) for m in messages[2:]] == ["unfinished", "note"]
    assert (await last_run(saver)).stopped  # and so it would after the next crash


async def test_a_stop_by_id_after_the_crash(saver):
    """The server is dead, but nobody knows yet. The id is of the run that died, and the next one has another."""
    DIED.clear()
    graph = agent(saver, [ai("", tc("deadly")), ai("no")], [deadly])
    await die(graph, saver, stop_it=False, run_id="a")
    assert await astop(graph, CONFIG, run_id="b") is False
    assert await astop(graph, CONFIG, run_id="a") is True
    assert (await run(graph, await acarry_on(graph, CONFIG), run_id="c")).stopped
    assert [mark_of(m) for m in (await messages_of(graph))[2:]] == ["unfinished", "note"]


@pytest.mark.parametrize("wait", range(0, 24, 3))
async def test_a_stop_survives_a_crash_at_any_moment(wait):
    """The run may have seen the stop already, and saved a part of the step. Then `state.next` can be empty."""
    DIED.clear()
    saver = InMemorySaver()
    graph = agent(saver, [ai("", tc("deadly")), ai("no")], [deadly])
    task = asyncio.create_task(run(graph))
    await until(DIED.is_set)
    live, last = saver.aput, await last_run(saver)

    async def lost(*a, **k):
        raise ConnectionError

    saver.aput = lost
    await Runs(saver, "1").stop(last.id)
    await asyncio.sleep(wait / 1000)
    task.cancel()
    await asyncio.wait([task])
    saver.aput = live
    shared.DEAD = 0.1
    await graph.ainvoke(await acarry_on(graph, CONFIG), CONFIG, control=Stop(check_every=FAST))
    texts = [m.text for m in await messages_of(graph)]
    assert "worked" not in texts and "no" not in texts


async def test_a_new_message_after_a_stop_and_a_crash(saver):
    """`carry_on` was called, but then the user wrote something. That isn't stopped."""
    DIED.clear()
    graph = agent(saver, [ai("", tc("deadly")), ai("fine")], [deadly])
    await die(graph, saver)
    await acarry_on(graph, CONFIG)
    await run(graph, say("next"))
    messages = await messages_of(graph)
    assert messages[-1].text == "fine" and problem(messages) is None


# --- the checkpointer


async def test_leaves_the_thread_alone(kind, saver):
    graph = agent(saver, [ai("fine")])
    for _ in range(3):
        await run(graph)
    assert {s.config["configurable"]["checkpoint_ns"] async for s in graph.aget_state_history(CONFIG)} == {""}
    everything = {"configurable": {"thread_id": "1"}}
    ours = {"configurable": {"thread_id": "1", "checkpoint_ns": NAMESPACE}}
    assert len([c async for c in saver.alist(ours)]) == (1 if "shallow" in kind else 3)
    if kind == "shallow postgres":
        return  # it can't delete threads
    await saver.adelete_thread("1")
    assert not [c async for c in saver.alist(everything)] and await last_run(saver) is None


async def test_without_looking():
    saver = InMemorySaver()
    graph = agent(saver, [ai(SLOW)])
    await graph.ainvoke(say(), CONFIG, control=Stop(check_every=None))
    assert await last_run(saver) is None


async def test_without_a_checkpointer():
    graph = create_agent(Scripted(turns=[ai("fine")], seen=[]), [], middleware=[StoppableMiddleware()])
    assert (await graph.ainvoke(say(), control=Stop()))["messages"][-1].text == "fine"
    with pytest.raises(ValueError, match="checkpointer"):
        await astop(graph, CONFIG)


@pytest.mark.parametrize("broken", ["aget_tuple", "aput"])
async def test_a_checkpointer_that_fails_for_a_while(broken, caplog):
    """Only for us, or LangGraph would end the run. The run goes on, and a stop still arrives once it works again."""
    failing = []

    class Flaky(InMemorySaver):
        async def aget_tuple(self, config):
            self._check("aget_tuple", config)
            return await super().aget_tuple(config)

        async def aput(self, config, *a):
            self._check("aput", config)
            return await super().aput(config, *a)

        def _check(self, name, config):
            if failing and name == broken and config["configurable"].get("checkpoint_ns") == NAMESPACE:
                raise ConnectionError("gone")

    saver = Flaky()
    graph = agent(saver, [ai(SLOW * 40)])
    steps = []

    async def seen(message):
        steps.append(1)
        if len(steps) == 10:
            failing.append(1)
        if len(steps) == 60:
            failing.clear()
            assert await astop(graph, CONFIG)

    await run(graph, seen=seen)
    assert mark_of((await messages_of(graph))[-1]) == "note" and caplog.text.count("Trying again") == 1


async def test_a_run_that_cannot_be_saved_still_works(caplog):
    class Broken(InMemorySaver):
        async def aget_tuple(self, config):
            if config["configurable"].get("checkpoint_ns") == NAMESPACE:
                raise ConnectionError("gone")
            return await super().aget_tuple(config)

    graph = agent(Broken(), [ai(SLOW * 20)])
    control = Stop()
    async for part in graph.astream(say(), CONFIG, control=control, stream_mode="messages"):
        if "two" in part[0].text:
            control.stop()
    assert mark_of((await messages_of(graph))[-1]) == "note" and "Couldn't save that a run works" in caplog.text


class Ours(InMemorySaver):
    """Runs `before` when we save or read, and not when LangGraph does."""

    def __init__(self, before):
        super().__init__()
        self.before = before

    def get_tuple(self, config):
        if config["configurable"].get("checkpoint_ns") == NAMESPACE:
            self.before("read", {})
        return super().get_tuple(config)

    def put(self, config, checkpoint, metadata, new_versions):
        if config["configurable"].get("checkpoint_ns") == NAMESPACE:
            self.before("save", metadata)
        return super().put(config, checkpoint, metadata, new_versions)


async def test_saves_the_run_at_the_next_step_if_it_could_not_before(caplog):
    failures = [ConnectionError("gone")]

    def before(what, metadata):
        if failures:
            raise failures.pop()

    @tool
    def quick() -> str:
        """Ends at once."""
        return "ok"

    graph = agent(Ours(before), [ai("", tc("quick")), ai(SLOW * 20)], [quick])
    clicks, seen = clicking(graph)
    assert (await run(graph, seen=seen)).stopped and clicks == [True]
    assert caplog.text.count("Couldn't save that a run works") == 1


class FailsOnce(InMemorySaver):
    """At the read, the save or the look for an early stop, which is what a run does when it begins."""

    def __init__(self, at):
        super().__init__()
        self.left = at

    def _count(self, config):
        if config["configurable"].get("checkpoint_ns", "").startswith(NAMESPACE):
            self.left -= 1
            if self.left == 0:
                raise ConnectionError("gone")

    def get_tuple(self, config):
        self._count(config)
        return super().get_tuple(config)

    def put(self, config, checkpoint, metadata, new_versions):
        self._count(config)
        return super().put(config, checkpoint, metadata, new_versions)


BEGIN = pytest.mark.parametrize("at", [1, 2, 3], ids=["read", "save", "early stop"])


@BEGIN
async def test_a_stop_arrives_although_the_beginning_failed(at, caplog):
    """In the first call already, and not only at the next one."""
    graph = agent(FailsOnce(at), [ai(SLOW * 60), ai("fine")])  # 2.4 seconds
    clicks = []

    async def seen(message):
        if "two" in message.text and not clicks:
            clicks.append(time.monotonic())
            await astop(graph, CONFIG, run_id="a")

    assert (await run(graph, seen=seen, run_id="a")).stopped
    assert time.monotonic() - clicks[0] < 1 and mark_of((await messages_of(graph))[-1]) == "note"
    assert caplog.text.count("Couldn't save that a run works") == 1
    assert not (await run(graph, say("next"), run_id="b")).stopped


@BEGIN
def test_sync_a_stop_arrives_although_the_beginning_failed(at):
    graph = agent(FailsOnce(at), [ai(SLOW * 60)])
    control, clicked = Stop(check_every=FAST, run_id="a"), 0.0
    for part in graph.stream(say(), CONFIG, control=control, stream_mode="messages"):
        if "two" in part[0].text and not clicked:
            clicked = time.monotonic()
            stop(graph, CONFIG, run_id="a")
    assert control.stopped and time.monotonic() - clicked < 1


@BEGIN
async def test_a_run_does_not_wait_for_itself(at, monkeypatch):
    monkeypatch.setattr(shared, "DEAD", 3)

    @tool
    def quick() -> str:
        """Ends at once."""
        return "ok"

    graph = agent(FailsOnce(at), [ai("", tc("quick")), ai("fine")], [quick])
    began = time.monotonic()
    assert not (await run(graph, run_id="a")).stopped
    assert time.monotonic() - began < 1 and (await messages_of(graph))[-1].text == "fine"


@BEGIN
async def test_stays_stopped_after_a_crash_although_the_beginning_failed(at):
    DIED.clear()
    saver = FailsOnce(0)
    graph = agent(saver, [ai("", tc("deadly")), ai("no")], [deadly])
    await die(graph, saver)
    command = await acarry_on(graph, CONFIG)
    saver.left = at
    assert (await run(graph, command, run_id="b")).stopped
    assert [mark_of(m) for m in (await messages_of(graph))[2:]] == ["unfinished", "note"]


def test_sync_with_a_checkpointer_that_fails_for_a_while(caplog):
    failing, words = threading.Event(), []

    def before(what, metadata):
        if failing.is_set():
            raise ConnectionError("gone")

    graph = agent(Ours(before), [ai(SLOW * 40)])
    control = Stop(check_every=FAST)
    for part in graph.stream(say(), CONFIG, control=control, stream_mode="messages"):
        words.append(part[0].text)
        if len(words) == 10:
            failing.set()
        if len(words) == 60:
            failing.clear()
            assert stop(graph, CONFIG)
    assert control.stopped and caplog.text.count("Trying again") == 1


def test_does_not_wait_for_a_checkpointer_that_is_slow_at_the_end(monkeypatch, caplog):
    """Sync, because there the end of the call would wait for it."""
    monkeypatch.setattr(shared, "PATIENCE", 0.05)
    go_on = threading.Event()

    def before(what, metadata):
        if what == "save" and not metadata["stoppable_working"]:
            go_on.wait(5)

    graph = agent(Ours(before), [ai("fine")])
    began = time.monotonic()
    graph.invoke(say(), CONFIG, control=Stop(check_every=FAST))
    assert time.monotonic() - began < 3 and "The checkpointer is slow" in caplog.text
    go_on.set()


@pytest.mark.parametrize("sync", [True, False])
async def test_an_early_click_while_the_conversation_is_repaired(sync):
    """`InMemorySaver` loops over what a click in another thread adds to. With "exit" there is only one checkpoint, so
    the loop gets that far."""
    clicks = []

    class Clicked(InMemorySaver):
        def list(self, config, **options):
            for i, checkpoint in enumerate(super().list(config, **options)):
                if i == 0 and not clicks:
                    clicks.append(stop(graph, CONFIG, run_id="later"))
                yield checkpoint

    @tool
    def asks() -> str:
        """Asks."""
        return interrupt("?")

    graph = agent(Clicked(), [ai("", tc("asks")), ai("fine")], [asks])
    for text in ("hi", "never mind"):
        control = Stop(check_every=FAST)
        if sync:
            graph.invoke(say(text), CONFIG, control=control, durability="exit")
        else:
            await graph.ainvoke(say(text), CONFIG, control=control, durability="exit")
    assert clicks == [False] and (await messages_of(graph))[-1].text == "fine"


def test_ids_grow_when_a_clock_is_behind():
    last = "ffffffff-ffff-6fff-bfff-ffffffffff00"
    assert shared._id_after(last) > last
    assert shared._id_after(None) < last


# --- real processes


class Server:
    """A process that does one thing after the other. Starting one takes longer than what most tests do with it."""

    def __init__(self):
        self.errors = tempfile.TemporaryFile("w+")
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("server.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.errors,
            text=True,
        )
        self.over = self.said_all = False

    def does(self, where, what):
        assert self.process.stdin
        self.over = self.said_all = False
        self.process.stdin.write(json.dumps([where, "1", what]) + "\n")
        self.process.stdin.flush()

    async def hears(self, word, seconds=30):
        def wait():
            assert self.process.stdout
            for line in self.process.stdout:
                self.over = line.startswith("over")
                self.said_all = line.startswith(("stopped", "ended", "busy", "over"))
                if line.startswith(word):
                    return line.split()[1:]
            self.errors.seek(0)
            raise AssertionError(f"it never said {word!r}: {self.errors.read()[-3000:]}")

        return await asyncio.wait_for(asyncio.to_thread(wait), seconds)

    def kill(self):
        self.process.kill()
        self.process.communicate()
        self.errors.close()


@pytest.fixture(scope="module")
def spare():
    """Servers that wait for work. They start at the same time."""
    waiting: list[Server] = []
    yield waiting
    for server in waiting:
        server.kill()


@pytest.fixture(params=["sqlite", *(["postgres"] if POSTGRES else [])])
async def servers(request, tmp_path, spare):
    where = database("postgres") if request.param == "postgres" else str(tmp_path / "threads.db")
    spare.extend(Server() for _ in range(2 - len(spare)))
    started = []

    async def start(what):
        server = spare.pop() if spare else Server()
        started.append(server)
        server.does(where, what)
        return server

    yield start, where
    for server in started:
        # Only one that has said its last word can be used again. The others still work, or are dead
        if server.said_all and not server.over:
            await server.hears("over")
        if server.over:
            spare.append(server)
        else:
            server.kill()


async def saved_messages(where):
    from server import make
    from server import open_saver as open_database

    async with open_database(where) as saver:
        return await messages_of(make(saver, []))


@pytest.mark.parametrize("what", ["text", "slow_tool", "blocking_tool"])
async def test_another_process_stops_it(servers, what):
    start, where = servers
    running = await start(what)
    await running.hears("text" if what == "text" else "tool")
    assert await (await start("stop")).hears("stopped") == ["True"]
    await running.hears("ended")
    messages = await saved_messages(where)
    assert mark_of(messages[-1]) == "note" and problem(messages) is None
    assert await (await start("stop")).hears("stopped") == ["False"]


async def test_another_process_is_refused(servers):
    start, _ = servers
    running = await start("slow_tool")
    await running.hears("tool")
    await (await start("text")).hears("busy")
    await (await start("stop")).hears("stopped")
    await running.hears("ended")


@pytest.mark.parametrize("stop_it", [True, False])
async def test_a_killed_process(servers, stop_it):
    start, where = servers
    running = await start("slow_tool")
    await running.hears("tool")
    if stop_it:
        # Dead first, so that only the next server can see the stop
        running.process.send_signal(signal.SIGKILL)
        running.process.wait()
        assert await (await start("stop")).hears("stopped") == ["True"]
        await (await start("carry")).hears("ended")
        messages = await saved_messages(where)
        assert [mark_of(m) for m in messages[2:]] == ["unfinished", "note"]
        return
    running.process.send_signal(signal.SIGKILL)
    running.process.wait()
    carries = await start("carry")
    await carries.hears("tool")  # it runs the tool again, as LangGraph does


class SlowEnd(AgentMiddleware):
    """A node after the last model call, which doesn't know about stops."""

    async def aafter_agent(self, state, runtime):
        await asyncio.sleep(0.15)

    def after_agent(self, state, runtime):
        time.sleep(0.15)


async def works(saver, run_id="a"):
    """Waits until this run is in a model or tool."""
    while not ((last := await last_run(saver)) and last.run_id == run_id and last.working):  # noqa: ASYNC110
        await asyncio.sleep(0.005)


async def nothing_comes_later(graph, task):
    """Not even the checkpoint of the last node."""
    then = (await graph.aget_state(CONFIG)).config
    await task
    assert (await graph.aget_state(CONFIG)).config == then


class Breaks(AgentMiddleware):
    async def aafter_agent(self, state, runtime):
        raise ValueError("it broke")


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
async def test_waits_for_the_end(saver, durability):
    graph = agent(saver, [ai(SLOW * 20), ai("fine")], before=[SlowEnd()])
    # The state of this one looks finished while the next one runs
    await run(agent(saver, [ai("first")]), say("0"), run_id="0", durability=durability)
    task = asyncio.create_task(run(graph, run_id="a", durability=durability))
    await works(saver)
    assert await astop(graph, CONFIG, run_id="a", wait=5) is True
    assert mark_of((await messages_of(graph))[-1]) == "note"
    await nothing_comes_later(graph, task)
    await run(graph, say("next"), run_id="b")
    assert not problem(await messages_of(graph))


async def test_waits_no_longer_than_that(saver):
    graph = agent(saver, [ai(SLOW * 20)], before=[SlowEnd()])
    task = asyncio.create_task(run(graph, run_id="a"))
    await works(saver)
    with pytest.raises(TimeoutError):
        await astop(graph, CONFIG, run_id="a", wait=0.05)
    assert not task.done()
    assert await astop(graph, CONFIG, run_id="a", wait=5) is False  # again, and now no model works
    assert (await task).stopped


async def test_waits_for_a_run_that_has_not_begun(saver):
    graph = agent(saver, [ai(SLOW * 20)], before=[SlowEnd()])
    waiting = asyncio.create_task(astop(graph, CONFIG, run_id="a", wait=5))
    await asyncio.sleep(0.05)
    task = asyncio.create_task(run(graph, run_id="a"))
    assert await waiting is False
    await nothing_comes_later(graph, task)
    with pytest.raises(TimeoutError):
        await astop(graph, CONFIG, run_id="never", wait=0.05)


async def test_waits_for_a_run_that_was_stopped_before_its_first_call(saver):
    graph, control = agent(saver, [ai(SLOW)], before=[SlowEnd()]), Stop(run_id="a")
    control.stop()
    task = asyncio.create_task(graph.ainvoke(say(), CONFIG, control=control))
    assert await astop(graph, CONFIG, run_id="a", wait=5) is False
    await nothing_comes_later(graph, task)


@tool
async def pay(n: int) -> str:
    """Asks first."""
    return f"{n}: {interrupt(n)}"


async def test_waits_at_an_interrupt(saver):
    graph = agent(saver, [ai("", tc("pay", n=1), tc("pay", n=2))], [pay])
    await run(graph, run_id="a", durability="sync")
    assert await astop(graph, CONFIG, run_id="a", wait=1) is False
    first, _ = await aopen_interrupts(graph, CONFIG)
    await run(graph, await aresume(graph, {first.id: "yes"}, CONFIG), run_id="b", durability="sync")
    with pytest.raises(TimeoutError):  # the other one may as well be a tool that works again
        await astop(graph, CONFIG, run_id="b", wait=0.05)


async def test_does_not_trust_a_failed_run(saver):
    graph = agent(saver, [ai("hi")], before=[Breaks()])
    with pytest.raises(ValueError, match="it broke"):
        await run(graph, run_id="a", durability="sync")
    with pytest.raises(TimeoutError):
        await astop(graph, CONFIG, run_id="a", wait=0.05)


async def test_does_not_wait_for_a_dead_server(saver):
    DIED.clear()
    graph = agent(saver, [ai("", tc("deadly"))], [deadly])
    await die(graph, saver, stop_it=False, run_id="a")
    assert await astop(graph, CONFIG, run_id="a", wait=5) is True


def test_waits_for_the_end_sync():
    with open_sync_saver("memory") as saver, ThreadPoolExecutor() as pool:
        graph, reached = agent(saver, [ai(SLOW * 20)], before=[SlowEnd()]), threading.Event()
        control = Stop(check_every=FAST, run_id="a")

        def work():
            for _ in graph.stream(say(), CONFIG, control=control, stream_mode="messages"):
                reached.set()

        task = pool.submit(work)
        assert reached.wait(20)
        with pytest.raises(TimeoutError):
            stop(graph, CONFIG, run_id="a", wait=0.05)
        stop(graph, CONFIG, run_id="a", wait=5)
        then = graph.get_state(CONFIG).config
        task.result(20)
        assert graph.get_state(CONFIG).config == then

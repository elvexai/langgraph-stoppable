"""Sync graphs, and sync tools in async graphs. Nothing can be cancelled there: it ends by itself, or is left behind."""

import asyncio
import logging
import threading
import time

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START
from langgraph.errors import ParentCommand
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, interrupt

from fakes import Scripted, ai, problem, tc
from helpers import CONFIG, SLOW, results, say, until
from langgraph_stoppable import (
    NotWaiting,
    SharedTask,
    Stop,
    StopNotices,
    carry_on,
    mark_of,
    open_interrupts,
    reply,
    resume,
    stopped,
    tool_call,
)
from langgraph_stoppable.middleware import StoppableMiddleware, deepagents_middleware


def agent(turns, tools=(), before=(), saver=None, delay=0.002, **options):
    saver = saver or InMemorySaver()
    model = Scripted(turns=turns, seen=[], delay=delay)
    middleware = [*before, StoppableMiddleware(saver, **options)]
    return model, create_agent(model, list(tools), middleware=middleware, checkpointer=saver)


def messages_of(graph):
    return graph.get_state(CONFIG).values["messages"]


def stop_when(graph, seen):
    stop, shown = Stop(), ""
    for part, _ in graph.stream(say(), CONFIG, control=stop, stream_mode="messages"):
        shown += part.text if part.type == "AIMessageChunk" else ""
        if not stop.stopped and seen(part):
            stop.stop()
    return shown


def stop_on(graph, started: threading.Event):
    """Stops from another thread. Gives back how long the run went on after it."""
    stop, at = Stop(), []

    def press():
        assert started.wait(5)
        time.sleep(0.01)
        at.append(time.monotonic())
        stop.stop()

    threading.Thread(target=press).start()
    graph.invoke(say(), CONFIG, control=stop)
    return time.monotonic() - at[0]


def test_keeps_the_text_and_goes_on(caplog):
    model, graph = agent([ai(SLOW), ai("fine")], delay=0.01)
    with caplog.at_level(logging.WARNING):
        shown = stop_when(graph, lambda m: "three" in m.text)
        time.sleep(0.05)  # the model's thread hears about it at its next token
    _, cut, note = messages_of(graph)
    assert "three" in cut.text and "eight" not in cut.text and shown == cut.text
    assert mark_of(note) == "note" and not graph.get_state(CONFIG).tasks
    assert not caplog.records
    assert not [t for t in threading.enumerate() if t.name == "stoppable"]
    graph.invoke(say("and now?"), CONFIG)
    assert [m.text for m in model.seen[1]] == ["hi", cut.text, "[The user stopped you here.]", "and now?"]


def test_nobody_hears_what_the_conversation_does_not_have():
    """The model's thread goes on until its next token. That one must not reach the screen any more."""

    class Screen(BaseCallbackHandler):
        text = ""

        def on_llm_new_token(self, token, *, chunk, **kwargs):
            self.text += chunk.message.text

    screen, stop = Screen(), Stop()
    _, graph = agent([ai(SLOW)], delay=0.01)
    for part, _ in graph.stream(say(), {**CONFIG, "callbacks": [screen]}, control=stop, stream_mode="messages"):
        if "three" in part.text:
            stop.stop()
    time.sleep(0.05)
    assert screen.text == messages_of(graph)[1].text


def test_a_model_that_says_nothing_is_left_behind():
    began, go_on = threading.Event(), threading.Event()

    class Stuck(Scripted):
        def _stream(self, *args, **kwargs):
            began.set()
            go_on.wait(5)
            yield from super()._stream(*args, **kwargs)

    saver = InMemorySaver()
    model = Stuck(turns=[ai("too late")], seen=[])
    graph = create_agent(model, [], middleware=[StoppableMiddleware(saver)], checkpointer=saver)
    assert stop_on(graph, began) < 1
    go_on.set()
    time.sleep(0.02)
    assert [mark_of(m) for m in messages_of(graph)] == [None, "note"]


def test_stopped_before_the_run_starts():
    model, graph = agent([ai("never")])
    stop = Stop()
    stop.stop()
    graph.invoke(say(), CONFIG, control=stop)
    assert not model.seen and len(messages_of(graph)) == 2


def test_changes_nothing_without_a_stop():
    @tool
    def quick(n: str) -> str:
        "q"
        return n

    turns, seen = [ai("look", tc("quick", n="1")), ai("done")], []
    for control in ({}, {"control": Stop()}):
        _, graph = agent(turns, [quick])
        seen.append([(m.type, m.text) for m in graph.invoke(say(), CONFIG, **control)["messages"]])
    plain = create_agent(Scripted(turns=turns, seen=[]), [quick])
    seen.append([(m.type, m.text) for m in plain.invoke(say())["messages"]])
    assert seen[0] == seen[1] == seen[2]


def test_errors_come_through():
    class Broken(Scripted):
        def _stream(self, *args, **kwargs):
            raise ConnectionError("no line")

    graph = create_agent(Broken(), [], middleware=[StoppableMiddleware()])
    with pytest.raises(ConnectionError, match="no line"):
        graph.invoke(say(), control=Stop())


def the_tools(started, over):
    """`started` is set by the slow ones, `over` by the deaf one when it's done."""

    @tool
    def fast(n: str) -> str:
        "f"
        return "fast is done"

    @tool
    def polite(n: str) -> str:
        "p"
        started.set()
        for i in range(500):
            if stopped():
                return f"did {i} of 500"
            time.sleep(0.01)
        return "all"

    @tool
    def waits(n: str) -> str:
        "w"
        started.set()
        return "woke up" if stopped(wait=30) else "slept"

    @tool
    def deaf(n: str) -> str:
        "d"
        started.set()
        time.sleep(0.2)
        over.set()
        return "deaf is done"

    return [fast, polite, waits, deaf]


def run_and_stop(mode, graph, started):
    if mode == "sync":
        return stop_on(graph, started)

    async def run():
        stop = Stop()
        task = asyncio.create_task(graph.ainvoke(say(), CONFIG, control=stop))
        await until(started.is_set)
        await asyncio.sleep(0.01)
        at = time.monotonic()
        stop.stop()
        await task
        return time.monotonic() - at

    return asyncio.run(run())


both = pytest.mark.parametrize("mode", ["sync", "async"])


@both
def test_a_tool_that_checks_says_how_far_it_came(mode):
    class Count(AgentMiddleware):
        """A stop skips the next model step for everybody, not only the model."""

        steps = 0

        def wrap_model_call(self, request, handler):
            self.steps += 1
            return handler(request)

        async def awrap_model_call(self, request, handler):
            self.steps += 1
            return await handler(request)

    started, count = threading.Event(), Count()
    calls = [tc("polite", n="1"), tc("fast", n="2"), tc("waits", n="3")]
    _, graph = agent([ai("look", *calls)], the_tools(started, threading.Event()), before=[count])
    assert run_and_stop(mode, graph, started) < 1
    messages = messages_of(graph)
    texts = results(messages)
    assert texts["polite"].startswith("did ") and texts["fast"] == "fast is done" and texts["waits"] == "woke up"
    assert not problem(messages) and mark_of(messages[-1]) == "note"
    assert all(mark_of(m) is None for m in messages[:-1]) and count.steps == 1


@both
@pytest.mark.parametrize(("timeout", "expected"), [(5, "deaf is done"), (0.01, StopNotices().unfinished)])
def test_a_tool_that_does_not_check(mode, timeout, expected):
    started, over = threading.Event(), threading.Event()
    _, graph = agent([ai("look", tc("deaf", n="1"))], the_tools(started, over), stop_timeout=timeout)
    took = run_and_stop(mode, graph, started)
    assert results(messages_of(graph)) == {"deaf": expected}
    assert over.wait(1) and (timeout == 5 or mode == "async" or took < 0.15)


@both
def test_an_agent_in_a_sync_tool_ends_too(mode):
    """It has no middleware from here, and its author did nothing for stops."""
    started, inner = threading.Event(), Scripted(turns=[ai(SLOW * 200)], seen=[], delay=0.005)

    @tool
    def helper(n: str) -> str:
        "h"
        started.set()
        return create_agent(inner, []).invoke(say())["messages"][-1].text

    _, graph = agent([ai("look", tc("helper", n="1"))], [helper])
    assert run_and_stop(mode, graph, started) < 3  # the whole reply takes 8 seconds
    assert results(messages_of(graph)) == {"helper": StopNotices().unfinished}


@both
def test_an_agent_with_the_middleware_in_a_tool(mode):
    """It shares the stop, but neither the note nor the tools that are busy."""
    started = threading.Event()

    @tool
    def helper(n: str) -> str:
        "h"
        inner = create_agent(
            Scripted(turns=[ai(SLOW * 200)], seen=[], delay=0.005), [], middleware=[StoppableMiddleware()]
        )
        started.set()
        return inner.invoke(say())["messages"][-2].text

    _, graph = agent([ai("look", tc("helper", n="1"))], [helper])
    assert run_and_stop(mode, graph, started) < 3  # the whole reply takes 8 seconds
    messages = messages_of(graph)
    assert mark_of(messages[-1]) == "note" and not problem(messages)


@both
def test_an_interrupt_inside_a_tool_of_an_agent_with_the_middleware(mode):
    @tool
    def asks() -> str:
        "a"
        return interrupt("ok?")

    @tool
    def helper(n: str) -> str:
        "h"
        turns = [ai("", tc("asks")), ai("inner done")]
        inner = create_agent(Scripted(turns=turns, seen=[]), [asks], middleware=[StoppableMiddleware()])
        return inner.invoke(say())["messages"][-1].text

    _, graph = agent([ai("look", tc("helper", n="1"))], [helper])
    if mode == "sync":
        graph.invoke(say(), CONFIG, control=Stop())
    else:
        asyncio.run(asyncio.wait_for(graph.ainvoke(say(), CONFIG, control=Stop()), 5))
    assert [q.value for q in open_interrupts(graph, CONFIG)] == ["ok?"]


def test_an_interrupt_waits_for_the_tools_beside_it():
    started = threading.Event()

    @tool
    def asks(n: str) -> str:
        "a"
        return interrupt("?")

    tools = [*the_tools(started, threading.Event()), asks]
    _, graph = agent([ai("look", tc("asks", n="1"), tc("polite", n="2"))], tools)
    stop_on(graph, started)
    texts = results(messages_of(graph))
    assert not graph.get_state(CONFIG).tasks
    assert texts["asks"] == StopNotices().waiting and texts["polite"].startswith("did ")


def test_nobody_asks_for_approval_after_a_stop():
    started, ran = threading.Event(), []

    @tool
    def fast(n: str) -> str:
        "f"
        ran.append(n)
        return "done"

    class SlowNode(AgentMiddleware):
        def after_model(self, state, runtime):
            started.set()
            time.sleep(0.05)

    saver = InMemorySaver()
    model = Scripted(turns=[ai("look", tc("fast", n="1"))], seen=[])
    middleware = [HumanInTheLoopMiddleware(interrupt_on={"fast": True}), StoppableMiddleware(saver), SlowNode()]
    graph = create_agent(model, [fast], middleware=middleware, checkpointer=saver)
    stop_on(graph, started)
    assert not graph.get_state(CONFIG).interrupts and not ran and not problem(messages_of(graph))


def test_a_handoff_that_ends_after_the_stop():
    started, went = threading.Event(), []

    def handoff(request):
        started.set()
        while not stopped(wait=1):
            pass
        raise ParentCommand(Command(graph="", goto="other"))

    def node(state):
        try:
            tool_call(ToolCallRequest(tc("handoff"), None, state, None), handoff)
        except ParentCommand:
            went.append("other")

    graph = StateGraph(MessagesState).add_node("n", node).add_edge(START, "n").compile(checkpointer=InMemorySaver())
    stop_on(graph, started)
    assert went == ["other"]


def own_graph(model, tools, saver):
    def llm(state):
        return {"messages": reply(model.invoke, state["messages"], saver=saver)}

    graph = StateGraph(MessagesState)
    graph.add_node("llm", llm)
    graph.add_node("tools", ToolNode(tools, wrap_tool_call=tool_call))
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")
    return graph.compile(checkpointer=saver)


def test_own_graph():
    started = threading.Event()
    model = Scripted(turns=[ai("look", tc("polite", n="1"), tc("fast", n="2")), ai("fine")], seen=[])
    graph = own_graph(model, the_tools(started, threading.Event()), InMemorySaver())
    stop_on(graph, started)
    messages = messages_of(graph)
    assert results(messages)["polite"].startswith("did ") and mark_of(messages[-1]) == "note"
    assert len(model.seen) == 1
    assert graph.invoke(say("go on"), CONFIG, control=Stop())["messages"][-1].text == "fine"


def test_deepagents():
    from deepagents import create_deep_agent

    started = threading.Event()
    model = Scripted(turns=[ai("look", tc("polite", n="1"))], seen=[])
    tools = the_tools(started, threading.Event())
    graph = create_deep_agent(model, tools=tools, middleware=deepagents_middleware(), checkpointer=InMemorySaver())
    stop_on(graph, started)
    messages = messages_of(graph)
    assert results(messages)["polite"].startswith("did ") and mark_of(messages[-1]) == "note"


def bank(paid, saver, *names):
    @tool
    def pay(n: str) -> str:
        "p"
        if interrupt(f"pay {n}?") != "yes":
            return f"refused {n}"
        paid.append(n)
        return f"paid {n}"

    model = Scripted(turns=[ai("look", *[tc("pay", n=n) for n in names]), ai("fine")], seen=[])
    return model, pay, saver


def test_resume():
    paid = []
    model, pay, saver = bank(paid, InMemorySaver(), "a", "b")
    graph = create_agent(model, [pay], middleware=[StoppableMiddleware(saver)], checkpointer=saver)
    graph.invoke(say(), CONFIG, control=Stop())
    ids = {q.value: q.id for q in open_interrupts(graph, CONFIG)}
    command = resume(graph, {ids["pay b?"]: "yes"}, CONFIG)
    with pytest.raises(NotWaiting):  # a double click
        resume(graph, {ids["pay b?"]: "yes"}, CONFIG)
    # the worker dies here, so another one carries on
    assert [q.value for q in open_interrupts(graph, CONFIG)] == ["pay a?"]
    lost = carry_on(graph, CONFIG)
    assert lost.resume[ids["pay b?"]] == command.resume[ids["pay b?"]] == "yes" and ids["pay a?"] not in lost.resume
    graph.invoke(lost, CONFIG, control=Stop())
    assert paid == ["b"]
    graph.invoke(resume(graph, {ids["pay a?"]: "no"}, CONFIG), CONFIG, control=Stop())
    assert paid == ["b"] and not open_interrupts(graph, CONFIG) and carry_on(graph, CONFIG) is None


def test_refuses_a_shared_task():
    model, pay, saver = bank([], InMemorySaver(), "a", "b")
    graph = own_graph(model, [pay], saver)
    graph.invoke(say(), CONFIG, control=Stop())
    first = open_interrupts(graph, CONFIG)[0].id
    with pytest.raises(SharedTask):
        resume(graph, {first: "yes"}, CONFIG)
    assert resume(graph, {first: "yes"}, CONFIG, allow_shared_task=True).resume == {first: "yes"}


def test_a_stop_while_it_saves_that_a_tool_was_approved():
    paid, stop = [], Stop()

    class Slow(InMemorySaver):
        def put_writes(self, config, writes, *args, **kwargs):
            super().put_writes(config, writes, *args, **kwargs)
            if writes[0][0] == "__stoppable_resumed__":
                stop.stop()

    model, pay, saver = bank(paid, Slow(), "a")
    graph = create_agent(model, [pay], middleware=[StoppableMiddleware(saver)], checkpointer=saver)
    graph.invoke(say(), CONFIG, control=Stop())
    [question] = open_interrupts(graph, CONFIG)
    graph.invoke(Command(resume={question.id: "yes"}), CONFIG, control=stop)
    assert stop.stopped and paid == []
    assert results(messages_of(graph)) == {"pay": StopNotices().unfinished}


def test_a_message_instead_of_resuming_keeps_the_real_results():
    model, pay, saver = bank([], InMemorySaver(), "a")
    model.turns[0] = ai("look", tc("pay", n="a"), tc("fast", n="2"))
    tools = the_tools(threading.Event(), threading.Event())
    graph = create_agent(model, [pay, *tools], middleware=[StoppableMiddleware(saver)], checkpointer=saver)
    graph.invoke(say(), CONFIG)
    graph.invoke(say("never mind"), CONFIG)
    assert results(messages_of(graph)) == {"pay": StopNotices().waiting, "fast": "fast is done"}


def test_stopped_can_wait():
    at = time.monotonic()
    assert stopped(wait=0.05) is False  # also without a graph
    assert time.monotonic() - at >= 0.05
    began, seen = threading.Event(), []

    def node(state):
        seen.append(stopped(wait=0.02))
        began.set()
        seen.append(stopped(wait=30))
        seen.append(stopped(wait=30))

    graph = StateGraph(MessagesState).add_node("n", node).add_edge(START, "n").compile(checkpointer=InMemorySaver())
    assert stop_on(graph, began) < 1
    assert seen == [False, True, True]

"""Resuming after an interrupt, one situation at a time."""

import asyncio
import itertools
import uuid
from typing import Annotated, TypedDict

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Send, interrupt

from fakes import Scripted, ai, tc
from helpers import CONFIG
from langgraph_stoppable import (
    NotWaiting,
    SharedTask,
    Stop,
    StopNotices,
    acarry_on,
    aopen_interrupts,
    areply,
    aresume,
    atool_call,
    mark_of,
)
from langgraph_stoppable._shared import UNSURE
from langgraph_stoppable.middleware import RepairMiddleware, StoppableMiddleware
from savers import POSTGRES, database
from world import own_graph


class Crash(BaseException):
    pass


class Mortal(InMemorySaver):
    """A dead worker saves nothing more. LangGraph would still save the decision if a tool only failed."""

    dead = False

    async def aput_writes(self, *args, **kwargs):
        if not self.dead:
            await super().aput_writes(*args, **kwargs)


def bank(paid, saver, *names, make=None, crash=()):
    @tool
    async def pay(n: str) -> str:
        "p"
        if interrupt(f"pay {n}?") != "yes":
            return f"refused {n}"
        if n in crash:
            crash.remove(n)
            saver.dead = True
            raise Crash
        if n == "two interrupts" and interrupt("really?") != "yes":
            return "refused after all"
        paid.append(n)
        return f"paid {n}"

    model = Scripted(turns=[ai("look", *[tc("pay", n=n) for n in names]), ai("fine")], seen=[])
    if make:
        return make(model, [pay], saver)
    return create_agent(model, [pay], middleware=[StoppableMiddleware(saver)], checkpointer=saver)


async def ask(graph):
    await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG, control=Stop())
    return {q.value: q.id for q in await aopen_interrupts(graph, CONFIG)}


async def go(graph, command):
    await graph.ainvoke(command, CONFIG, control=Stop())


async def test_one_by_one():
    paid = []
    graph = bank(paid, InMemorySaver(), "a", "b", "c")
    ids = await ask(graph)
    await go(graph, await aresume(graph, {ids["pay b?"]: "yes"}, CONFIG))
    assert paid == ["b"]
    assert {q.value for q in await aopen_interrupts(graph, CONFIG)} == {"pay a?", "pay c?"}
    await go(graph, await aresume(graph, {ids["pay a?"]: "no", ids["pay c?"]: "yes"}, CONFIG))
    assert paid == ["b", "c"] and not await aopen_interrupts(graph, CONFIG)


async def test_old_and_double_decisions():
    paid = []
    graph = bank(paid, InMemorySaver(), "a", "b")
    ids = await ask(graph)
    command = await aresume(graph, {ids["pay a?"]: "yes"}, CONFIG)
    with pytest.raises(NotWaiting) as error:  # a double click, before the graph even runs
        await aresume(graph, {ids["pay a?"]: "yes"}, CONFIG)
    assert error.value.ids == {ids["pay a?"]}
    await go(graph, command)
    for wrong in ({ids["pay a?"]: "yes"}, {"made up": "yes"}, {}):
        with pytest.raises(NotWaiting):
            await aresume(graph, wrong, CONFIG)
    await graph.ainvoke({"messages": [HumanMessage("never mind")]}, CONFIG, control=Stop())
    with pytest.raises(NotWaiting):
        await aresume(graph, {ids["pay b?"]: "yes"}, CONFIG)
    results = [m.text for m in (await graph.aget_state(CONFIG)).values["messages"] if m.type == "tool"]
    assert paid == ["a"] and results == ["paid a", StopNotices().waiting]


async def test_refuses_a_shared_task():
    def make(model, tools, saver):
        return own_graph("own toolnode", model, tools, saver, 5)

    paid = []
    graph = bank(paid, InMemorySaver(), "a", "b", make=make)
    ids = await ask(graph)
    [id] = ids.values()
    with pytest.raises(SharedTask):
        await aresume(graph, {id: "yes"}, CONFIG)
    assert await aopen_interrupts(graph, CONFIG), "a refused `resume` must not count"
    await aresume(graph, {id: "yes"}, CONFIG, allow_shared_task=True)
    alone = bank(paid, InMemorySaver(), "a", make=make)
    await go(alone, await aresume(alone, dict.fromkeys((await ask(alone)).values(), "yes"), CONFIG))
    assert paid == ["a"]


async def test_one_task_per_call_is_fine():
    paid = []
    graph = bank(paid, InMemorySaver(), "a", "b", make=lambda m, t, s: own_graph("own subgraph", m, t, s, 5))
    ids = await ask(graph)
    await go(graph, await aresume(graph, {ids["pay b?"]: "yes"}, CONFIG))
    assert paid == ["b"]


async def test_a_crash_after_the_decision():
    paid, saver = [], Mortal()
    graph = bank(paid, saver, "a", crash=["a"])
    [id] = (await ask(graph)).values()
    with pytest.raises(Crash):
        await go(graph, await aresume(graph, {id: "yes"}, CONFIG))
    saver.dead = False
    assert (await graph.aget_state(CONFIG)).interrupts, "LangGraph itself asks again. If not, we may not be needed"
    assert not await aopen_interrupts(graph, CONFIG), "it was resumed already"
    with pytest.raises(NotWaiting):
        await aresume(graph, {id: "no"}, CONFIG)
    await go(graph, await acarry_on(graph, CONFIG))
    assert paid == ["a"]


class LateSaver(InMemorySaver):
    """The last save of a dead worker lands while the next one is already looking."""

    held = None
    reads = 0

    async def aput_writes(self, config, writes, task_id, task_path=""):
        if any(channel == "__resume__" for channel, _ in writes):
            self.held, self.reads = (config, writes, task_id, task_path), 0
        else:
            await super().aput_writes(config, writes, task_id, task_path)

    async def aget_tuple(self, config):
        found = await super().aget_tuple(config)
        self.reads += 1
        if self.held and self.reads == 2:
            await super().aput_writes(*self.held)
        return found


async def test_a_yes_never_counts_for_the_next_interrupt():
    paid, saver = [], LateSaver()
    graph = bank(paid, saver, "two interrupts")
    [id] = (await ask(graph)).values()
    await go(graph, await aresume(graph, {id: "yes"}, CONFIG))
    assert saver.held, "LangGraph saves the first decision together with the second interrupt"
    saver.reads = 0
    command = await acarry_on(graph, CONFIG)
    assert saver.reads >= 2
    await go(graph, command)
    assert paid == [] and [q.value for q in await aopen_interrupts(graph, CONFIG)] == ["really?"]


async def test_a_lost_decision_beside_an_open_interrupt():
    paid, saver = [], Mortal()
    graph = bank(paid, saver, "a", "b", crash=["a"])
    ids = await ask(graph)
    with pytest.raises(Crash):
        await go(graph, await aresume(graph, {ids["pay a?"]: "yes"}, CONFIG))
    saver.dead = False
    assert [q.value for q in await aopen_interrupts(graph, CONFIG)] == ["pay b?"]
    await go(graph, await acarry_on(graph, CONFIG))
    assert paid == ["a"] and [q.value for q in await aopen_interrupts(graph, CONFIG)] == ["pay b?"]
    await go(graph, await aresume(graph, {ids["pay b?"]: "no"}, CONFIG))
    assert paid == ["a"] and not await aopen_interrupts(graph, CONFIG)


@pytest.mark.parametrize("lost", [True, False])
async def test_a_stop_while_a_resumed_interrupt_is_asked_again(lost):
    """The tool may have paid before the crash, so "it was waiting for approval" would be wrong."""
    paid, saver, stop = [], Mortal(), Stop()

    @tool
    async def pay(n: str) -> str:
        "p"
        if n == "b" and paid:
            await asyncio.sleep(0.02)  # until "a" has asked again, and "c" too
            stop.stop()
            await asyncio.sleep(5)
        if interrupt(f"pay {n}?") != "yes":
            return "refused"
        paid.append(n)
        saver.dead = True
        raise Crash

    def make(model, _, saver):
        return create_agent(model, [pay], middleware=[StoppableMiddleware(saver)], checkpointer=saver)

    graph = bank(paid, saver, "a", "b", *([] if lost else ["c"]), make=make)
    ids = await ask(graph)
    with pytest.raises(Crash):
        await go(graph, await aresume(graph, {ids["pay a?"]: "yes"}, CONFIG))
    saver.dead = False
    await graph.ainvoke(await aresume(graph, {ids["pay b?"]: "yes"}, CONFIG), CONFIG, control=stop)
    results = [m.text for m in (await graph.aget_state(CONFIG)).values["messages"] if m.type == "tool"]
    texts = StopNotices()
    assert paid == ["a"] and results == [texts.unfinished, texts.unfinished, *([] if lost else [texts.waiting])]


async def after_a_new_message(graph):
    await graph.ainvoke({"messages": [HumanMessage("something else")]}, CONFIG, control=Stop())
    messages = (await graph.aget_state(CONFIG)).values["messages"]
    return [mark_of(m) or m.text for m in messages if m.type == "tool"]


def asks_first(model, tools, saver):
    middleware = [HumanInTheLoopMiddleware(interrupt_on={"pay": True}), StoppableMiddleware(saver)]
    return create_agent(model, tools, middleware=middleware, checkpointer=saver)


async def test_a_new_message_while_a_tool_waits():
    paid = []
    graph = bank(paid, InMemorySaver(), "a", "b", "c")
    ids = await ask(graph)
    await go(graph, await aresume(graph, {ids["pay b?"]: "yes"}, CONFIG))
    assert await after_a_new_message(graph) == ["waiting", "paid b", "waiting"] and paid == ["b"]


@pytest.mark.parametrize(("shape", "mark"), [("own send", "waiting"), ("own toolnode", "unfinished")])
async def test_a_new_message_while_a_tool_of_a_custom_graph_waits(shape, mark):
    """In a shared task, nobody knows what the tools beside it did."""
    graph = bank([], InMemorySaver(), "a", "b", make=lambda *its: own_graph(shape, *its, 5))
    await ask(graph)
    assert await after_a_new_message(graph) == [mark, mark]


async def test_a_new_message_while_middleware_waits():
    @tool
    def look() -> str:
        "l"
        return "seen"

    @tool
    def pay() -> str:
        "p"
        raise AssertionError("nobody approved this")

    model = Scripted(turns=[ai("", tc("pay"), tc("look"), tc("pay")), ai("fine")], seen=[])
    graph = asks_first(model, [look, pay], InMemorySaver())
    await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
    # LangChain doesn't ask about "look", so nothing says that this one waited
    assert await after_a_new_message(graph) == ["waiting", "unfinished", "waiting"]


@pytest.mark.parametrize("stop", [True, False])
@pytest.mark.parametrize(
    ("how", "durability"),
    # With "exit", LangGraph itself forgets what it was given if the run dies
    [("aresume", "exit"), *itertools.product(["aresume", "by id", "plain"], ["sync", "async"])],
)
async def test_a_new_message_after_a_crash_of_an_approved_tool(how, stop, durability):
    """It may have paid, so "it was waiting for approval" would make the model pay again."""
    saver = Mortal()
    graph = bank([], saver, "a", crash=["a"])
    [id] = (await ask(graph)).values()
    yes = {"by id": Command(resume={id: "yes"}), "plain": Command(resume="yes")}
    with pytest.raises(Crash):
        command = await aresume(graph, {id: "yes"}, CONFIG) if how == "aresume" else yes[how]
        await graph.ainvoke(command, CONFIG, durability=durability, **({"control": Stop()} if stop else {}))
    saver.dead = False
    assert await after_a_new_message(graph) == ["unfinished"]


async def test_a_stop_while_it_saves_that_a_tool_was_approved():
    paid, stop = [], Stop()

    class Slow(InMemorySaver):
        async def aput_writes(self, config, writes, *args, **kwargs):
            await super().aput_writes(config, writes, *args, **kwargs)
            if writes[0][0] == "__stoppable_resumed__":
                stop.stop()

    graph = bank(paid, Slow(), "a")
    [id] = (await ask(graph)).values()
    await graph.ainvoke(Command(resume={id: "yes"}), CONFIG, control=stop)
    assert stop.stopped and paid == []
    assert await after_a_new_message(graph) == ["unfinished"]


@pytest.mark.parametrize("how", ["tool", "middleware"])
async def test_a_new_message_while_a_subagent_waits(how):
    """The subagent may have done something before it asked."""
    paid = []

    @tool
    def pay() -> str:
        "p"
        paid.append("first")
        return "paid"

    @tool
    def helper() -> str:
        "h"
        return interrupt("more?") if how == "tool" else "helped"

    inner = Scripted(turns=[ai("", tc("pay")), ai("", tc("helper")), ai("done")], seen=[])
    middleware = [HumanInTheLoopMiddleware(interrupt_on={"helper": True})] if how == "middleware" else []
    subagent = create_agent(inner, [pay, helper], middleware=middleware)

    @tool("helper")
    async def delegate() -> str:
        "d"
        return (await subagent.ainvoke({"messages": [HumanMessage("go")]}))["messages"][-1].text

    for shape in ("agent", "own toolnode"):
        paid.clear()
        inner.turns[:] = [ai("", tc("pay")), ai("", tc("helper")), ai("done")]
        inner.seen.clear()
        saver, model = InMemorySaver(), Scripted(turns=[ai("", tc("helper")), ai("fine")], seen=[])
        if shape == "agent":
            graph = create_agent(model, [delegate], middleware=[StoppableMiddleware(saver)], checkpointer=saver)
        else:
            graph = own_graph(shape, model, [delegate], saver, 5)
        await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG, control=Stop())
        assert await aopen_interrupts(graph, CONFIG) and paid == ["first"]
        assert await after_a_new_message(graph) == ["unfinished"]


@pytest.mark.parametrize("requests", [None, "pay", [None, {}, {"name": None}, {"name": ["pay"]}]])
async def test_a_new_message_after_an_interrupt_that_only_looks_like_one_of_middleware(requests):
    @tool
    def pay() -> str:
        "p"
        return interrupt({"action_requests": requests})

    model = Scripted(turns=[ai("", tc("pay")), ai("fine")], seen=[])
    graph = own_graph("own toolnode", model, [pay], InMemorySaver(), 5)
    await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
    assert await after_a_new_message(graph) == ["unfinished"]


@pytest.mark.parametrize("crashes", [True, False])
@pytest.mark.parametrize("shape", ["repair only", "own node"])
async def test_a_new_message_after_a_tool_that_nobody_watched_was_approved(shape, crashes):
    """LangGraph doesn't save that somebody approved it, and neither does this package. So it's never sure."""
    saver = Mortal()

    @tool
    async def pay() -> str:
        "p"
        interrupt("pay?")
        saver.dead = True
        raise Crash

    model = Scripted(turns=[ai("", tc("pay")), ai("fine")], seen=[])
    if shape == "repair only":
        graph = create_agent(model, [pay], middleware=[RepairMiddleware(saver)], checkpointer=saver)
    else:

        async def llm(state):
            return {"messages": await areply(model.ainvoke, state["messages"], saver=saver)}

        async def work(call):
            return {"messages": [await pay.ainvoke(call)]}

        def each(state):
            return [Send("work", c) for c in state["messages"][-1].tool_calls] or END

        graph = StateGraph(MessagesState).add_node("llm", llm).add_node("work", work).add_edge(START, "llm")
        graph.add_conditional_edges("llm", each, ["work", END]).add_edge("work", "llm")
        graph = graph.compile(checkpointer=saver)
    await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
    [question] = await aopen_interrupts(graph, CONFIG)
    if crashes:
        with pytest.raises(Crash):
            await graph.ainvoke(Command(resume={question.id: "yes"}), CONFIG)
        saver.dead = False
    assert await after_a_new_message(graph) == ["unfinished"]


async def test_a_new_message_after_a_tool_of_a_shared_task_asked_like_middleware():
    paid = []

    @tool
    async def pay(n: str) -> str:
        "p"
        if n == "b":
            await asyncio.sleep(0.02)  # until the other one has paid
            return interrupt({"action_requests": [{"name": "pay"}]})
        paid.append(n)
        return "paid"

    model = Scripted(turns=[ai("", tc("pay", n="a"), tc("pay", n="b")), ai("fine")], seen=[])
    graph = own_graph("own toolnode", model, [pay], InMemorySaver(), 5)
    await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
    assert paid == ["a"] and await after_a_new_message(graph) == ["unfinished", "unfinished"]


@pytest.mark.parametrize("sent", ["the call", "the conversation"])
async def test_a_new_message_while_a_node_beside_a_crashed_tool_waits(sent):
    """The interrupt is of the other node, so it says nothing about the tool."""
    saver, model = Mortal(), Scripted(turns=[ai("", tc("pay")), ai("fine")], seen=[])

    async def llm(state):
        return {"messages": await areply(model.ainvoke, state["messages"], saver=saver)}

    async def gate(state):
        interrupt("go on?")

    async def work(state):
        await asyncio.sleep(0.05)  # until the interrupt is saved
        saver.dead = True
        raise Crash

    def both(state):
        calls = state["messages"][-1].tool_calls
        return ["gate", *[Send("work", c if sent == "the call" else state) for c in calls]] if calls else END

    graph = StateGraph(MessagesState).add_node("llm", llm).add_node("gate", gate).add_node("work", work)
    graph.add_edge(START, "llm").add_conditional_edges("llm", both, ["gate", "work", END])
    graph = graph.compile(checkpointer=saver)
    with pytest.raises(Crash):
        await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
    saver.dead = False
    assert await after_a_new_message(graph) == ["unfinished"]


async def test_each_tool_only_saves_its_own_approval():
    saved = []

    class Counts(InMemorySaver):
        async def aput_writes(self, config, writes, *args, **kwargs):
            saved.extend(value for channel, value in writes if channel == "__stoppable_resumed__")
            await super().aput_writes(config, writes, *args, **kwargs)

    paid = []
    graph = bank(paid, Counts(), "a", "b", "c")
    ids = await ask(graph)
    await go(graph, Command(resume=dict.fromkeys(ids.values(), "yes")))
    assert sorted(paid) == ["a", "b", "c"] and sorted(saved) == sorted(ids.values())


async def test_a_new_message_after_a_decision_whose_run_never_showed_up():
    """The server that had the decision died, and nobody knows how far it got."""
    graph = bank([], InMemorySaver(), "a", "b")
    ids = await ask(graph)
    await aresume(graph, {ids["pay a?"]: "yes"}, CONFIG)
    assert await after_a_new_message(graph) == ["unfinished", "unfinished"]


async def test_a_new_message_after_a_crash_of_a_tool_that_middleware_approved():
    saver = Mortal()

    @tool
    async def pay() -> str:
        "p"
        saver.dead = True
        raise Crash

    graph = asks_first(Scripted(turns=[ai("", tc("pay")), ai("fine")], seen=[]), [pay], saver)
    await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
    with pytest.raises(Crash):
        await graph.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), CONFIG)
    saver.dead = False
    assert await after_a_new_message(graph) == ["unfinished"]


async def test_a_new_message_at_the_second_interrupt_of_a_tool():
    """After the first yes, it may have done something."""
    graph = bank([], InMemorySaver(), "two interrupts")
    [id] = (await ask(graph)).values()
    await go(graph, await aresume(graph, {id: "yes"}, CONFIG))
    assert await after_a_new_message(graph) == ["unfinished"]


async def test_a_new_message_while_a_tool_waits_beside_one_that_crashed():
    """Nothing says which of the two waits."""
    saver = Mortal()

    @tool
    async def pay(n: str) -> str:
        "p"
        if n == "a":
            interrupt("pay a?")
        await asyncio.sleep(0.05)  # until the interrupt is saved
        saver.dead = True
        raise Crash

    model = Scripted(turns=[ai("", tc("pay", n="a"), tc("pay", n="b")), ai("fine")], seen=[])
    graph = create_agent(model, [pay], middleware=[StoppableMiddleware(saver)], checkpointer=saver)
    with pytest.raises(Crash):
        await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
    saver.dead = False
    assert await after_a_new_message(graph) == ["unfinished", "unfinished"]


async def test_a_decision_never_runs_the_tool_of_another_one():
    """The first may still be running. `resume` can't tell that from a crash."""
    graph = bank([], InMemorySaver(), "a", "b")
    ids = await ask(graph)
    await aresume(graph, {ids["pay a?"]: "yes"}, CONFIG)
    command = await aresume(graph, {ids["pay b?"]: "yes"}, CONFIG)
    values = dict(command.resume)
    assert values.pop(UNSURE) and values == {ids["pay b?"]: "yes"}


class Slow(InMemorySaver):
    """Like a database: others get a turn while it works."""

    async def aget_tuple(self, config):
        await asyncio.sleep(0.005)
        return await super().aget_tuple(config)


async def savers(name, path):
    if name == "memory":
        yield Slow(), None
    elif name == "sqlite":
        async with (
            AsyncSqliteSaver.from_conn_string(str(path / "db")) as one,
            AsyncSqliteSaver.from_conn_string(str(path / "db")) as two,
        ):
            yield one, two
    else:
        async with (
            AsyncPostgresSaver.from_conn_string(database("postgres")) as one,
            AsyncPostgresSaver.from_conn_string(database("postgres")) as two,
        ):
            yield one, two


@pytest.mark.parametrize("kind", ["memory", "sqlite", *(["postgres"] if POSTGRES else [])])
async def test_clicks_at_the_same_moment(kind, tmp_path):
    """Only one counts. The other would resume the next interrupt of the tool, which nobody has seen."""
    async for saver, other in savers(kind, tmp_path):
        for _ in range(10):
            config = {"configurable": {"thread_id": uuid.uuid4().hex}}
            paid = []
            one = bank(paid, saver, "two interrupts", "b")
            two = one if kind == "memory" else bank(paid, other, "two interrupts", "b")
            await one.ainvoke({"messages": [HumanMessage("hi")]}, config, control=Stop())
            all_ = {q.id: "yes" for q in await aopen_interrupts(one, config)}
            first = {q.id: "yes" for q in await aopen_interrupts(one, config) if "two" in q.value}
            clicks = [aresume(g, a, config) for g, a in ((one, all_), (two, all_), (one, first), (two, first))]
            results = await asyncio.gather(*clicks, return_exceptions=True)
            asked = [r.resume for r in results if isinstance(r, Command)]
            assert all(isinstance(r, Command | NotWaiting) for r in results), results
            assert sum(next(iter(first)) in a for a in asked) == 1
            for resume in asked:
                await one.ainvoke(Command(resume=resume), config, control=Stop())
            assert "two interrupts" not in paid
            assert "really?" in [q.value for q in await aopen_interrupts(one, config)]


def called_in_a_node(make):
    """`resume` can't look into the inner graph here. The docs say what makes it safe."""

    def outer(model, tools, saver):
        inner = make(model, tools)

        async def call(state):
            return await inner.ainvoke(state)

        graph = StateGraph(MessagesState)
        graph.add_node("call", call)
        graph.add_edge(START, "call")
        return graph.compile(checkpointer=saver)

    return outer


@pytest.mark.parametrize("kind", ["create_agent", "Send"])
@pytest.mark.parametrize("wanted", ["a", "b"])
async def test_a_graph_called_in_a_node(kind, wanted):
    """The order of the interrupts changes from run to run, and the yes still goes to the right one."""
    paid, asked = [], []

    @tool
    async def pay(n: str) -> str:
        "p"
        asked.append(n)
        first_time = asked.count(n) == 1
        await asyncio.sleep(0.04 if (n == "b") == first_time else 0)
        if interrupt(f"pay {n}?") != "yes":
            return "refused"
        paid.append(n)
        return "paid"

    def make(model, tools):
        if kind == "create_agent":
            return create_agent(model, tools, middleware=[StoppableMiddleware()])
        return own_graph("own send", model, tools, None, 5000)

    graph = bank(
        paid, InMemorySaver(), "a", "b", make=lambda model, _, saver: called_in_a_node(make)(model, [pay], saver)
    )
    await graph.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG, control=Stop())
    while open_ := await aopen_interrupts(graph, CONFIG):
        await go(
            graph, await aresume(graph, {q.id: "yes" if q.value == f"pay {wanted}?" else "no" for q in open_}, CONFIG)
        )
    assert paid == [wanted]


@pytest.mark.parametrize("route", ["state", "calls", "other key"])
async def test_refuses_every_shared_task(route):
    key = "chat" if route == "other key" else "messages"
    tools: list = []
    saver = InMemorySaver()
    paid = []

    def make(model, given, saver):
        tools.extend(given)
        schema = TypedDict("schema", {key: Annotated[list, add_messages]})

        async def llm(state):
            return {key: await areply(model.ainvoke, state[key], messages_key=key)}

        def to(state):
            if not state[key][-1].tool_calls:
                return END
            send = {"state": state, "calls": state[key][-1].tool_calls}
            return Send("tools", send[route]) if route in send else "tools"

        graph = StateGraph(schema)
        graph.add_node("llm", llm)
        graph.add_node("tools", ToolNode(tools, messages_key=key, awrap_tool_call=atool_call))
        graph.add_edge(START, "llm")
        graph.add_edge("tools", "llm")
        graph.add_conditional_edges("llm", to, ["tools", END])
        return graph.compile(checkpointer=saver)

    for names, fine in ((("a", "b"), False), (("a",), True)):
        config = {"configurable": {"thread_id": str(names)}}
        graph = bank(paid, saver, *names, make=make)
        await graph.ainvoke({key: [HumanMessage("hi")]}, config, control=Stop())
        [pending, *_] = await aopen_interrupts(graph, config)
        if fine:
            await graph.ainvoke(await aresume(graph, {pending.id: "yes"}, config), config, control=Stop())
        else:
            with pytest.raises(SharedTask):
                await aresume(graph, {pending.id: "yes"}, config)
        tools.clear()
    assert paid == ["a"]


async def test_stopped_before_a_resumed_tool_goes_on():
    """It may have done something before it asked, so "not run" would be a lie."""
    paid = []
    graph = bank(paid, InMemorySaver(), "a")
    [id] = (await ask(graph)).values()
    stop = Stop()
    stop.stop()
    await graph.ainvoke(await aresume(graph, {id: "yes"}, CONFIG), CONFIG, control=stop)
    messages = (await graph.aget_state(CONFIG)).values["messages"]
    assert paid == [] and [m.text for m in messages if m.type == "tool"] == [StopNotices().unfinished]


async def test_nothing_to_carry_on():
    graph = bank([], InMemorySaver(), "a")
    assert await acarry_on(graph, CONFIG) is None
    assert await aopen_interrupts(graph, CONFIG) == []


async def test_what_langgraph_does_without_us():
    """The reason for ids: a plain decision from an old card approves whatever is asked now. If this fails, LangGraph
    got safer, and the docs should say so."""
    paid = []
    graph = bank(paid, InMemorySaver(), "something else")
    await ask(graph)
    await go(graph, Command(resume="yes"))
    assert paid == ["something else"]

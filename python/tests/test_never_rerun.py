"""Tools that must not run twice, one situation at a time. The random conversations look for it at any moment."""

import asyncio
import functools

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START
from langgraph.errors import GraphDrained
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

from fakes import Scripted, ai, tc
from helpers import CONFIG, until
from langgraph_stoppable import (
    Stop,
    StopNotices,
    acarry_on,
    aopen_interrupts,
    areply,
    aresume,
    astop,
    atool_call,
    carry_on,
    mark_of,
)
from langgraph_stoppable.middleware import StoppableMiddleware, deepagents_middleware

UNFINISHED = StopNotices().unfinished


class Crash(BaseException):
    pass


class Mortal(InMemorySaver):
    """A dead worker saves nothing more."""

    dead = False
    loses_replies = False  # as with `durability="async"`, when the worker dies before the checkpoint has arrived

    unreachable = False  # when a tool starts
    first_step = None

    async def aput_writes(self, *args, **kwargs):
        if not self.dead:
            await super().aput_writes(*args, **kwargs)

    def put_writes(self, *args, **kwargs):
        if not self.dead:
            super().put_writes(*args, **kwargs)

    async def aput(self, config, checkpoint, metadata, new_versions):
        step = metadata.get("stoppable_step")
        self.first_step = self.first_step or step
        if self.unreachable and metadata.get("stoppable_working") and step != self.first_step:
            raise ConnectionError("no database")
        messages = checkpoint["channel_values"].get("messages")
        if self.dead or (self.loses_replies and messages and getattr(messages[-1], "tool_calls", None)):
            return {"configurable": {**config["configurable"], "checkpoint_id": checkpoint["id"]}}
        return await super().aput(config, checkpoint, metadata, new_versions)


class Office:
    """Has a tool that must not run twice, and one that may. Each dies with the worker as often as it's told to."""

    def __init__(self, *calls, before=(), dies=("send",), make=None):
        self.did, self.saver, self.dies = [], Mortal(), list(dies)

        async def work(name, n):
            self.did.append(f"{name} {n}")
            if name in self.dies:
                self.dies.remove(name)
                await asyncio.sleep(0.02)  # the tools beside it have started too
                self.saver.dead = True
                raise Crash
            return f"did {name} {n}"

        @tool
        async def send(n: str) -> str:
            "s"
            return await work("send", n)

        @tool
        async def search(n: str) -> str:
            "s"
            return await work("search", n)

        @tool
        async def ask(n: str) -> str:
            "a"
            if interrupt(f"{n}?") != "yes":
                return "refused"
            return await work("ask", n)

        turns = [ai("look", *calls), ai("again", tc("send", n="later")), ai("fine")]
        self.model = Scripted(turns=turns, seen=[])
        self.tools = [send, search, ask]
        ours = StoppableMiddleware(self.saver, never_rerun=["send", "ask"])
        if make:
            self.graph = make(self.model, self.tools, self.saver)
        else:
            self.graph = create_agent(self.model, self.tools, middleware=[*before, ours], checkpointer=self.saver)

    async def crash(self, input, **options):
        with pytest.raises(Crash):
            await self.graph.ainvoke(input, CONFIG, control=Stop(), **options)
        self.saver.dead = False

    async def go(self, input):
        await asyncio.wait_for(self.graph.ainvoke(input, CONFIG, control=Stop()), 20)

    async def results(self):
        messages = (await self.graph.aget_state(CONFIG)).values["messages"]
        return [m.text for m in messages if m.type == "tool"]


def hi():
    return {"messages": [HumanMessage("hi")]}


@pytest.fixture(autouse=True)
def soon_dead(monkeypatch):
    monkeypatch.setattr("langgraph_stoppable._shared.BEAT", 0.05)
    monkeypatch.setattr("langgraph_stoppable._shared.DEAD", 0.15)


async def test_only_the_others_run_again():
    office = Office(tc("send", n="1"), tc("search", n="2"), dies=["send", "search"])
    await office.crash(hi())
    office.dies.clear()
    await office.go(await acarry_on(office.graph, CONFIG))
    assert sorted(office.did) == ["search 2", "search 2", "send 1", "send later"], "a new call runs"
    assert await office.results() == [UNFINISHED, "did search 2", "did send later"]
    marks = [mark_of(m) for m in (await office.graph.aget_state(CONFIG)).values["messages"] if m.type == "tool"]
    assert marks == ["unfinished", None, None]


async def test_what_happens_without_it():
    office = Office(tc("search", n="1"), dies=["search"])
    await office.crash(hi())
    await office.go(await acarry_on(office.graph, CONFIG))
    assert office.did == ["search 1", "search 1", "send later"]


async def test_not_after_a_second_crash_either():
    office = Office(tc("send", n="1"), tc("search", n="2"), dies=["send", "search", "search"])
    await office.crash(hi())
    await office.crash(await acarry_on(office.graph, CONFIG))
    office.dies.clear()
    await office.go(await acarry_on(office.graph, CONFIG))
    assert office.did.count("send 1") == 1 and (await office.results())[0] == UNFINISHED


async def test_a_crash_after_the_approval():
    office = Office(tc("ask", n="1"), dies=["ask"])
    await office.go(hi())
    [pending] = await aopen_interrupts(office.graph, CONFIG)
    await office.crash(await aresume(office.graph, {pending.id: "yes"}, CONFIG))
    await office.go(await acarry_on(office.graph, CONFIG))
    assert office.did == ["ask 1", "send later"]
    assert not await aopen_interrupts(office.graph, CONFIG)
    assert await office.results() == [UNFINISHED, "did send later"]


async def test_an_approval_runs_the_tool():
    office = Office(tc("ask", n="1"), tc("ask", n="2"), dies=[])
    await office.go(hi())
    ids = {q.value: q.id for q in await aopen_interrupts(office.graph, CONFIG)}
    assert await acarry_on(office.graph, CONFIG) is None, "nothing crashed"
    await office.go(await aresume(office.graph, {ids["1?"]: "yes"}, CONFIG))
    assert await acarry_on(office.graph, CONFIG) is None, "one has finished, and the other one waits"
    await office.go(await aresume(office.graph, {ids["2?"]: "yes"}, CONFIG))
    assert office.did == ["ask 1", "ask 2", "send later"]


@pytest.mark.parametrize("carries_on", [True, False])
async def test_one_still_waits_for_approval_beside_it(carries_on):
    """The one that waits is asked about again, and runs after a yes. The other one never runs again."""
    office = Office(tc("ask", n="1"), tc("ask", n="2"), dies=["ask"])
    await office.go(hi())
    ids = {q.value: q.id for q in await aopen_interrupts(office.graph, CONFIG)}
    await office.crash(await aresume(office.graph, {ids["1?"]: "yes"}, CONFIG))
    if carries_on:
        await office.go(await acarry_on(office.graph, CONFIG))
    [pending] = await aopen_interrupts(office.graph, CONFIG)
    assert pending.value == "2?" and office.did == ["ask 1"]
    await office.go(await aresume(office.graph, {pending.id: "yes"}, CONFIG))
    assert office.did == ["ask 1", "ask 2", "send later"]
    assert await office.results() == [UNFINISHED, "did ask 2", "did send later"]


async def test_nothing_to_carry_on_if_the_crashed_run_saved_nothing():
    """With "exit", the thread is back at the approval that it waited for. That's not something to go on with."""
    office = Office(tc("ask", n="1"))
    await office.go(hi())
    await office.crash(hi(), durability="exit")
    assert office.did == ["send later"]
    assert await acarry_on(office.graph, CONFIG) is None
    [pending] = await aopen_interrupts(office.graph, CONFIG)
    await office.go(await aresume(office.graph, {pending.id: "yes"}, CONFIG))
    assert (await office.results())[0] == "did ask 1"


async def test_a_stop_does_not_count_for_a_later_approval():
    """The run that saved itself last has died. The one that asks doesn't look for stops, so nothing of it is saved."""
    office = Office(tc("send", n="1"), before=[HumanInTheLoopMiddleware(interrupt_on={"search": True})])
    office.model.turns[1] = ai("again", tc("search", n="2"))
    await office.crash(hi())
    await office.graph.ainvoke(await acarry_on(office.graph, CONFIG), CONFIG, control=Stop(check_every=None))
    await astop(office.graph, CONFIG)
    assert await acarry_on(office.graph, CONFIG) is None
    [pending] = await aopen_interrupts(office.graph, CONFIG)
    yes = {"decisions": [{"type": "approve"}]}
    await office.go(await aresume(office.graph, {pending.id: yes}, CONFIG))
    assert office.did == ["send 1", "search 2"]


async def test_the_approval_middleware():
    office = Office(tc("send", n="1"), before=[HumanInTheLoopMiddleware(interrupt_on={"send": True})])
    await office.go(hi())
    yes = {"decisions": [{"type": "approve"}]}
    [pending] = await aopen_interrupts(office.graph, CONFIG)
    await office.crash(await aresume(office.graph, {pending.id: yes}, CONFIG))
    await office.go(await acarry_on(office.graph, CONFIG))
    [pending] = await aopen_interrupts(office.graph, CONFIG)  # about the new call
    assert office.did == ["send 1"]
    await office.go(await aresume(office.graph, {pending.id: yes}, CONFIG))
    assert office.did == ["send 1", "send later"]


async def test_after_a_planned_shutdown_it_runs():
    """No tool had started, so nothing is unsure."""
    office = Office(tc("send", n="1"), dies=[])
    office.model.delay = 0.02
    stop = Stop()
    run = asyncio.create_task(office.graph.ainvoke(hi(), CONFIG, control=stop))
    await until(lambda: office.model.seen)
    stop.request_drain()
    with pytest.raises(GraphDrained):
        await run
    assert office.did == []
    await office.go(await acarry_on(office.graph, CONFIG))
    assert office.did == ["send 1", "send later"]


async def test_the_last_checkpoint_did_not_arrive():
    """LangGraph then starts a new step for the tool, and doesn't know that it worked before."""
    office = Office(tc("send", n="1"))
    office.saver.loses_replies = True
    await office.crash(hi(), durability="async")
    office.saver.loses_replies = False
    await office.go(await acarry_on(office.graph, CONFIG))
    assert office.did == ["send 1", "send later"]
    assert await office.results() == [UNFINISHED, "did send later"]


async def test_does_not_start_if_that_can_not_be_saved():
    """Else nobody would know after a crash that it had started. The other tools do start."""
    office = Office(tc("send", n="1"), tc("search", n="2"), dies=[])
    office.saver.unreachable = True
    with pytest.raises(ConnectionError):
        await office.go(hi())
    assert "send 1" not in office.did
    office.saver.unreachable = False
    await office.go(await acarry_on(office.graph, CONFIG))
    assert "send 1" not in office.did, "by now, nobody can be sure"
    assert await office.results() == [UNFINISHED, "did search 2", "did send later"]


@pytest.mark.parametrize("listed", ["outside", "inside"])
async def test_a_tool_of_a_subagent(listed):
    saver, sent, crash = Mortal(), [], [1]

    @tool
    async def send(n: str) -> str:
        "s"
        if interrupt("send?") != "yes":
            return "refused"
        sent.append(n)
        if crash:
            crash.pop()
            saver.dead = True
            raise Crash
        return "sent"

    def follow(messages):
        return ai("INNER done") if messages[-1].type == "tool" else ai("INNER", tc("send", n="1"))

    def names(where, name):
        return [name] if listed == where else []

    @tool
    async def helper(n: str) -> str:
        "h"
        inner = StoppableMiddleware(never_rerun=names("inside", "send"))
        agent = create_agent(Scripted(follow=follow), [send], middleware=[inner])
        return (await agent.ainvoke({"messages": [("user", "go")]}))["messages"][-1].text

    ours = StoppableMiddleware(saver, never_rerun=names("outside", "helper"))
    model = Scripted(turns=[ai("look", tc("helper", n="1")), ai("fine")], seen=[])
    graph = create_agent(model, [helper], middleware=[ours], checkpointer=saver)
    await graph.ainvoke(hi(), CONFIG, control=Stop())
    [pending] = await aopen_interrupts(graph, CONFIG)
    with pytest.raises(Crash):
        await graph.ainvoke(await aresume(graph, {pending.id: "yes"}, CONFIG), CONFIG, control=Stop())
    saver.dead = False
    await graph.ainvoke(await acarry_on(graph, CONFIG), CONFIG, control=Stop())
    assert sent == ["1"]
    [result] = [m.text for m in (await graph.aget_state(CONFIG)).values["messages"] if m.type == "tool"]
    assert result == (UNFINISHED if listed == "outside" else "INNER done")


async def test_own_graph():
    """There all calls of a reply share a task, so all of them would run again."""

    def make(model, tools, saver):
        async def llm(state):
            return {"messages": await areply(model.ainvoke, state["messages"], saver=saver)}

        wrap = functools.partial(atool_call, never_rerun=["send"])
        graph = StateGraph(MessagesState)
        graph.add_node("llm", llm)
        graph.add_node("tools", ToolNode(tools, awrap_tool_call=wrap))
        graph.add_edge(START, "llm")
        graph.add_edge("tools", "llm")
        graph.add_conditional_edges("llm", tools_condition, ["tools", END])
        return graph.compile(checkpointer=saver)

    office = Office(tc("send", n="1"), tc("search", n="2"), make=make)
    await office.crash(hi())
    await office.go(await acarry_on(office.graph, CONFIG))
    assert sorted(office.did) == ["search 2", "search 2", "send 1", "send later"]


def test_sync():
    saver, sent = Mortal(), []

    @tool
    def send(n: str) -> str:
        "s"
        sent.append(n)
        if len(sent) == 1:
            saver.dead = True
            raise Crash
        return "sent"

    model = Scripted(turns=[ai("look", tc("send", n="1")), ai("again", tc("send", n="2")), ai("fine")], seen=[])
    ours = StoppableMiddleware(saver, never_rerun={"send"})
    graph = create_agent(model, [send], middleware=[ours], checkpointer=saver)
    with pytest.raises(Crash):
        graph.invoke(hi(), CONFIG, control=Stop())
    saver.dead = False
    graph.invoke(carry_on(graph, CONFIG), CONFIG, control=Stop())
    assert sent == ["1", "2"]


def test_a_name_alone_is_refused():
    """Python would take it for a list of letters, and protect nothing."""
    for make in (StoppableMiddleware, deepagents_middleware):
        with pytest.raises(TypeError, match="list"):
            make(never_rerun="send")

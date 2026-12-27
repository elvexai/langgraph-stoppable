"""What this package needs from LangGraph. If one of these fails after an upgrade, look here before anywhere else."""

import inspect

from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START
from langgraph.graph import MessagesState, StateGraph
from langgraph.pregel import Pregel
from langgraph.runtime import get_runtime
from langgraph.types import Interrupt, interrupt

from helpers import CONFIG
from langgraph_stoppable import Stop, current_stop, stopped


def test_control_is_a_public_argument():
    for method in (Pregel.astream, Pregel.ainvoke, Pregel.astream_events):
        parameters = inspect.signature(method).parameters
        assert "control" in parameters or "kwargs" in parameters, method


async def test_nodes_get_the_same_object():
    seen = []

    @tool
    async def look() -> str:
        "l"
        seen.append(current_stop())
        return ""

    async def node(state):
        seen.append(get_runtime().control)
        await look.ainvoke({})

    inner = StateGraph(MessagesState).add_node("node", node).add_edge(START, "node").compile()

    async def calls_it(state):
        await inner.ainvoke(state)

    graph = StateGraph(MessagesState).add_node("node", node).add_node("inner", inner).add_node("calls", calls_it)
    graph = graph.add_edge(START, "node").add_edge("node", "inner").add_edge("inner", "calls").compile()
    stop = Stop()
    await graph.ainvoke({"messages": []}, control=stop)
    assert len(seen) == 6 and all(s is stop for s in seen)
    seen.clear()
    async for _ in graph.astream_events({"messages": []}, version="v2", control=stop):
        pass
    assert len(seen) == 6 and all(s is stop for s in seen)


async def test_draining_still_works():
    ran = []

    async def one(state):
        ran.append("one")
        get_runtime().control.request_drain()

    async def two(state):
        ran.append("two")

    graph = StateGraph(MessagesState).add_node("one", one).add_node("two", two)
    graph = graph.add_edge(START, "one").add_edge("one", "two").compile(checkpointer=InMemorySaver())
    try:
        await graph.ainvoke({"messages": []}, CONFIG, control=Stop())
    except Exception as e:
        assert "Drain" in type(e).__name__
    assert ran == ["one"]
    await graph.ainvoke(None, CONFIG, control=Stop())
    assert ran == ["one", "two"]


async def test_stopped_is_false_without_a_stop():
    seen = []

    async def node(state):
        seen.append(stopped())

    await StateGraph(MessagesState).add_node("n", node).add_edge(START, "n").compile().ainvoke({"messages": []})
    assert seen == [False]


async def test_ids_of_first_interrupts():
    """`carry_on` works out whether a saved resume value belongs to the first interrupt of a task."""

    async def asks(state):
        interrupt("?")

    inner = StateGraph(MessagesState).add_node("asks", asks).add_edge(START, "asks").compile()
    graph = StateGraph(MessagesState).add_node("asks", asks).add_node("inner", inner)
    graph = graph.add_edge(START, "asks").add_edge(START, "inner").compile(checkpointer=InMemorySaver())
    await graph.ainvoke({"messages": []}, CONFIG)
    state = await graph.aget_state(CONFIG, subgraphs=True)
    found = set()
    for task in state.tasks:
        path = f"{task.name}:{task.id}"
        if task.name == "inner":
            [nested] = task.state.tasks
            path += f"|asks:{nested.id}"
        found.add(Interrupt.from_ns(None, path).id)
    assert found == {i.id for i in state.interrupts}


async def test_writes_of_unknown_tasks_are_ignored():
    """`resume` saves what it was given beside LangGraph's own writes."""

    async def asks(state):
        return {"messages": [("ai", interrupt("?"))]}

    saver = InMemorySaver()
    graph = StateGraph(MessagesState).add_node("asks", asks).add_edge(START, "asks").compile(checkpointer=saver)
    await graph.ainvoke({"messages": []}, CONFIG)
    before = await graph.aget_state(CONFIG)
    await saver.aput_writes(before.config, [("__stoppable_resume__", {"x": "y"})], "nobody")
    after = await graph.aget_state(CONFIG)
    assert after.values == before.values and after.interrupts == before.interrupts and after.next == before.next

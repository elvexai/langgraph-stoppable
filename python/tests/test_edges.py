"""What reviews found: small situations that the other tests didn't have."""

import asyncio
import time
import uuid
from typing import Annotated, Any, TypedDict

import pytest
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import AgentMiddleware, ToolRetryMiddleware, wrap_model_call
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph, add_messages
from langgraph.types import Command, Send, interrupt

from fakes import Scripted, ai, problem, tc
from helpers import SLOW
from langgraph_stoppable import Stop, StopNotices, areply, mark_of, repair, reply
from langgraph_stoppable._calls import _Listener
from langgraph_stoppable.middleware import StoppableMiddleware

CONFIG = {"configurable": {"thread_id": "1"}, "recursion_limit": 20}


def graph_of(**nodes: Any):
    graph = StateGraph(MessagesState)
    names = list(nodes)
    for name, node in nodes.items():
        graph.add_node(name, node)
    for a, b in zip([START, *names], [*names, END], strict=True):
        graph.add_edge(a, b)
    return graph.compile(checkpointer=InMemorySaver())


async def send(graph, text="hi", stop=None):
    await graph.ainvoke({"messages": [HumanMessage(text)]}, CONFIG, control=stop or Stop())
    return (await graph.aget_state(CONFIG)).values["messages"]


@tool
async def ask() -> str:
    "a"
    return interrupt("?")


async def test_a_result_whose_state_was_lost():
    class State(AgentState):
        files: dict

    @tool
    async def write(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        "w"
        message = ToolMessage("Wrote it", tool_call_id=tool_call_id)
        return Command(update={"files": {"/a": "hello"}, "messages": [message]})

    saver = InMemorySaver()
    model = Scripted(turns=[ai("", tc("write"), tc("ask")), ai("ok")], seen=[])
    graph = create_agent(
        model, [write, ask], middleware=[StoppableMiddleware(saver)], checkpointer=saver, state_schema=State
    )
    await send(graph)
    messages = await send(graph, "never mind")
    assert not (await graph.aget_state(CONFIG)).values.get("files"), "LangGraph keeps it now, so we can keep the result"
    assert [m.text for m in messages if m.type == "tool"] == [StopNotices().unfinished] * 2


async def test_other_middleware_always_gets_a_message():
    seen = []

    @wrap_model_call
    async def reads(request, handler):
        response = await handler(request)
        seen.append(response.result[0].text)
        return response

    stop = Stop()
    model = Scripted(turns=[ai(SLOW)], seen=[], delay=0.05, at=(0, stop.stop))
    graph = create_agent(model, [], middleware=[reads, StoppableMiddleware()], checkpointer=InMemorySaver())
    messages = await send(graph, stop=stop)
    assert seen == [""] and [mark_of(m) for m in messages] == [None, "note"]


@pytest.mark.parametrize("sync", [False, True])
async def test_a_model_with_the_config_of_its_node(sync):
    model = Scripted(turns=[ai(SLOW)], seen=[], delay=0.02)

    async def allm(state, config: RunnableConfig):
        return {"messages": await areply(lambda ms: model.ainvoke(ms, config), state["messages"])}

    def llm(state, config: RunnableConfig):
        return {"messages": reply(lambda ms: model.invoke(ms, config), state["messages"])}

    graph, stop, shown = graph_of(llm=llm if sync else allm), Stop(), ""

    def hear(token):
        nonlocal shown
        if token.type == "AIMessageChunk":
            shown += token.text
        if "three" in shown:
            stop.stop()

    def use():
        for token, _ in graph.stream({"messages": [("user", "hi")]}, CONFIG, control=stop, stream_mode="messages"):
            hear(token)

    if sync:
        await asyncio.to_thread(use)
    else:
        async for token, _ in graph.astream(
            {"messages": [("user", "hi")]}, CONFIG, control=stop, stream_mode="messages"
        ):
            hear(token)
    _, said, note = graph.get_state(CONFIG).values["messages"]
    assert said.text == shown and "three" in shown and "eight" not in shown and mark_of(note) == "note"


def test_long_arguments_take_no_time():
    """It was quadratic: 20 times as many pieces took 400 times as long."""

    def took(pieces: int) -> float:
        listener, run_id = _Listener(), uuid.uuid4()
        start = time.process_time()  # so that a busy machine doesn't matter
        for i in range(pieces):
            call = {"name": None if i else "write", "args": "x = 1 and so", "id": None if i else "1", "index": 0}
            message = AIMessageChunk("", tool_call_chunks=[call])
            listener.on_llm_new_token("", chunk=ChatGenerationChunk(message=message), run_id=run_id)
        return time.process_time() - start

    assert took(4000) < 80 * min(took(200) for _ in range(5))


async def test_an_agent_in_a_node_has_a_note_of_its_own():
    stop = Stop()
    model = Scripted(turns=[ai(SLOW)], seen=[], delay=0.02, at=(3, stop.stop))
    inner = create_agent(model, [], middleware=[StoppableMiddleware()])
    insides = []

    async def research(state):
        insides.append((await inner.ainvoke({"messages": [HumanMessage("sub task")]}))["messages"])
        return {}

    async def llm(state):
        return {"messages": await areply(Scripted(turns=[ai("done")], seen=[]).ainvoke, state["messages"])}

    messages = await send(graph_of(research=research, llm=llm), stop=stop)
    assert [mark_of(m) for m in messages] == [None, "note"]
    assert mark_of(insides[0][-1]) == "note"


async def test_a_shared_conversation_has_one_note():
    stop = Stop()
    model = Scripted(turns=[ai(SLOW)], seen=[], delay=0.02, at=(3, stop.stop))
    inner = create_agent(model, [], middleware=[StoppableMiddleware()])

    async def llm(state):
        return {"messages": await areply(model.ainvoke, state["messages"])}

    messages = await send(graph_of(inner=inner, llm=llm), stop=stop)
    assert [mark_of(m) for m in messages] == [None, None, "note"]


async def test_an_agent_that_an_async_tool_runs_in_a_thread():
    did, stop = [], Stop()

    @tool
    def effect() -> str:
        "e"
        did.append("something")
        return "did"

    @tool
    async def sub() -> str:
        "s"
        turns = [ai(SLOW, tc("effect")), ai("fine")]
        agent = create_agent(Scripted(turns=turns, seen=[], delay=0.02, at=(3, stop.stop)), [effect])
        return (await asyncio.to_thread(agent.invoke, {"messages": [("user", "x")]}))["messages"][-1].text

    graph = create_agent(
        Scripted(turns=[ai("", tc("sub")), ai("ok")], seen=[]),
        [sub],
        middleware=[StoppableMiddleware()],
        checkpointer=InMemorySaver(),
    )
    await send(graph, stop=stop)
    await asyncio.sleep(0.4)
    assert not did


@pytest.mark.parametrize("text", ["", "I will pay"])
async def test_reply_has_no_calls_after_a_stop(text):
    stop, asked = Stop(), []

    async def call(messages):
        stop.stop()  # just as the reply is complete
        return ai(text, tc("pay"))

    async def llm(state):
        return {"messages": await areply(call, state["messages"])}

    async def approve(state):
        asked.extend(c for m in state["messages"] for c in getattr(m, "tool_calls", []))
        return {}

    messages = await send(graph_of(llm=llm, approve=approve), stop=stop)
    assert not asked and [m.text for m in messages] == ["hi", *([text] if text else []), StopNotices().note]


async def test_words_of_a_hidden_model():
    stop = Stop()
    hidden = Scripted(turns=[ai("SECRET")], seen=[]).with_config(tags=["nostream"])
    model = Scripted(turns=[ai("the answer")], seen=[], delay=0.05, at=(0, stop.stop))

    async def both(messages):
        return await model.ainvoke([await hidden.ainvoke(messages)])

    async def llm(state):
        return {"messages": await areply(both, state["messages"])}

    messages = await send(graph_of(llm=llm), stop=stop)
    assert [m.text for m in messages] == ["hi", StopNotices().note]


async def test_real_results_in_a_graph_with_its_own_memory():
    @tool
    async def fast() -> str:
        "f"
        return "the real result"

    saver, insides = InMemorySaver(), []
    model = Scripted(turns=[ai("", tc("fast"), tc("ask")), ai("ok")], seen=[])
    inner = create_agent(model, [fast, ask], middleware=[StoppableMiddleware(saver)], checkpointer=True)

    class State(TypedDict):
        q: str

    async def sub(state):
        insides.append((await inner.ainvoke({"messages": [HumanMessage(state["q"])]}))["messages"])
        return {}

    graph = StateGraph(State)
    graph.add_node("sub", sub)
    graph.add_edge(START, "sub")
    graph = graph.compile(checkpointer=saver)
    for q in ("go", "never mind"):
        await graph.ainvoke({"q": q}, CONFIG, control=Stop())
    assert [m.text for m in insides[-1] if m.type == "tool"] == ["the real result", StopNotices().unfinished]


async def test_real_results_under_another_key():
    """Each call in a task of its own, in a state that calls its messages something else."""

    class State(TypedDict):
        chat: Annotated[list, add_messages]

    saver = InMemorySaver()
    model = Scripted(turns=[ai("", tc("fast"), tc("ask")), ai("ok")], seen=[])

    async def llm(state):
        return {"chat": await areply(model.ainvoke, state["chat"], saver=saver, messages_key="chat")}

    async def work(call):
        text = "the real result" if call["name"] == "fast" else interrupt("?")
        return {"chat": [ToolMessage(text, tool_call_id=call["id"])]}

    graph = StateGraph(State)
    graph.add_node("llm", llm)
    graph.add_node("work", work)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", lambda s: [Send("work", c) for c in s["chat"][-1].tool_calls] or END)
    graph.add_edge("work", "llm")
    graph = graph.compile(checkpointer=saver)
    for text in ("go", "never mind"):
        state = await graph.ainvoke({"chat": [HumanMessage(text)]}, CONFIG, control=Stop())
    assert [m.text for m in state["chat"] if m.type == "tool"] == ["the real result", StopNotices().unfinished]


def test_repair_outside_a_graph():
    messages = [HumanMessage("hi", id="1"), ai("", tc("x"))]
    assert [m.type for m in repair(messages, saver=InMemorySaver()) or []] == ["human", "ai", "tool"]


def test_ids_that_every_turn_uses_again():
    def asks():
        return AIMessage("", tool_calls=[{"name": "x", "args": {}, "id": "call_0"}])

    def result(text):
        return ToolMessage(text, tool_call_id="call_0")

    fine = [HumanMessage("1"), asks(), result("a"), HumanMessage("2"), asks(), result("b")]
    assert repair(fine) is None
    first = repair([HumanMessage("1"), asks(), HumanMessage("2"), asks(), HumanMessage("3")])
    assert first and [m.type for m in first] == ["human", "ai", "tool", "human", "ai", "tool", "human"]
    assert len({m.id for m in first if m.type == "tool"}) == 2 and repair(first) is None
    one = repair([*fine[:5], HumanMessage("3")])
    assert one and [m.text for m in one if m.type == "tool"] == ["a", StopNotices().unfinished]


def test_a_result_that_is_not_beside_its_call():
    call = ai("", tc("x"))
    result = ToolMessage("late", tool_call_id=call.tool_calls[0]["id"])
    repaired = repair([call, HumanMessage("1"), result])
    assert repaired and [m.type for m in repaired] == ["ai", "tool", "human"] and not problem(repaired)


async def test_a_stop_while_a_retry_waits():
    stop, paid = Stop(), []

    @tool
    async def pay() -> str:
        "p"
        paid.append(1)
        asyncio.get_running_loop().call_later(0.03, stop.stop)
        raise TimeoutError

    middleware: list[AgentMiddleware] = [ToolRetryMiddleware(max_retries=2, initial_delay=0.5), StoppableMiddleware()]
    model = Scripted(turns=[ai("", tc("pay")), ai("fine")], seen=[])
    messages = await send(create_agent(model, [pay], middleware=middleware, checkpointer=InMemorySaver()), stop=stop)
    assert paid == [1] and messages[2].text == StopNotices().unfinished


async def test_arguments_that_nobody_cleaned():
    """The stop skips the middleware that cleans them."""
    stop, saver = Stop(), InMemorySaver()

    class StopsAfterTheModel(AgentMiddleware):
        async def awrap_model_call(self, request, handler):
            response = await handler(request)
            stop.stop()
            return response

    model = Scripted(turns=[ai("", tc("mail", ssn="078-05-1120"))], seen=[])
    graph = create_agent(
        model, [ask], middleware=[StopsAfterTheModel(), StoppableMiddleware(saver)], checkpointer=saver
    )
    messages = await send(graph, stop=stop)
    assert [mark_of(m) for m in messages] == [None, "note"]

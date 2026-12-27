"""Stopping, one situation at a time. `test_random.py` mixes them."""

import asyncio
import threading

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START
from langgraph.errors import ParentCommand
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, interrupt

from fakes import Scripted, ai, problem, tc
from helpers import CONFIG, SLOW, messages_of, results, say, until
from langgraph_stoppable import Stop, StopNotices, arepair, areply, atool_call, mark_of, stopped
from langgraph_stoppable.middleware import StoppableMiddleware, deepagents_middleware


async def stop_when(graph, seen, input=None, stop=None, how=None):
    """Runs the graph, and stops it once `seen(stream part)` is true."""
    stop = stop or Stop()
    async for part in graph.astream(input or say(), CONFIG, control=stop, stream_mode="messages"):
        if not stop.stopped and seen(part[0]):
            (how or stop.stop)()
    return stop


def agent(turns, tools=(), before=(), saver=None, **options):
    saver = saver or InMemorySaver()
    model = Scripted(turns=turns, seen=[], delay=0.002)
    middleware = [*before, StoppableMiddleware(saver, **options)]
    return model, create_agent(model, list(tools), middleware=middleware, checkpointer=saver)


async def test_keeps_the_text_and_goes_on():
    model, graph = agent([ai(SLOW), ai("fine")])
    await stop_when(graph, lambda m: "three" in m.text)
    human, cut, note = await messages_of(graph)
    assert SLOW.startswith(cut.text.strip()) and "three" in cut.text and "eight" not in cut.text
    assert mark_of(note) == "note" and mark_of(human) is None
    assert not (await graph.aget_state(CONFIG)).tasks
    await graph.ainvoke(say("and now?"), CONFIG)
    assert [m.text for m in model.seen[1]] == ["hi", cut.text, "[The user stopped you here.]", "and now?"]


async def test_drops_an_unfinished_thought():
    thinking = {"type": "thinking", "thinking": "hmm let me see", "signature": "S"}
    _, graph = agent([AIMessage([thinking, {"type": "text", "text": SLOW}])])
    await stop_when(graph, lambda m: "two" in m.text)
    cut = (await messages_of(graph))[1]
    assert isinstance(cut.content, str) and cut.text.startswith("one two")


async def test_before_any_text():
    _, graph = agent([AIMessage([{"type": "thinking", "thinking": SLOW, "signature": "S"}])])
    await stop_when(graph, lambda m: True)
    assert [m.type for m in await messages_of(graph)] == ["human", "human"]


async def test_stopped_before_the_run_starts():
    model, graph = agent([ai("never")])
    stop = Stop()
    stop.stop()
    stop.stop()
    await graph.ainvoke(say(), CONFIG, control=stop)
    assert not model.seen and len(await messages_of(graph)) == 2


async def test_from_another_thread():
    _, graph = agent([ai(SLOW)])
    stop = Stop()

    def how():
        threading.Thread(target=stop.stop).start()

    async with asyncio.timeout(5):
        async for part in graph.astream(say(), CONFIG, control=stop, stream_mode="messages"):
            if "two" in part[0].text:
                how()
                await asyncio.sleep(0.01)
    assert "eight" not in (await messages_of(graph))[1].text


async def test_after_the_run():
    _, graph = agent([ai("done")])
    stop = Stop()
    await graph.ainvoke(say(), CONFIG, control=stop)
    stop.stop()
    assert [m.text for m in await messages_of(graph)] == ["hi", "done"]


async def test_only_the_last_attempt_counts():
    class Retry(AgentMiddleware):
        async def awrap_model_call(self, request, handler):
            try:
                return await handler(request)
            except ConnectionError:
                return await handler(request)

    model = Scripted(turns=[ai("wrong wrong wrong wrong"), ai(SLOW)], seen=[], delay=0.002, fail_after=2)
    # last in the list would give every attempt a listener of its own
    graph = create_agent(model, [], middleware=[StoppableMiddleware(), Retry()], checkpointer=InMemorySaver())
    await stop_when(graph, lambda m: "three" in m.text)
    assert "wrong" not in (await messages_of(graph))[1].text


async def test_changes_nothing_without_a_stop():
    turns = [ai("look", tc("quick", n="1")), ai("done")]
    results = []

    @tool
    async def quick(n: str) -> str:
        "q"
        return n

    for control in ({}, {"control": Stop()}):
        _, graph = agent(turns, [quick])
        results.append([(m.type, m.text) for m in (await graph.ainvoke(say(), CONFIG, **control))["messages"]])
    plain = create_agent(Scripted(turns=turns, seen=[]), [quick])
    results.append([(m.type, m.text) for m in (await plain.ainvoke(say()))["messages"]])
    assert results[0] == results[1] == results[2]


@pytest.fixture
def log():
    return []


@pytest.fixture
def tools(log):
    @tool
    async def fast(n: str) -> str:
        "f"
        log.append("fast")
        return "fast is done"

    @tool
    async def slow(n: str) -> str:
        "s"
        log.append("slow starts")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            log.append("slow cleans up")
            raise
        return "never"

    @tool
    async def deaf(n: str) -> str:
        "d"
        log.append("deaf starts")
        end = asyncio.get_running_loop().time() + 0.2
        while (left := end - asyncio.get_running_loop().time()) > 0:
            try:
                await asyncio.sleep(left)
            except asyncio.CancelledError:
                log.append("deaf ignores it")
        return "deaf is done"

    return [fast, slow, deaf]


async def stop_in_tools(graph, log, event):
    stop = Stop()
    run = asyncio.create_task(graph.ainvoke(say(), CONFIG, control=stop))
    await until(lambda: event in log)
    await asyncio.sleep(0.01)
    stop.stop()
    await asyncio.wait_for(run, 5)


async def test_parallel_tools(tools, log):
    _, graph = agent([ai("look", tc("slow", n="1"), tc("fast", n="2"))], tools)
    await stop_in_tools(graph, log, "slow starts")
    messages = await messages_of(graph)
    assert results(messages) == {"slow": StopNotices().unfinished, "fast": "fast is done"}
    assert "slow cleans up" in log and not problem(messages) and mark_of(messages[2]) == "unfinished"


@pytest.mark.parametrize(("timeout", "expected"), [(5, "deaf is done"), (0.01, StopNotices().unfinished)])
async def test_a_tool_that_ignores_it(tools, log, timeout, expected):
    _, graph = agent([ai("look", tc("deaf", n="1"))], tools, stop_timeout=timeout)
    await stop_in_tools(graph, log, "deaf starts")
    assert results(await messages_of(graph)) == {"deaf": expected}


async def test_cancelled_from_outside(tools, log):
    _, graph = agent([ai("look", tc("slow", n="1"))], tools)
    run = asyncio.create_task(graph.ainvoke(say(), CONFIG, control=Stop()))
    await until(lambda: log)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert log == ["slow starts", "slow cleans up"]


async def test_own_texts():
    notices = StopNotices(note=None)
    _, graph = agent([ai(SLOW)], notices=notices)
    await stop_when(graph, lambda m: "two" in m.text)
    assert [m.type for m in await messages_of(graph)] == ["human", "ai"]


async def test_last_in_the_list_lets_others_clean_the_text():
    class Clean(AgentMiddleware):
        async def awrap_model_call(self, request, handler):
            response = await handler(request)
            for m in response.result:
                m.content = m.text.replace("one", "***")
            return response

    _, graph = agent([ai(SLOW)], before=[Clean()])
    await stop_when(graph, lambda m: "three" in m.text)
    assert (await messages_of(graph))[1].text.startswith("*** two")


async def test_other_middleware_still_sees_the_text():
    seen = []

    class Look(AgentMiddleware):
        async def aafter_model(self, state, runtime):
            seen.append(state["messages"][-1].text)

    _, graph = agent([ai(SLOW)], before=[Look()])
    await stop_when(graph, lambda m: "three" in m.text)
    assert len(seen) == 1 and "three" in seen[0]


async def test_an_interrupt_waits_for_the_tools_beside_it(tools, log):
    """LangGraph shows an interrupt once the other tools are done. A stop until then takes it back."""

    @tool
    async def asks(n: str) -> str:
        "a"
        return interrupt("?")

    _, graph = agent([ai("look", tc("asks", n="1"), tc("slow", n="2"))], [*tools, asks])
    await stop_in_tools(graph, log, "slow starts")
    assert not (await graph.aget_state(CONFIG)).tasks
    assert results(await messages_of(graph)) == {"asks": StopNotices().waiting, "slow": StopNotices().unfinished}


async def test_an_interrupt_waits_for_a_tool_that_starts_a_bit_later(tools, log):
    class Late(AgentMiddleware):
        async def awrap_tool_call(self, request, handler):
            if request.tool_call["name"] == "slow":
                for _ in range(50):
                    await asyncio.sleep(0)
            return await handler(request)

    @tool
    async def asks(n: str) -> str:
        "a"
        return interrupt("?")

    _, graph = agent([ai("look", tc("asks", n="1"), tc("slow", n="2"))], [*tools, asks], [Late()])
    await stop_in_tools(graph, log, "slow starts")
    assert not (await graph.aget_state(CONFIG)).tasks
    assert results(await messages_of(graph)) == {"asks": StopNotices().waiting, "slow": StopNotices().unfinished}


async def test_an_interrupt_does_not_wait_for_a_tool_that_never_starts(tools, log):
    class Answers(AgentMiddleware):
        async def awrap_tool_call(self, request, handler):
            if request.tool_call["name"] == "slow":
                return ToolMessage("not today", tool_call_id=request.tool_call["id"])
            return await handler(request)

    @tool
    async def asks(n: str) -> str:
        "a"
        return interrupt("?")

    _, graph = agent([ai("look", tc("asks", n="1"), tc("slow", n="2"))], [*tools, asks], [Answers()])
    await asyncio.wait_for(graph.ainvoke(say(), CONFIG, control=Stop()), 5)
    assert [i.value for i in (await graph.aget_state(CONFIG)).interrupts] == ["?"] and not log


async def test_real_results_survive_several_crashes(tools):
    """Every new message that breaks off puts more checkpoints on top of the one with the results."""
    repaired = []

    class BreaksOff(StoppableMiddleware):
        async def abefore_agent(self, state, runtime):
            fixed = await super().abefore_agent(state, runtime)
            if fixed:
                repaired.append(results(fixed["messages"][1:]))
                raise ConnectionError  # before the repair is saved
            return fixed

    @tool
    async def asks(n: str) -> str:
        "a"
        return interrupt("?")

    saver = InMemorySaver()
    model = Scripted(turns=[ai("look", tc("asks", n="1"), tc("fast", n="2"))], seen=[])
    graph = create_agent(model, [*tools, asks], middleware=[BreaksOff(saver)], checkpointer=saver)
    await graph.ainvoke(say(), CONFIG)
    for _ in range(5):
        with pytest.raises(ConnectionError):
            await graph.ainvoke(say("again"), CONFIG)
    assert repaired == [{"asks": StopNotices().unfinished, "fast": "fast is done"}] * 5


async def test_nobody_asks_for_approval_after_a_stop(tools, log):
    class SlowNode(AgentMiddleware):
        async def aafter_model(self, state, runtime):
            log.append("node")
            await asyncio.sleep(0.05)

    approval = HumanInTheLoopMiddleware(interrupt_on={"fast": True})
    for text in ("", "look"):
        log.clear()
        saver = InMemorySaver()
        model = Scripted(turns=[ai(text, tc("fast", n="1"))], seen=[])
        # after_model runs from the last to the first
        middleware = [approval, StoppableMiddleware(saver), SlowNode()]
        graph = create_agent(model, tools, middleware=middleware, checkpointer=saver)
        await stop_in_tools(graph, log, "node")
        assert not (await graph.aget_state(CONFIG)).interrupts
        assert "fast" not in log and not problem(await messages_of(graph))


async def test_own_graph(tools, log):
    saver = InMemorySaver()
    model = Scripted(turns=[ai("look", tc("slow", n="1"), tc("fast", n="2")), ai("fine")], seen=[])

    async def llm(state):
        return {"messages": await areply(model.ainvoke, state["messages"], saver=saver)}

    async def own(state):
        log.append(f"own node, stopped: {stopped()}")

    graph = StateGraph(MessagesState)
    graph.add_node("llm", llm)
    graph.add_node("tools", ToolNode(tools, awrap_tool_call=atool_call))
    graph.add_node("own", own)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", tools_condition, {"tools": "tools", END: "own"})
    graph.add_edge("tools", "llm")
    graph = graph.compile(checkpointer=saver)
    await stop_in_tools(graph, log, "slow starts")
    assert log[-1] == "own node, stopped: True"
    messages = await messages_of(graph)
    assert results(messages) == {"slow": StopNotices().unfinished, "fast": "fast is done"}
    assert mark_of(messages[-1]) == "note" and len(model.seen) == 1
    result = await graph.ainvoke(say("go on"), CONFIG, control=Stop())
    assert result["messages"][-1].text == "fine" and log[-1] == "own node, stopped: False"


async def test_one_note_per_run():
    model = Scripted(turns=[ai(SLOW)], seen=[], delay=0.002)

    async def llm(state):
        return {"messages": await areply(model.ainvoke, state["messages"])}

    graph = StateGraph(MessagesState).add_node("a", llm).add_node("b", llm).add_edge(START, "a").add_edge("a", "b")
    graph = graph.compile(checkpointer=InMemorySaver())
    await stop_when(graph, lambda m: "two" in m.text)
    assert [mark_of(m) for m in await messages_of(graph)] == [None, None, "note"]


async def test_a_handoff_that_ends_after_the_stop():
    """LangGraph's own signals look like errors, but a tool that hands over to another agent did finish."""
    started, went = [], []

    async def handoff(request):
        started.append(1)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            raise ParentCommand(Command(graph="", goto="other")) from None

    async def node(state):
        try:
            await atool_call(ToolCallRequest(tc("handoff"), None, state, None), handoff)
        except ParentCommand:
            went.append("other")

    graph = StateGraph(MessagesState).add_node("n", node).add_edge(START, "n").compile(checkpointer=InMemorySaver())
    await stop_in_tools(graph, started, 1)
    assert went == ["other"]


async def test_repair_needs_no_graph():
    broken = {"name": "b", "args": '{"x', "id": "2", "error": None, "type": "invalid_tool_call"}
    call = {"name": "a", "args": {}, "id": "1"}
    asks = AIMessage("", tool_calls=[call], invalid_tool_calls=[broken])
    fixed = await arepair([HumanMessage("x"), asks, HumanMessage("y")])
    assert [mark_of(m) for m in fixed] == [None, None, "unfinished", "cut_off", None]
    assert await arepair(fixed) is None
    late = [asks, ToolMessage("two", tool_call_id="2")]
    assert [m.tool_call_id for m in (await arepair(late))[1:]] == ["1", "2"]


async def test_deepagents_has_one_repair():
    from deepagents import create_deep_agent

    model = Scripted(turns=[ai("fine")], seen=[])
    graph = create_deep_agent(model, middleware=deepagents_middleware(), checkpointer=InMemorySaver())
    repairs = [name for name in graph.nodes if "PatchToolCalls" in name]
    assert repairs == ["PatchToolCallsMiddleware.before_agent"]
    call = AIMessage("", tool_calls=[{"name": "a", "args": {}, "id": "1"}])
    out = await graph.ainvoke({"messages": [HumanMessage("x"), call, HumanMessage("y")]}, CONFIG)
    assert out["messages"][2].text == StopNotices().unfinished


async def test_a_subagent_of_deepagents_stops_with_its_run():
    from deepagents import create_deep_agent

    writer = Scripted(turns=[ai(f"{SLOW} " * 200)], seen=[], delay=0.005)  # 8 seconds
    call = tc("task", description="write", subagent_type="writer")
    model = Scripted(turns=[ai("look", call), ai("fine")], seen=[])
    subagent = {"name": "writer", "description": "Writes", "system_prompt": "Write.", "model": writer}
    saver = InMemorySaver()
    middleware = deepagents_middleware(saver)
    graph = create_deep_agent(model, middleware=middleware, subagents=[subagent], checkpointer=saver)
    stop = Stop()
    run = asyncio.create_task(graph.ainvoke(say(), CONFIG, control=stop))
    await until(lambda: writer.seen)
    await asyncio.sleep(0.05)
    stop.stop()
    await asyncio.wait_for(run, 2)
    messages = await messages_of(graph)
    assert results(messages) == {"task": StopNotices().unfinished} and mark_of(messages[-1]) == "note"
    assert len(asyncio.all_tasks()) == 1  # nobody writes on
    await graph.ainvoke(say("go on"), CONFIG, control=Stop())
    assert (await messages_of(graph))[-1].text == "fine"

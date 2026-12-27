"""Every line that we log, with its level and fields. `extra` is what structured loggers read."""

import asyncio
import logging
import time

import pytest
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from fakes import Scripted, ai, tc
from helpers import CONFIG, SLOW, say, until
from langgraph_stoppable import NotWaiting, Stop, ThreadBusy, acarry_on, aopen_interrupts, aresume, astop
from langgraph_stoppable import _resume as resume_module
from langgraph_stoppable import _shared as shared
from langgraph_stoppable.middleware import StoppableMiddleware

SECRET = "4111-1111"
STANDARD = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


@pytest.fixture
def lines(caplog):
    """The lines so far: level, message and fields. Fails if one has something that people wrote."""
    caplog.set_level(logging.DEBUG, logger="langgraph_stoppable")

    def read(*levels):
        found = []
        for r in caplog.records:
            if r.name != "langgraph_stoppable":
                continue
            its = {k: v for k, v in r.__dict__.items() if k not in STANDARD}
            assert SECRET not in f"{r.getMessage()} {its}" and its["thread_id"] == "1"
            del its["thread_id"]
            if not levels or r.levelname in levels:
                found.append((r.levelname, r.getMessage(), its))
        return found

    return read


def agent(turns, tools=(), **options):
    saver = InMemorySaver()
    small = Scripted(turns=turns, seen=[], delay=0.002)
    return create_agent(small, tools, middleware=[StoppableMiddleware(saver, **options)], checkpointer=saver)


async def stop_in(graph, started, stop):
    run = asyncio.create_task(graph.ainvoke(say(SECRET), CONFIG, control=stop))
    await until(started)
    stop.stop()
    await run


async def test_a_run_step_by_step(lines):
    @tool
    async def fast(n: str) -> str:
        "f"
        return SECRET

    graph = agent([ai("", tc("fast", n=SECRET)), ai("done")], [fast])
    await graph.ainvoke(say(SECRET), CONFIG, control=Stop(run_id="r"))
    got = lines()
    assert {level for level, _, _ in got} == {"DEBUG"} and all(its["run_id"] == "r" for _, _, its in got)
    steps = [(text, its.get("outcome")) for _, text, its in got if "Listener" not in text]
    assert steps == [
        ("Model call started", None),
        ("Model call ended", "done"),
        ("Tool fast started", None),
        ("Tool fast ended", "done"),
        ("Model call started", None),
        ("Model call ended", "done"),
    ]
    assert sum(t == "Listener started" for _, t, _ in got) == sum(t == "Listener ended" for _, t, _ in got) > 0


@pytest.mark.parametrize("source", ["stop_object", "same_process", "checkpointer"])
async def test_a_stop_says_how_it_arrived(source, lines, monkeypatch):
    if source == "checkpointer":  # as on another server
        monkeypatch.setattr(resume_module, "stop_here", lambda id: None)
    graph, stop = agent([ai(SLOW * 100)]), Stop(run_id="r", check_every=0.02)
    async for part in graph.astream(say(), CONFIG, control=stop, stream_mode="messages"):
        if "two" in part[0].text and not stop.stopped:
            await (asyncio.sleep(0, stop.stop()) if source == "stop_object" else astop(graph, CONFIG, run_id="r"))
            await until(lambda: stop.stopped)
    got = lines("INFO", "WARNING")
    requested = [("INFO", "Stop requested, run state: working", {"run_id": "r", "run_state": "working"})]
    assert got == [
        *(requested if source != "stop_object" else []),
        ("INFO", f"Stop received, source: {source}", {"run_id": "r", "source": source}),
        ("INFO", "Model call cut off by a stop", {"run_id": "r", "kept_text": True}),
    ]


async def test_a_stop_before_the_run_and_after_it(lines):
    graph = agent([ai("fine")])
    await astop(graph, CONFIG)
    await astop(graph, CONFIG, run_id="r")
    await graph.ainvoke(say(), CONFIG, control=Stop(run_id="r"))
    await astop(graph, CONFIG, run_id="r")
    assert lines("INFO", "WARNING") == [
        ("INFO", "Stop requested, run state: not_found", {"run_state": "not_found"}),
        ("INFO", "Stop requested, run state: not_found", {"run_id": "r", "run_state": "not_found"}),
        ("INFO", "Stop received, source: before_start", {"run_id": "r", "source": "before_start"}),
        ("INFO", "Stop requested, run state: not_working", {"run_id": "r", "run_state": "not_working"}),
    ]


@pytest.mark.parametrize("name", ["left", "fails", "waits"])
async def test_a_stopped_tool(name, lines):
    began = []

    @tool
    def left() -> str:
        "l"
        began.append(1)
        time.sleep(0.3)
        return "late"

    @tool
    async def fails() -> str:
        "f"
        began.append(1)
        try:
            await asyncio.sleep(9)
        except asyncio.CancelledError:
            raise ValueError(SECRET) from None
        return ""

    @tool
    async def waits() -> str:
        "w"
        began.append(1)
        await asyncio.sleep(9)
        return ""

    graph = agent([ai("", tc(name))], [left, fails, waits], stop_timeout=0.05)
    await stop_in(graph, lambda: began, Stop())
    [_, (level, text, its)] = lines("INFO", "WARNING")
    assert its.pop("tool") == name and its.pop("tool_call_id")
    late = f"Tool {name} didn't end in time after a stop, and was left behind. It may still be working"
    assert (level, text, its) == {
        "left": ("WARNING", late, {"stop_timeout": 0.05}),
        "fails": ("WARNING", "Tool fails failed while it was being stopped", {"error_type": "ValueError"}),
        "waits": ("INFO", "Tool waits cut off by a stop", {}),
    }[name]


def test_a_sync_graph(lines):
    @tool
    def left() -> str:
        "l"
        stop.stop()
        time.sleep(0.3)
        return "late"

    stop = Stop(run_id="r")
    graph = agent([ai("", tc("left"))], [left], stop_timeout=0.05)
    graph.invoke(say(), CONFIG, control=stop)
    assert [(level, text) for level, text, _ in lines("INFO", "WARNING")] == [
        ("INFO", "Stop received, source: stop_object"),
        ("WARNING", "Tool left didn't end in time after a stop, and was left behind. It may still be working"),
    ]


async def test_the_text_of_a_tools_error_is_only_in_debug(caplog):
    @tool
    async def fails() -> str:
        "f"
        try:
            await asyncio.sleep(9)
        except asyncio.CancelledError:
            raise ValueError(SECRET) from None
        return ""

    for level, there in ((logging.INFO, False), (logging.DEBUG, True)):
        caplog.clear()
        caplog.set_level(level, logger="langgraph_stoppable")
        stop = Stop()
        run = asyncio.create_task(agent([ai("", tc("fails"))], [fails]).ainvoke(say(), CONFIG, control=stop))
        await asyncio.sleep(0.1)
        stop.stop()
        await run
        assert "failed while it was being stopped" in caplog.text and (SECRET in caplog.text) is there


async def test_a_tool_that_fails_by_itself(lines):
    @tool
    async def fails() -> str:
        "f"
        raise ValueError(SECRET)

    with pytest.raises(ValueError, match=SECRET):
        await agent([ai("", tc("fails"))], [fails]).ainvoke(say(), CONFIG, control=Stop())
    assert [its["outcome"] for _, text, its in lines() if text == "Tool fails ended"] == ["failed"]
    assert not lines("INFO", "WARNING")


async def test_a_repair(lines):
    @tool
    async def asks() -> str:
        "a"
        return interrupt(SECRET)

    graph = agent([ai("", tc("asks"), tc("asks")), ai("fine")], [asks])
    await graph.ainvoke(say(), CONFIG, control=Stop())
    assert [its["outcome"] for _, text, its in lines() if text == "Tool asks ended"] == ["interrupted"] * 2
    await graph.ainvoke(say(), CONFIG, control=Stop())
    assert lines("INFO", "WARNING") == [("INFO", "Conversation repaired", {"kept_results": 0, "stand_ins": 2})]


async def test_decisions(lines):
    @tool
    async def asks() -> str:
        "a"
        return interrupt("?")

    graph = agent([ai("", tc("asks")), ai("fine")], [asks])
    await graph.ainvoke(say(), CONFIG, control=Stop())
    with pytest.raises(NotWaiting):
        await aresume(graph, {"old": SECRET}, CONFIG)
    refused = "Decision refused, because the interrupt isn't open"
    assert lines()[-1] == ("DEBUG", refused, {"interrupt_ids": ["old"]})
    [pending] = await aopen_interrupts(graph, CONFIG)
    await aresume(graph, {pending.id: SECRET}, CONFIG)  # and then the server dies
    await acarry_on(graph, CONFIG)
    assert lines()[-1] == ("INFO", "Continuing after a crash", {"lost_decisions": 1, "was_stopped": False})


async def test_other_runs_of_the_thread(lines, monkeypatch):
    graph = agent([ai(SLOW * 100), ai("fine")])
    stop = Stop(run_id="first")
    first = asyncio.create_task(graph.ainvoke(say(), CONFIG, control=stop))
    monkeypatch.setattr(shared, "BEAT", 0.05)
    await until(lambda: any(t == "Listener started" for _, t, _ in lines()))
    with pytest.raises(ThreadBusy):
        await graph.ainvoke(say(), CONFIG, control=Stop(run_id="second"))
    refused = "Run refused, because another one works in this thread"
    assert ("DEBUG", refused, {"run_id": "second"}) in lines()
    stop.stop()
    await first


async def test_a_run_whose_server_died(lines, monkeypatch):
    monkeypatch.setattr(shared, "DEAD", 0.1)
    monkeypatch.setattr(shared, "BEAT", 0.1)
    graph = agent([ai("fine")])
    await shared.Runs(graph.checkpointer, "1").write(shared._id_after(None), 1, working=True, run_id="dead")
    await graph.ainvoke(say(), CONFIG, control=Stop(run_id="next"))
    text = "The last run of this thread seems to have died. Starting without it"
    assert lines("INFO", "WARNING") == [("INFO", text, {"run_id": "next", "last_run_id": "dead"})]


async def test_warnings_about_the_checkpointer_say_which_run(lines):
    class Broken(InMemorySaver):
        async def aput(self, config, *a):
            if config["configurable"].get("checkpoint_ns") == shared.NAMESPACE:
                raise ConnectionError("gone")
            return await super().aput(config, *a)

    saver = Broken()
    graph = create_agent(
        Scripted(turns=[ai("fine")], seen=[]), [], middleware=[StoppableMiddleware(saver)], checkpointer=saver
    )
    await graph.ainvoke(say(), CONFIG, control=Stop(run_id="r"))
    got = lines("WARNING")
    assert got and all(text.startswith("Couldn't save") and its == {"run_id": "r"} for _, text, its in got)

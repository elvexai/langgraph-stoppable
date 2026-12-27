"""Resumes a graph that waits at an `interrupt()`.

LangGraph's `Command(resume=...)` takes values that it shouldn't: a plain "yes" from an old card approves whatever
is asked now, and in a task with several tools the value can go to another tool. It also saves the value while the
tool is already working, so a crash there can lose it.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NewType, TypeAlias, TypedDict

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, PendingWrite
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.pregel import Pregel
from langgraph.types import Command, Interrupt, PregelTask, StateSnapshot

from . import _shared
from ._calls import Resume
from ._log import fields, log
from ._messages import calls_of
from ._shared import ANY_CALL, UNSURE, WAS_STOPPED, BlockingRuns, Run, Runs, now, stop_here

JsonValue: TypeAlias = "str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None"
Graph: TypeAlias = CompiledStateGraph[Any, Any, Any, Any]
InterruptId = NewType("InterruptId", str)
ResumeValues: TypeAlias = "Mapping[InterruptId, JsonValue] | Mapping[str, JsonValue]"

_GIVEN = "__stoppable_resume__"  # LangGraph ignores saved writes of tasks that it doesn't know
_RESUME = "__resume__"
_PUSH = "__pregel_push"  # the start of the path of a task that somebody started with `Send`
_SENDS = "__pregel_tasks"  # where the checkpoint has what was sent
_POLL = 0.1  # how often `astop(wait=...)` looks whether the run has ended


class _Given(TypedDict):
    """One saved resume value. `by` says which call of `resume` saved it."""

    id: str
    value: JsonValue
    by: str


@dataclass(frozen=True, slots=True)
class OpenInterrupt:
    """An interrupt that nobody has resumed yet."""

    id: InterruptId
    """What `resume` needs to know which one you mean."""
    value: Any
    """What the tool or node passed to `interrupt()`."""


class NotWaiting(Exception):
    """This interrupt isn't open any more: it was resumed already, or the conversation went on."""

    def __init__(self, ids: set[str]) -> None:
        super().__init__(f"No open interrupt with id {', '.join(sorted(ids))}" if ids else "Nothing to resume with")
        self.ids = frozenset(ids)


class SharedTask(Exception):
    """Several unfinished tools share the interrupted task, so LangGraph may give the resume value to the wrong one.

    Give each call a task of its own: `Send("tools", [call])` for each call, or `create_agent`.
    """


def open_interrupts(graph: Graph, config: RunnableConfig) -> list[OpenInterrupt]:
    """The interrupts that nobody has resumed yet. After a crash, LangGraph itself also lists some that somebody has.

    Args:
        graph: The compiled graph or agent that you run, or one that was built the same way. It needs a
            checkpointer.
        config: The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`.
    """
    return now(_open_interrupts(_Blocking(graph), config))


async def aopen_interrupts(graph: Graph, config: RunnableConfig) -> list[OpenInterrupt]:
    """`open_interrupts` for async graphs.

    Args:
        graph: The compiled graph or agent that you run, or one that was built the same way. It needs a
            checkpointer.
        config: The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`.
    """
    return await _open_interrupts(_Awaiting(graph), config)


def resume(
    graph: Graph,
    values: ResumeValues,
    config: RunnableConfig,
    *,
    allow_shared_task: bool = False,
) -> Command[Any]:
    """Check and save resume values, and get the input that resumes the graph.

    **Use one lock for the thread around this and the run.** A second `resume` has to wait until that run ends.

        command = resume(graph, {pending.id: "yes"}, config)
        for part in graph.stream(command, config, control=Stop()): ...

    You can resume some of the interrupts. The others are open again when that run ends.

    Raises `NotWaiting` if an interrupt isn't open any more, and `SharedTask` if the value could go to the wrong tool.

    Args:
        graph: The compiled graph or agent that you run, or one that was built the same way. It needs a
            checkpointer.
        values: One resume value for each interrupt that you want to resume, by its id. The tool gets it as the
            result of `interrupt()`.
        config: The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`.
        allow_shared_task: Set this for tools that share a task and always interrupt in the same order. Turns off
            `SharedTask`.
    """
    return now(_resume(_Blocking(graph), values, config, allow_shared_task))


async def aresume(
    graph: Graph,
    values: ResumeValues,
    config: RunnableConfig,
    *,
    allow_shared_task: bool = False,
) -> Command[Any]:
    """`resume` for async graphs.

    **Use one lock for the thread around this and the run.** A second `aresume` has to wait until that run ends.

        command = await aresume(graph, {pending.id: "yes"}, config)
        async for part in graph.astream(command, config, control=Stop()): ...

    You can resume some of the interrupts. The others are open again when that run ends.

    Raises `NotWaiting` if an interrupt isn't open any more, and `SharedTask` if the value could go to the wrong tool.

    Args:
        graph: The compiled graph or agent that you run, or one that was built the same way. It needs a
            checkpointer.
        values: One resume value for each interrupt that you want to resume, by its id. The tool gets it as the
            result of `interrupt()`.
        config: The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`.
        allow_shared_task: Set this for tools that share a task and always interrupt in the same order. Turns off
            `SharedTask`.
    """
    return await _resume(_Awaiting(graph), values, config, allow_shared_task)


def carry_on(graph: Graph, config: RunnableConfig) -> Command[Any] | None:
    """The input that makes a run go on whose worker died. Use it instead of `None`.

        for part in graph.stream(carry_on(graph, config), config, control=Stop()): ...

    With `None`, LangGraph can ask again what the user had decided just before the crash. And if the user had stopped
    that run, it would go on anyway. With this, it only saves that it was stopped.

    **Tools that were working when the worker died run again from their start**, as always in LangGraph. If one of them
    can't safely run twice, name it in the `never_rerun` of `StoppableMiddleware`, or send a new message instead. The
    model then reads that it may or may not have taken effect.

    Args:
        graph: The compiled graph or agent that you run, or one that was built the same way. It needs a
            checkpointer.
        config: The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`.
    """
    return now(_carry_on(_Blocking(graph), config))


async def acarry_on(graph: Graph, config: RunnableConfig) -> Command[Any] | None:
    """`carry_on` for async graphs. As there, tools that were working when the worker died run again.

        async for part in graph.astream(await acarry_on(graph, config), config, control=Stop()): ...

    Args:
        graph: The compiled graph or agent that you run, or one that was built the same way. It needs a
            checkpointer.
        config: The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`.
    """
    return await _carry_on(_Awaiting(graph), config)


def stop(graph: Graph, config: RunnableConfig, *, run_id: str | None = None, wait: float | None = None) -> bool:
    """`astop` for sync graphs.

    Args:
        graph: The compiled graph or agent that you run, or one that was built the same way. It needs a
            checkpointer.
        config: The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`.
        run_id: Stop only the run whose `Stop` has this `run_id`. Without it, the latest run of the thread is
            stopped.
        wait: Return only when the run has ended, and wait up to this many seconds for that. Raises a `TimeoutError`
            if it can't be sure in time. Leave it out to return as soon as the stop is saved.
    """
    return now(_stop(_Blocking(graph), config, run_id, wait))


async def astop(graph: Graph, config: RunnableConfig, *, run_id: str | None = None, wait: float | None = None) -> bool:
    """Stop what runs in a thread. Works on every server that uses the same checkpointer.

        await astop(graph, {"configurable": {"thread_id": thread_id}}, run_id=run_id)

    The run needs a `Stop`, and sees this the next time it looks: after half a second, if you didn't change that.

    With the `run_id` that you gave to its `Stop`, it stops only that run, also if it hasn't begun yet. Without one,
    it stops the latest run that has begun. If yours has ended and another one has begun, it stops that one.

    **It returns once the stop is saved, not once the run has ended.** Before you send the next message, wait for the
    stream to end. If another process reads the stream, use `wait`:

        await astop(graph, config, run_id=run_id, wait=10)

    When that returns, the run has ended and everything is saved. If it can't be sure in time, it raises a
    `TimeoutError`. The stop is saved all the same, so you can call it again. It can't be sure about a run that failed,
    was cancelled or hasn't begun, for example, even if nothing works any more. The Stopping guide has the whole list.

    Returns `False` if no model or tool was working when you called it. That isn't an error: the run is over, it's
    between two steps, or it hasn't begun yet and stops as soon as it begins, if you passed its `run_id`.

    Args:
        graph: The compiled graph or agent that you run, or one that was built the same way. It needs a
            checkpointer.
        config: The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`.
        run_id: Stop only the run whose `Stop` has this `run_id`. Without it, the latest run of the thread is
            stopped.
        wait: Return only when the run has ended, and wait up to this many seconds for that. Raises a `TimeoutError`
            if it can't be sure in time. Leave it out to return as soon as the stop is saved.
    """
    return await _stop(_Awaiting(graph), config, run_id, wait)


class _Awaiting:
    """What is needed from a graph and its checkpointer."""

    def __init__(self, graph: Graph) -> None:
        if not isinstance(graph.checkpointer, BaseCheckpointSaver):
            raise ValueError("This needs a graph that was compiled with a checkpointer")
        self.graph = graph
        self.saver: BaseCheckpointSaver = graph.checkpointer

    def runs(self, config: RunnableConfig) -> Runs:
        return Runs(self.saver, _thread_of(config))

    async def state(self, config: RunnableConfig, *, subgraphs: bool = False) -> StateSnapshot:
        return await self.graph.aget_state(config, subgraphs=subgraphs)

    async def pause(self, seconds: float) -> None:
        await asyncio.sleep(seconds)

    async def writes(self, config: RunnableConfig) -> list[PendingWrite]:
        saved = await self.saver.aget_tuple(config)
        return (saved.pending_writes or []) if saved else []

    async def save(self, config: RunnableConfig, given: _Given) -> None:
        await self.saver.aput_writes(config, [(_GIVEN, given)], f"{_GIVEN}{given['id']}")

    async def sends(self, config: RunnableConfig) -> Sequence[Any]:
        saved = await self.saver.aget_tuple(config)
        return (saved.checkpoint["channel_values"].get(_SENDS) or []) if saved else []


class _Blocking(_Awaiting):
    """The same, but every `await` is done at once. See `now`."""

    def runs(self, config: RunnableConfig) -> Runs:
        return BlockingRuns(self.saver, _thread_of(config))

    async def state(self, config: RunnableConfig, *, subgraphs: bool = False) -> StateSnapshot:
        return self.graph.get_state(config, subgraphs=subgraphs)

    async def pause(self, seconds: float) -> None:
        time.sleep(seconds)  # noqa: ASYNC251

    async def writes(self, config: RunnableConfig) -> list[PendingWrite]:
        saved = self.saver.get_tuple(config)
        return (saved.pending_writes or []) if saved else []

    async def save(self, config: RunnableConfig, given: _Given) -> None:
        self.saver.put_writes(config, [(_GIVEN, given)], f"{_GIVEN}{given['id']}")

    async def sends(self, config: RunnableConfig) -> Sequence[Any]:
        saved = self.saver.get_tuple(config)
        return (saved.checkpoint["channel_values"].get(_SENDS) or []) if saved else []


def _thread_of(config: RunnableConfig) -> str:
    return str(config["configurable"]["thread_id"])


async def _stop(io: _Awaiting, config: RunnableConfig, run_id: str | None, wait: float | None) -> bool:
    last = await _find_and_stop(io.runs(config), run_id)
    state = "not_found" if last is None else "working" if last.working else "not_working"
    about = fields(thread_id=_thread_of(config), run_id=run_id or (last.run_id if last else None), run_state=state)
    log.info("Stop requested, run state: %s", state, extra=about)
    if last is not None:
        stop_here(last.id)
    if wait is not None:
        await _until_ended(io, config, run_id, wait, begun=last is not None)
    return last is not None and last.working


async def _until_ended(io: _Awaiting, config: RunnableConfig, run_id: str | None, wait: float, *, begun: bool) -> None:
    runs = io.runs(config)
    its = {k: v for k, v in config["configurable"].items() if k not in ("checkpoint_id", "checkpoint_ns")}
    latest: RunnableConfig = {"configurable": its}
    end = time.monotonic() + wait
    seen: tuple[str, int] | None = None
    since = 0.0
    while True:
        run = await runs.read()
        begun = begun or (run is not None and run_id in (None, run.run_id))
        if run is not None and begun:  # if it's a newer one by now, that one has to end too
            if (run.id, run.beat) != seen:
                seen, since = (run.id, run.beat), time.monotonic()
            if run.working:
                if time.monotonic() - since > _shared.DEAD:
                    return  # its server died. The next run believes that after the same time
            elif await _has_ended(io, latest, run):
                return
        left = end - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"Not sure after {wait:g} seconds that the run in thread {runs.thread_id} has ended")
        await io.pause(min(left, _POLL))


async def _has_ended(io: _Awaiting, config: RunnableConfig, run: Run) -> bool:
    """For a run without a working model or tool. It may be between two steps, or in a node that we don't know."""
    state = await io.state(config)
    id = state.config["configurable"].get("checkpoint_id", "")
    # With `durability="exit"`, LangGraph saves nothing before the end, and with "async" it can be late
    if run.start is None or id < run.start:
        return False
    if not state.tasks:  # not `next`, which is also empty when all tasks of a step are done and the step isn't
        return True
    # Errors don't count, because the tasks beside a failed one may still save something. Interrupts only count if this
    # run raised them: after a resume, the old ones still show while their tools work again.
    if id == run.start:
        return False
    given = await _given(io, state)
    left = [task for task in state.tasks if task.result is None]
    return bool(left) and all(any(i.id not in given for i in task.interrupts) for task in left)


async def _find_and_stop(runs: Runs, run_id: str | None) -> Run | None:
    last = await runs.read()
    if run_id is not None and (last is None or last.run_id != run_id):
        await runs.stop_early(run_id)
        last = await runs.read()  # again, because it may have begun just before that
        if last is None or last.run_id != run_id:
            return None
    if last is not None:
        await runs.stop(last.id)  # also if it isn't working: it may be between two steps
    return last


async def _open_interrupts(io: _Awaiting, config: RunnableConfig) -> list[OpenInterrupt]:
    state = await io.state(config)
    given = await _given(io, state)
    return [OpenInterrupt(InterruptId(i.id), i.value) for i in state.interrupts if i.id not in given]


async def _resume(io: _Awaiting, values: ResumeValues, config: RunnableConfig, allow_shared_task: bool) -> Command[Any]:
    state = await io.state(config, subgraphs=True)
    given = await _given(io, state)
    earlier = given.keys()
    waiting = {i.id for i in state.interrupts} - earlier
    about = fields(thread_id=_thread_of(config), interrupt_ids=sorted(values.keys()))
    if not values or not values.keys() <= waiting:
        log.debug("Decision refused, because the interrupt isn't open", extra=about)
        raise NotWaiting(set(values.keys()) - waiting)
    if not allow_shared_task and await _shares_task(io, io.graph, state):
        log.debug("Decision refused, because several tools share a task", extra=about)
        raise SharedTask(SharedTask.__doc__)
    # Two calls can get here at the same time. Savers keep the first write with the same id, so see whose it was.
    # In the same order for everybody, so that the first interrupt decides about the others.
    by = uuid.uuid4().hex
    for id, value in sorted(values.items()):
        await io.save(_where(state), {"id": id, "value": value, "by": by})
        saved = [w for _, channel, w in await io.writes(_where(state)) if channel == _GIVEN and w["id"] == id]
        if not saved or saved[0]["by"] != by:
            log.debug("Decision refused, because another one was first", extra=about)
            raise NotWaiting({id})
    # The tools beside it that a crash left unfinished run again too
    unsure = _unsure(state, given, await io.runs(config).read()) if _unfinished(state, given) else None
    return Command(resume=Resume({**values, UNSURE: unsure} if unsure else values, earlier))


async def _carry_on(io: _Awaiting, config: RunnableConfig) -> Command[Any] | None:
    state = await io.state(config, subgraphs=True)
    given = await _given(io, state)
    lost = await _lost(io, state, given)
    values: dict[str, JsonValue] = {**lost}
    if state.tasks:  # not `next`: that can be empty although the step isn't done
        runs = io.runs(config)
        last = await runs.read()
        # A run that was interrupted had ended. A stop after that says nothing about the decision.
        # Nor if it died while it worked, and a later run got as far as this interrupt.
        now_at = state.config["configurable"].get("checkpoint_id", "")
        worked_here = last is not None and last.working and (last.step is None or last.step >= now_at)
        if last and last.stopped and (worked_here or not state.interrupts) and not await _is_older(runs, last):
            values[WAS_STOPPED] = True
        if unsure := _unsure(state, given, last):
            values[UNSURE] = unsure
    if values:
        was_stopped = WAS_STOPPED in values
        log.info(
            "Continuing after a crash",
            extra=fields(thread_id=_thread_of(config), lost_decisions=len(lost), was_stopped=was_stopped),
        )
    return Command(resume=Resume(values, given)) if values else None


async def _is_older(runs: Runs, run: Run) -> bool:
    """Whether the thread got new input after this run. The run with that input can have died before it saved itself."""
    latest = await runs.last_input()
    return latest is not None and run.step is not None and run.step < latest


def _unsure(state: StateSnapshot, given: dict[str, JsonValue], last: Run | None) -> JsonValue:
    """For `never_rerun`: what may have worked already. `None` if that's nothing."""
    tasks = _unfinished(state, given)
    if last is None:
        return None  # each run saves it before it starts such a tool
    if state.interrupts and not tasks:
        return None  # it only waits. Then nothing of a later step can have started from here
    step, now_at = last.step, state.config["configurable"].get("checkpoint_id", "")
    if step is not None and step < now_at:
        return None  # it ended between two steps, such as in a planned shutdown. Nothing of this one has started
    if step is not None and step > now_at:
        return ANY_CALL  # the last checkpoint never arrived, so its tasks get new ids
    return list(tasks) or None


def _unfinished(state: StateSnapshot, given: dict[str, JsonValue]) -> list[str]:
    """The tasks that didn't end, also inside subgraphs. Not those that wait for a decision: they have ended."""
    inside = state.config["configurable"].get("checkpoint_ns", "")
    found: list[str] = []
    for task in state.tasks:
        if task.result:
            continue
        if isinstance(task.state, StateSnapshot) and task.state.tasks:
            found += _unfinished(task.state, given)
        elif not task.interrupts or any(i.id in given for i in task.interrupts):
            found.append(f"{inside}|{task.name}:{task.id}" if inside else f"{task.name}:{task.id}")
    return found


def _where(state: StateSnapshot) -> RunnableConfig:
    configurable = state.config["configurable"]
    keys = ("thread_id", "checkpoint_ns", "checkpoint_id")
    return {"configurable": {"checkpoint_ns": "", **{k: configurable[k] for k in keys if k in configurable}}}


async def _given(io: _Awaiting, state: StateSnapshot) -> dict[str, JsonValue]:
    """The values that `resume` saved. They belong to one checkpoint, so they go when the graph moves on."""
    if not state.interrupts:
        return {}
    given: dict[str, JsonValue] = {}
    for _, channel, value in await io.writes(_where(state)):
        if channel == _GIVEN:
            given[value["id"]] = value["value"]
    return given


async def _lost(io: _Awaiting, state: StateSnapshot, given: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Resume values that LangGraph doesn't have, because the worker died before it saved them."""
    lost = {i.id: given[i.id] for i in state.interrupts if i.id in given}
    if not lost:
        return {}
    # It may have saved one after all, and only not said so. Given again, it would resume the tool's next interrupt.
    for snapshot, task in _interrupted(state):
        if lost.keys().isdisjoint(i.id for i in task.interrupts):
            continue
        writes = await io.writes(snapshot.config)
        if any(task_id == task.id and channel == _RESUME for task_id, channel, _ in writes):
            namespace = snapshot.config["configurable"].get("checkpoint_ns", "")
            path = f"{namespace}|{task.name}:{task.id}" if namespace else f"{task.name}:{task.id}"
            lost.pop(Interrupt.from_ns(None, path).id, None)  # the first interrupt of this task
    return lost


def _interrupted(state: StateSnapshot) -> Iterator[tuple[StateSnapshot, PregelTask]]:
    """The interrupted tasks, also inside subgraphs."""
    for task in state.tasks:
        if task.result:
            continue
        if isinstance(task.state, StateSnapshot):
            yield from _interrupted(task.state)
        elif task.interrupts:
            yield state, task


async def _shares_task(io: _Awaiting, graph: Pregel[Any, Any, Any, Any], state: StateSnapshot) -> bool:
    for task in state.tasks:
        if task.result or not task.interrupts or task.name not in graph.nodes:
            continue
        node = graph.nodes[task.name].bound
        if isinstance(node, Pregel) and isinstance(task.state, StateSnapshot):
            if await _shares_task(io, node, task.state):
                return True
        elif isinstance(node, ToolNode):
            if task.path[0] == _PUSH:
                sends, at = await io.sends(state.config), task.path[1]
                got = sends[at].arg if isinstance(at, int) and at < len(sends) else None
            else:
                got = state.values
            if _count_calls(got, node._messages_key) != 1:
                return True
    return False


def _count_calls(got: Any, messages_key: str) -> int:
    """How many unfinished calls a `ToolNode` has to run. 0 if that can't be seen."""
    if isinstance(got, dict) and got.get("__type") == "tool_call_with_context":
        return 1
    messages = got if isinstance(got, list) else _get(got, messages_key)
    if messages and isinstance(messages[-1], dict) and messages[-1].get("type") == "tool_call":
        return len(messages)
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    return sum(c.id not in answered for c in calls_of(last)) if last else 0


def _get(values: Any, key: str) -> list[Any]:
    return (values.get(key) if isinstance(values, dict) else getattr(values, key, None)) or []

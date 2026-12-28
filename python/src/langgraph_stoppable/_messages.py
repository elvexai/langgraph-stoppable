"""What is wrong with a conversation after a run broke off, and how to repair it."""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import ensure_config
from langgraph.checkpoint.base import BaseCheckpointSaver, Checkpoint, CheckpointTuple, PendingWrite
from langgraph.runtime import get_runtime
from langgraph.types import Interrupt

from ._log import fields, log

MARK = "stoppable"
"""The key in `additional_kwargs` of every message that this package adds, except cut-off replies."""

Mark = Literal["note", "unfinished", "waiting", "not_run", "cut_off"]


@dataclass(frozen=True, slots=True)
class StopNotices:
    """What the model is told after a stop, in place of the results that are missing."""

    unfinished: str = "Stopped before it finished. It may or may not have taken effect."
    """For a tool that was stopped while it worked."""
    waiting: str = "Not finished: it was waiting for the user's approval, and the conversation went on without it."
    """For a tool that waited at an interrupt when the user sent something else."""
    not_run: str = "Not run: stopped before this call started."
    """For a tool that the model had asked for, and that never started."""
    cut_off: str = "Not run: the arguments were cut off."
    """For a tool call that the model was still writing."""
    note: str | None = "[The user stopped you here.]"
    """A message at the end, which says that the user stopped the run. `None` leaves it out."""


DEFAULT_NOTICES = StopNotices()
_LOOK_BACK = 50
# LangGraph ignores saved writes of tasks that it doesn't know
GIVEN = "__stoppable_resume__"  # a value that `resume` saved
GIVEN_ELSEWHERE = "__stoppable_resumed__"  # the id of an interrupt that was resumed without `resume`
ASKED = "__stoppable_asked__"  # the id of an interrupt of a tool that `tool_call` runs, which saves the one above
SENDS = "__pregel_tasks"  # where the checkpoint has what was sent
INTERRUPT = "__interrupt__"
RESUME = "__resume__"
NULL_TASK_ID = "00000000-0000-0000-0000-000000000000"  # what a run was given for all of its tasks
_NOTHING = "stoppable_nothing_"


@dataclass(frozen=True, slots=True)
class Call:
    """A tool call that the model made. `valid` is false if its arguments couldn't be parsed."""

    id: str
    name: str
    valid: bool = True


def calls_of(message: BaseMessage) -> list[Call]:
    """Every call that needs a result. Providers also want one for calls with broken arguments."""
    if not isinstance(message, AIMessage):
        return []
    valid = [Call(c["id"], c["name"]) for c in message.tool_calls if c["id"]]
    broken = [Call(c["id"], c["name"] or "unknown", False) for c in message.invalid_tool_calls if c["id"]]
    return valid + broken


def stand_in(
    call: Call, mark: Literal["unfinished", "waiting", "not_run", "cut_off"], notices: StopNotices
) -> ToolMessage:
    """The result of a call that has none of its own."""
    text = {
        "unfinished": notices.unfinished,
        "waiting": notices.waiting,
        "not_run": notices.not_run,
        "cut_off": notices.cut_off,
    }[mark]
    return ToolMessage(
        text,
        tool_call_id=call.id,
        name=call.name,
        status="error",
        id=f"stoppable_{uuid.uuid4().hex}",
        additional_kwargs={MARK: mark},
    )


def nothing() -> AIMessage:
    """Middleware expects a message from the model, also when there is no text. `after_model` takes it out again."""
    return AIMessage("", id=f"{_NOTHING}{uuid.uuid4().hex}")


def is_nothing(message: BaseMessage) -> bool:
    return (message.id or "").startswith(_NOTHING)


def mark_of(message: BaseMessage) -> Mark | None:
    """What this package added the message for, or `None` if it didn't add it. For showing a stop in a UI.

    Args:
        message: A message from the state.
    """
    return message.additional_kwargs.get(MARK)


def note_message(notices: StopNotices, id: str) -> HumanMessage | None:
    # A human message, because not every provider takes a system message in the middle.
    if notices.note is None:
        return None
    return HumanMessage(notices.note, id=id, additional_kwargs={MARK: "note"})


def repair(
    messages: Sequence[BaseMessage],
    *,
    saver: BaseCheckpointSaver | None = None,
    messages_key: str = "messages",
    notices: StopNotices = DEFAULT_NOTICES,
) -> list[BaseMessage] | None:
    """Give every tool call its result, right after it. `None` means that nothing was missing.

    An earlier run can leave calls without one: its worker was killed, it failed, or it asked something and got
    a new message instead of resuming. With `saver`, tools that had finished keep their real result. LangGraph
    saves those, but drops them when new input arrives. That only works inside a graph.

    `arepair` is for async graphs.

    Args:
        messages: The messages of the state.
        saver: The graph's own checkpointer. With it, tools that had finished in a run that broke off keep their
            real result.
        messages_key: Where the graph's state has the messages.
        notices: Other texts for what the model is told after a stop.
    """
    turns = _turns(messages)
    if turns is None:
        return None
    saved = _Saved((c for t in turns for c in t.missing), messages_key)
    if saver and saved.wanted:
        for place in _places():
            try:
                _search(saver, place, saved)
            except RuntimeError:  # a stop in another thread added to what `InMemorySaver` loops over
                _search(saver, place, saved)
    return _fill(turns, saved, notices)


async def arepair(
    messages: Sequence[BaseMessage],
    *,
    saver: BaseCheckpointSaver | None = None,
    messages_key: str = "messages",
    notices: StopNotices = DEFAULT_NOTICES,
) -> list[BaseMessage] | None:
    """`repair` for async graphs.

    Args:
        messages: The messages of the state.
        saver: The graph's own checkpointer. With it, tools that had finished in a run that broke off keep their
            real result.
        messages_key: Where the graph's state has the messages.
        notices: Other texts for what the model is told after a stop.
    """
    turns = _turns(messages)
    if turns is None:
        return None
    saved = _Saved((c for t in turns for c in t.missing), messages_key)
    if saver and saved.wanted:
        for place in _places():
            try:
                await _asearch(saver, place, saved)
            except RuntimeError:  # as in `repair`
                await _asearch(saver, place, saved)
    return _fill(turns, saved, notices)


def _search(saver: BaseCheckpointSaver, place: RunnableConfig, saved: _Saved) -> None:
    for checkpoint in saver.list(place, limit=_LOOK_BACK):
        if saved.look(checkpoint):
            break


async def _asearch(saver: BaseCheckpointSaver, place: RunnableConfig, saved: _Saved) -> None:
    async for checkpoint in saver.alist(place, limit=_LOOK_BACK):
        if saved.look(checkpoint):
            break


@dataclass(slots=True)
class _Turn:
    """A message, and the results of its calls. Matched by turn, because some models use the same ids in every turn."""

    message: BaseMessage
    calls: list[Call]
    results: dict[str, ToolMessage]

    @property
    def missing(self) -> list[Call]:
        return [c for c in self.calls if c.id not in self.results]


def _turns(messages: Sequence[BaseMessage]) -> list[_Turn] | None:
    """`None` if every call has its result, right after it."""
    turns: list[_Turn] = []
    last: dict[str, _Turn] = {}  # who asked last for a call with this id
    good = True
    for message in messages:
        if is_nothing(message):
            good = False
            continue
        if isinstance(message, ToolMessage) and (turn := last.get(message.tool_call_id)):
            if message.tool_call_id not in turn.results:
                good = good and turn is turns[-1]
                turn.results[message.tool_call_id] = message
                continue
        turn = _Turn(message, calls_of(message), {})
        last |= {c.id: turn for c in turn.calls}
        turns.append(turn)
    return None if good and not any(t.missing for t in turns) else turns


def _fill(turns: list[_Turn], saved: _Saved, notices: StopNotices) -> list[BaseMessage]:
    real = saved.found
    missing, kept = sum(len(t.missing) for t in turns), len(real)
    log.info("Conversation repaired", extra=fields(thread_id=_thread_id(), kept_results=kept, stand_ins=missing - kept))
    out: list[BaseMessage] = []
    ids = {m.id for t in turns for m in (t.message, *t.results.values())}

    def add(message: ToolMessage, call: Call) -> None:
        # With a fixed id, it's the same message if this run breaks off too.
        id, n = message.id or f"stoppable_{call.id}", 1
        while id in ids:
            n += 1
            id = f"stoppable_{call.id}_{n}"
        ids.add(id)
        out.append(message.model_copy(update={"id": id}))

    for turn in turns:
        out.append(turn.message)
        if not turn.missing:
            out += turn.results.values()
            continue
        # No model can have read these results yet, since one was missing. So sorting them is safe, and Gemini
        # needs it: its adapter sends no ids and goes by position.
        for call in turn.calls:
            if call.id in turn.results:
                out.append(turn.results[call.id])
            elif found := real.pop(call.id, None):
                add(found, call)
            else:
                mark = "cut_off" if not call.valid else "waiting" if call.id in saved.waiting else "unfinished"
                new = stand_in(call, mark, notices)
                add(new.model_copy(update={"id": None}), call)
    return out


def _thread_id() -> str | None:
    thread_id = ensure_config().get("configurable", {}).get("thread_id")
    return None if thread_id is None else str(thread_id)


def _places() -> list[RunnableConfig]:
    """Where the results can be: with the graph that this node belongs to, and with the outermost one."""
    try:
        info = get_runtime().execution_info
    except (RuntimeError, KeyError):  # not in a graph
        return []
    if info is None or info.thread_id is None:
        return []
    own = info.checkpoint_ns.rpartition("|")[0]
    return [{"configurable": {"thread_id": info.thread_id, "checkpoint_ns": ns}} for ns in dict.fromkeys((own, ""))]


class _Saved:
    """Finds results that LangGraph saved and then dropped, and the calls that only waited for the user.

    They are with the checkpoint where the tools ran. Every message that was sent since then has made newer ones, so
    go back until the calls aren't there yet. The limit is for channels that can't be read here.
    """

    def __init__(self, calls: Iterable[Call], messages_key: str) -> None:
        self.found: dict[str, ToolMessage] = {}
        self.waiting: frozenset[str] = frozenset()
        self._looked = False  # who waited is clear
        self._names = {c.id: c.name for c in calls}
        self.wanted = self._names.keys()
        self._key = messages_key

    def look(self, saved: CheckpointTuple) -> bool:
        """Whether that's far enough."""
        messages = saved.checkpoint["channel_values"].get(self._key)
        if isinstance(messages, list) and not any(c.id in self.wanted for m in messages for c in calls_of(m)):
            return True
        writes = saved.pending_writes or []
        # LangGraph also dropped what these tools changed in the state. Their results would claim that it's there.
        changed = {task for task, channel, _ in writes if channel != self._key and not channel.startswith(_INTERNAL)}
        for task, channel, value in writes:
            if channel != self._key or task in changed:
                continue
            for message in value if isinstance(value, list) else [value]:
                if isinstance(message, ToolMessage) and message.tool_call_id in self.wanted:
                    self.found.setdefault(message.tool_call_id, message)
        # `resume` saves its values with the outermost graph, so inside another one nobody knows
        if not self._looked and not saved.config["configurable"].get("checkpoint_ns"):
            waiting = self._who_waits(saved.checkpoint, writes)
            self._looked, self.waiting = waiting is not None, waiting or frozenset()
        return len(self.found) == len(self.wanted)

    def _who_waits(self, checkpoint: Checkpoint, writes: Sequence[PendingWrite]) -> frozenset[str] | None:
        """The calls that waited for the user when the conversation went on. `None` if this isn't where that was.

        A tool that was resumed may have done its work. So this only names a call if nothing speaks against it.
        """
        sends = checkpoint["channel_values"].get(SENDS) or []
        sent = [_sent_calls(send) for send in sends]
        started = {c["id"] for calls in sent for c in calls} & self.wanted
        asked = {task: value for task, channel, value in writes if channel == INTERRUPT}
        if not started and not asked:
            return None
        if any(channel == RESUME and task == NULL_TASK_ID for task, channel, _ in writes):
            return frozenset()
        given = {value["id"] for _, channel, value in writes if channel == GIVEN}
        given |= {value for _, channel, value in writes if channel == GIVEN_ELSEWHERE}
        went_on = {task for task, channel, _ in writes if channel != INTERRUPT}
        # Only an interrupt of the tool's own task counts, or one of the middleware that runs before the tools. Not one
        # of a node beside them. Nor of a subagent, which may have done something before it asked
        after = {c.removeprefix(_NEXT) for c in checkpoint["channel_versions"] if c.startswith(_NEXT)}
        nodes = {s.node for s in sends} - after if started else {n for n in after if n.endswith(_MIDDLEWARE)}
        own = {interrupt_id(f"{node}:{task}") for node in nodes for task in asked}
        if started:  # without `tool_call`, nobody would have saved that a tool was resumed
            own &= {value for _, channel, value in writes if channel == ASKED}
        still = [its for task, its in asked.items() if task not in went_on and {i.id for i in its} <= own - given]
        if started:
            # Nothing says which task has which call. So each has to have one, and everything that is left has to wait
            left = started - self.found.keys()
            alone = len(started) == len(sent) and all(len(calls) == 1 for calls in sent)
            return frozenset(left) if alone and len(still) == len(left) else frozenset()
        names = {name for its in still for i in its for name in _asked_about(i.value)}
        return frozenset(c for c, name in self._names.items() if name in names)


def interrupt_id(namespace: str) -> str:
    """The id of the first interrupt of a task: `node:task id`, after those of the graphs that it's in."""
    return Interrupt.from_ns(None, namespace).id


def _asked_about(value: object) -> list[str]:
    """The names of the tools that LangChain's middleware asked about. That of another package can ask in any way."""
    actions = value.get("action_requests") if isinstance(value, dict) else None
    names = [a.get("name") for a in actions if isinstance(a, dict)] if isinstance(actions, list) else []
    return [name for name in names if isinstance(name, str)]


def _sent_calls(send: Any) -> list[dict[str, Any]]:
    """The tool calls in a `Send`. None if it has a whole state, which doesn't say what the node does with it."""
    arg = send.arg
    if isinstance(arg, dict):
        arg = [arg.get("tool_call", arg)]
    return [c for c in arg if isinstance(c, dict) and c.get("id")] if isinstance(arg, list) else []


_INTERNAL = ("__", "branch:")  # what LangGraph writes for itself
_NEXT = "branch:to:"  # the start of the channel that starts a node
_MIDDLEWARE = ".after_model"  # the end of the name of the nodes where LangChain's middleware asks

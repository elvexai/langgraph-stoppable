"""What is wrong with a conversation after a run broke off, and how to repair it."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import ensure_config
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.runtime import get_runtime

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
    saved = _Saved({c.id for t in turns for c in t.missing}, messages_key)
    if saver and saved.wanted:
        for place in _places():
            try:
                _search(saver, place, saved)
            except RuntimeError:  # a stop in another thread added to what `InMemorySaver` loops over
                _search(saver, place, saved)
    return _fill(turns, saved.found, notices)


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
    saved = _Saved({c.id for t in turns for c in t.missing}, messages_key)
    if saver and saved.wanted:
        for place in _places():
            try:
                await _asearch(saver, place, saved)
            except RuntimeError:  # as in `repair`
                await _asearch(saver, place, saved)
    return _fill(turns, saved.found, notices)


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


def _fill(turns: list[_Turn], real: dict[str, ToolMessage], notices: StopNotices) -> list[BaseMessage]:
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
                new = stand_in(call, "unfinished" if call.valid else "cut_off", notices)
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
    """Finds results that LangGraph saved and then dropped.

    They are with the checkpoint where the tools ran. Every message that was sent since then has made newer ones, so
    go back until the calls aren't there yet. The limit is for channels that can't be read here.
    """

    def __init__(self, ids: set[str], messages_key: str) -> None:
        self.found: dict[str, ToolMessage] = {}
        self.wanted = ids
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
        return len(self.found) == len(self.wanted)


_INTERNAL = ("__", "branch:")  # what LangGraph writes for itself

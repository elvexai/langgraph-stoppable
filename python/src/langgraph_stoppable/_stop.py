"""The stop itself: one object per run, which travels as LangGraph's own `control=`."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.runtime import RunControl, get_runtime

from ._log import log
from ._messages import DEFAULT_NOTICES, StopNotices, note_message
from ._shared import Shared

Source = Literal["stop_object", "same_process", "checkpointer", "before_start", "before_crash"]
"""How a stop reached its run, for the log."""


class Level:
    """The tools that run side by side.

    An agent that a tool starts has a level of its own. Else it would wait for the tool that it runs in.
    """

    __slots__ = ("busy",)

    def __init__(self) -> None:
        self.busy = 0


class Stop(RunControl):
    """Makes one run stoppable. Make a new one for each run.

        async for part in graph.astream(input, config, control=Stop(run_id=run_id)): ...

        await astop(graph, config, run_id=run_id)  # on any server. The stream then ends by itself

    If you have the object at hand, `Stop.stop()` does the same without the checkpointer.

    It's also a normal `RunControl`: `request_drain()` still does what LangGraph says it does.

    Args:
        check_every: How many seconds the run waits between two looks for a stop in the checkpointer. With `None`,
            it doesn't look: only `Stop.stop()` stops it, and nobody sees that it runs. It then saves only that a tool
            in `never_rerun` starts.
        run_id: A name for this run, such as a UUID that your client made up. Then `astop(graph, config, run_id=...)`
            stops only this run, also if the stop arrives before it has begun. Use a new one for each run.
    """

    __slots__ = ("_asked", "_bells", "_lock", "_mine", "_note_id", "_shared", "_stopped", "_top")

    def __init__(self, *, check_every: float | None = 0.5, run_id: str | None = None) -> None:
        super().__init__()
        self._stopped = False
        self._bells: set[Callable[[], None]] = set()  # one for everybody who waits for something here
        self._asked: set[str] = set()  # calls that the model asked for in this run, and that haven't started
        self._mine: set[str] = set()  # all calls that the model asked for in this run
        self._note_id = f"stoppable_{uuid.uuid4().hex}"  # always the same, so that no conversation gets two notes
        self._top = Level()
        self._lock = threading.Lock()
        self._shared = Shared(self, check_every, run_id)

    def stop(self) -> None:
        """Stop the run. Safe from any thread, more than once, and before or after the run."""
        self._end("stop_object")

    def _end(self, source: Source) -> None:
        first, self._stopped = not self._stopped, True
        self._ring()
        if first:
            log.info("Stop received, source: %s", source, extra=self._shared.about(source=source))

    @property
    def stopped(self) -> bool:
        """Whether somebody stopped the run. After the stream has ended, it tells you whether it ended early."""
        return self._stopped

    def _ring(self) -> None:
        for bell in tuple(self._bells):
            bell()

    async def _auntil(self, done: Callable[[], bool]) -> None:
        loop, event = asyncio.get_running_loop(), asyncio.Event()

        def bell() -> None:
            with contextlib.suppress(RuntimeError):  # the loop is closed, so nothing waits any more
                loop.call_soon_threadsafe(event.set)

        self._bells.add(bell)  # first this, then the check: `stop()` does it the other way round
        try:
            while not done():
                await event.wait()
                event.clear()
        finally:
            self._bells.discard(bell)

    def _until(self, done: Callable[[], bool], timeout: float | None = None) -> bool:
        event = threading.Event()
        end = None if timeout is None else time.monotonic() + timeout
        self._bells.add(event.set)
        try:
            while not done():
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                event.wait(left)
                event.clear()
            return True
        finally:
            self._bells.discard(event.set)

    def _level(self) -> Level:
        inside = _LEVEL.get()
        return inside[1] if inside and inside[0] is self else self._top

    def _new_level(self) -> None:
        """For everything that starts from here on in this context."""
        _LEVEL.set((self, Level()))

    def _enter(self, level: Level) -> None:
        with self._lock:
            level.busy += 1

    def _leave(self, level: Level) -> None:
        with self._lock:
            level.busy -= 1
        self._ring()


_LEVEL: ContextVar[tuple[Stop, Level] | None] = ContextVar("stoppable_level", default=None)


def current_stop() -> Stop | None:
    """The `Stop` of the run that this node or tool belongs to. `None` if it has none."""
    try:
        control = get_runtime().control
    except (RuntimeError, KeyError, AttributeError):  # not in a graph, such as in a tool's own test
        return None
    return control if isinstance(control, Stop) else None


def stopped(*, wait: float = 0) -> bool:
    """Whether the user stopped this run. For your own nodes, and for tools that run in a thread.

        for row in rows:
            if stopped():
                return "Stopped early."

    Args:
        wait: Wait up to this many seconds for a stop. Use it instead of `time.sleep`, but not in async code:
            `asyncio.sleep` ends at a stop by itself.
    """
    stop = current_stop()
    if stop is None:
        if wait:
            time.sleep(wait)
        return False
    return stop.stopped or (wait > 0 and stop._until(lambda: stop.stopped, wait))


def note(notices: StopNotices = DEFAULT_NOTICES) -> list[HumanMessage]:
    """The note that the user stopped here. Empty if nobody did.

    It has the same id in the whole run. So you can add it more than once, and `add_messages` keeps one.

    Args:
        notices: Other texts for what the model is told after a stop.
    """
    stop = current_stop()
    if stop is None or not stop.stopped:
        return []
    message = note_message(notices, id=stop._note_id)
    return [message] if message else []


def missing_note(messages: Sequence[BaseMessage], notices: StopNotices) -> list[HumanMessage]:
    """`note`, if these messages don't have it."""
    there = {m.id for m in messages}
    return [m for m in note(notices) if m.id not in there]

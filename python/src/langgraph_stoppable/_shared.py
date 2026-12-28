"""What servers tell each other about the runs of a thread, through the checkpointer that they share anyway.

Each run has one small checkpoint in a namespace of its own, which LangGraph never looks at. While a model or tool
works, the run renews it and looks for a stop there. Between two of them it says that nothing works. That's also how it
stays when a run is interrupted, fails or ends, because LangGraph doesn't tell us about those.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import AsyncGenerator, Callable, Coroutine, Generator, Iterable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, cast
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import ensure_config
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointMetadata, CheckpointTuple, empty_checkpoint

from ._log import Field, fields, log
from ._messages import GIVEN_ELSEWHERE

if TYPE_CHECKING:
    from ._stop import Stop

ResultT = TypeVar("ResultT")

NAMESPACE = "__stoppable__"
STOP = "__stoppable_stop__"
RESUME_MAP = "__pregel_resume_map"  # where LangGraph keeps the resume values of a run, for each step and subgraph
WAS_STOPPED = "0" * 32  # among those values, from `carry_on`. LangGraph wants keys that look like ids of interrupts
UNSURE = "1" * 32  # too: the tasks that a run left unfinished, whose tools may have worked. Or `ANY_CALL`
ANY_CALL = "*"  # each call that the new run didn't ask for itself
BEAT = 2.0  # how often a run renews its checkpoint
DEAD = 6.0  # how long another run waits for that, before it believes that the server died
PATIENCE = 2.0  # how long the end of a call waits for a slow checkpointer


class ThreadBusy(Exception):
    """Another run works in this thread. This one ended before its first model or tool call.

    This isn't a lock: two runs that start at the same moment can miss each other.
    """

    def __init__(self, thread_id: str) -> None:
        super().__init__(f"Another run works in thread {thread_id}")


@dataclass(frozen=True, slots=True)
class Run:
    """What is saved about a run."""

    id: str
    beat: int
    working: bool
    stopped: bool
    run_id: str | None
    start: str | None
    """The checkpoint of the graph that it started from. What is older says nothing about this run."""
    step: str | None
    """The checkpoint of the graph that its last model or tool started from. No tool of a later step has started."""


class Runs:
    """The runs of one thread."""

    def __init__(self, saver: BaseCheckpointSaver, thread_id: str) -> None:
        self.saver = saver
        self.thread_id = thread_id

    def _config(self, id: str | None = None, namespace: str = NAMESPACE) -> RunnableConfig:
        its = {"thread_id": self.thread_id, "checkpoint_ns": namespace}
        return {"configurable": its if id is None else {**its, "checkpoint_id": id}}

    async def read(self, id: str | None = None) -> Run | None:
        """This run, or the last one. Shallow checkpointers have only the last one, whatever you ask for."""
        saved = await self._get(self._config(id))
        if saved is None:
            return None
        metadata = cast("dict[str, Any]", saved.metadata)
        writes = saved.pending_writes or []
        return Run(
            id=saved.checkpoint["id"],
            beat=metadata.get("stoppable_beat", 0),
            working=metadata.get("stoppable_working", False),
            stopped=any(channel == STOP for _, channel, _ in writes),
            run_id=metadata.get("stoppable_run_id"),
            start=metadata.get("stoppable_start"),
            step=metadata.get("stoppable_step"),
        )

    async def write(
        self,
        id: str,
        beat: int,
        *,
        working: bool,
        run_id: str | None = None,
        start: str | None = None,
        step: str | None = None,
    ) -> None:
        checkpoint = empty_checkpoint()
        checkpoint["id"] = id
        metadata = {"source": "update", "step": 0, "parents": {}, "stoppable_beat": beat, "stoppable_working": working}
        if run_id is not None:
            metadata["stoppable_run_id"] = run_id
        if start is not None:
            metadata["stoppable_start"] = start
        if step is not None:
            metadata["stoppable_step"] = step
        await self._put(self._config(), checkpoint, cast(CheckpointMetadata, metadata))

    async def stop_early(self, run_id: str) -> None:
        """For a run that hasn't begun. In a place of its own, because a shallow checkpointer has one for all runs."""
        metadata = {"source": "update", "step": 0, "parents": {}}
        await self._put(self._early(run_id), empty_checkpoint(), cast(CheckpointMetadata, metadata))

    async def stopped_early(self, run_id: str) -> bool:
        return await self._get(self._early(run_id)) is not None

    def _early(self, run_id: str) -> RunnableConfig:
        return self._config(namespace=f"{NAMESPACE}:{run_id}")

    async def last_input(self) -> str | None:
        """The checkpoint of the graph with the last new input. Shallow checkpointers often don't have it any more."""
        found = await self._list(self._config(namespace=""), {"source": "input"}, 1)
        return found[0].checkpoint["id"] if found else None

    async def stop(self, id: str) -> None:
        await self._put_writes(self._config(id), STOP, True, STOP)

    async def _get(self, config: RunnableConfig) -> Any:
        return await self.saver.aget_tuple(config)

    async def _put(self, config: RunnableConfig, checkpoint: Any, metadata: CheckpointMetadata) -> None:
        await self.saver.aput(config, checkpoint, metadata, {})

    async def _put_writes(self, config: RunnableConfig, channel: str, value: object, task_id: str) -> None:
        await self.saver.aput_writes(config, [(channel, value)], task_id)

    async def _list(self, config: RunnableConfig, filter: dict[str, Any], limit: int) -> list[CheckpointTuple]:
        return [saved async for saved in self.saver.alist(config, filter=filter, limit=limit)]

    async def both(self, one: Coroutine[Any, Any, None], other: Coroutine[Any, Any, None]) -> None:
        """At the same time, because each may be a trip to a database far away."""
        for error in await asyncio.gather(one, other, return_exceptions=True):
            if error is not None:
                raise error

    async def pause(self, stop: Stop, done: Callable[[], bool], seconds: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop._auntil(done), seconds)

    async def wait(self, future: Future[None], seconds: float | None = None) -> None:
        # The shield, because somebody else may wait for the same one
        await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(future)), seconds)

    def start(self, work: Coroutine[Any, Any, None]) -> object:
        """Gives something to hold on to, or Python may throw the task away."""
        return asyncio.ensure_future(work)


class BlockingRuns(Runs):
    """The same, but every `await` is done at once. See `now`."""

    async def _get(self, config: RunnableConfig) -> Any:
        return self.saver.get_tuple(config)

    async def _put(self, config: RunnableConfig, checkpoint: Any, metadata: CheckpointMetadata) -> None:
        self.saver.put(config, checkpoint, metadata, {})

    async def _put_writes(self, config: RunnableConfig, channel: str, value: object, task_id: str) -> None:
        self.saver.put_writes(config, [(channel, value)], task_id)

    async def _list(self, config: RunnableConfig, filter: dict[str, Any], limit: int) -> list[CheckpointTuple]:
        return list(self.saver.list(config, filter=filter, limit=limit))

    async def both(self, one: Coroutine[Any, Any, None], other: Coroutine[Any, Any, None]) -> None:
        try:
            await one
            await other
        finally:
            other.close()

    async def pause(self, stop: Stop, done: Callable[[], bool], seconds: float) -> None:
        stop._until(done, seconds)

    async def wait(self, future: Future[None], seconds: float | None = None) -> None:
        future.result(seconds)

    def start(self, work: Coroutine[Any, Any, None]) -> object:
        thread = threading.Thread(target=now, args=(work,), name="stoppable_watch", daemon=True)
        thread.start()
        return thread


def now(work: Coroutine[Any, Any, ResultT]) -> ResultT:
    """Runs a coroutine that never really waits, without an event loop. So there is one version of the logic."""
    try:
        work.send(None)
    except StopIteration as e:
        return e.value
    raise AssertionError("it did wait")


_HERE: dict[str, Stop] = {}  # the runs that work in this process, by the id of their checkpoint


def stop_here(id: str) -> None:
    """Spares a run in this process the wait until it looks."""
    if stop := _HERE.get(id):
        stop._end("same_process")


def _place(kind: type[Runs]) -> tuple[Runs, str | None] | None:
    """The runs of this thread, and the checkpoint of the graph that this step started from."""
    configurable = ensure_config().get("configurable", {})
    saver, thread_id = configurable.get("__pregel_checkpointer"), configurable.get("thread_id")
    if not isinstance(saver, BaseCheckpointSaver) or thread_id is None:
        return None
    return kind(saver, str(thread_id)), (configurable.get("checkpoint_map") or {}).get("")


def save_start() -> None:
    """For a tool in `never_rerun`, in a run that saves nothing else: that tools of this step may have worked.

    Raises if that can't be saved. The tool must not start then, because after a crash nobody would know that it had.
    """
    now(_save_start(BlockingRuns))


async def asave_start() -> None:
    """`save_start` for async code."""
    await _save_start(Runs)


async def _save_start(kind: type[Runs]) -> None:
    if (place := _place(kind)) is None:
        return
    runs, step = place
    last = await runs.read()
    if last and step is not None and last.step == step:
        return  # a tool beside this one has saved it, or the run around this one
    # Not that it works, because nobody renews this. So it keeps no other run out
    await runs.write(_id_after(last.id if last else None), 0, working=False, step=step)


def save_resumed(ids: Iterable[str]) -> None:
    """For a tool in a run that was resumed without `resume`, which would have saved that.

    LangGraph only saves it when the tool ends. If the server dies before that, the interrupt would look open, and
    the model would read that the tool never did anything.
    """
    now(_save_resumed(BlockingRuns, ids))


async def asave_resumed(ids: Iterable[str]) -> None:
    """`save_resumed` for async code."""
    await _save_resumed(Runs, ids)


async def _save_resumed(kind: type[Runs], ids: Iterable[str]) -> None:
    if (place := _place(kind)) is None or place[1] is None:
        return
    runs, step = place
    for id in ids:
        await runs._put_writes(runs._config(step, ""), GIVEN_ELSEWHERE, id, f"{GIVEN_ELSEWHERE}{id}")


class Shared:
    """The part of a `Stop` that other servers see."""

    def __init__(self, stop: Stop, check_every: float | None, run_id: str | None) -> None:
        self._stop = stop
        self._check_every = check_every
        self._run_id = run_id
        self._thread_id: str | None = None  # once a model or tool has started
        self._id: str | None = None
        self._start: str | None = None  # as in `Run`
        self._step: str | None = None
        self.unsaved: Exception | None = None  # why it isn't saved that the models and tools of now work
        self._begun = False  # saved, and not stopped before that
        self._recorded = False  # only that it was there, because it was stopped before it began
        self._beat = 0
        self._looked = 0.0
        self._replaced = False  # by a run that thought this one had died
        self._working = 0  # how many models and tools
        self._closing = False
        self._watched: Future[None] | None = None  # done when the last watch ended
        self._watch_task: object = None
        self._turn: Future[None] = _done()  # opening and closing go one after another
        self._lock = threading.Lock()

    @property
    def saves(self) -> bool:
        """Whether the run saves that its models and tools work. If not, `never_rerun` needs `save_start`."""
        return self._check_every is not None

    def about(self, **more: Field | None) -> dict[str, Field]:
        """This run, for the log."""
        return fields(thread_id=self._thread_id, run_id=self._run_id, **more)

    @contextlib.contextmanager
    def working(self) -> Generator[None, None, None]:
        """Around a model or tool. Raises `ThreadBusy` if another run works in this thread."""
        found = self._find(BlockingRuns)
        if found is None:
            yield
            return
        now(self._enter(*found))
        try:
            yield
        finally:
            now(self._leave(found[0]))

    @contextlib.asynccontextmanager
    async def aworking(self) -> AsyncGenerator[None, None]:
        """`working` for async code."""
        found = self._find(Runs)
        if found is None:
            yield
            return
        await self._enter(*found)
        try:
            yield
        finally:
            await self._leave(found[0])

    def record(self) -> None:
        """Saves that this run was there, though it was stopped before its first model or tool. For `stop(wait=...)`."""
        if found := self._find(BlockingRuns):
            now(self._record(found[0]))

    async def arecord(self) -> None:
        """`record` for async code."""
        if found := self._find(Runs):
            await self._record(found[0])

    async def _record(self, runs: Runs) -> None:
        with self._lock:
            if self._recorded or self._working or self._id is not None:
                return
            self._recorded = True
        try:
            last = await runs.read()
            if last and last.working:  # a shallow checkpointer has one place for both, and that run needs it
                return
            self._id = _id_after(last.id if last else None)
            await self._save(runs, self._id, working=False)
        except Exception:
            log.warning("Couldn't save that a run was stopped before it began", exc_info=True, extra=self.about())

    def _find(self, kind: type[Runs]) -> tuple[Runs, bool] | None:
        """The runs of this thread, and whether this one goes on with what the user had stopped before a crash."""
        configurable = ensure_config().get("configurable", {})
        thread_id = configurable.get("thread_id")
        if self._thread_id is None and thread_id is not None:
            self._thread_id = str(thread_id)
        if not self.saves or (place := _place(kind)) is None:
            return None
        runs, self._step = place
        if self._start is None:
            self._start = self._step
        return runs, WAS_STOPPED in (configurable.get(RESUME_MAP) or {})

    async def _enter(self, runs: Runs, was_stopped: bool) -> None:
        with self._lock:
            self._working += 1
            first = self._working == 1
            before = self._turn
            if first:
                self._turn = mine = Future()
        try:
            if not first:
                await runs.wait(before)
                return
            try:
                with contextlib.suppress(ThreadBusy):  # of an earlier try
                    await runs.wait(before)
                await self._open(runs, was_stopped)
            except BaseException as e:
                if isinstance(e, ThreadBusy):
                    mine.set_exception(e)
                raise
            finally:
                if not mine.done():
                    mine.set_result(None)
        except BaseException:
            with self._lock:
                self._working -= 1
            raise

    async def _leave(self, runs: Runs) -> None:
        with self._lock:
            self._working -= 1
            if self._working or self._watched is None:
                return
            watched, self._watched = self._watched, None
            self._turn = watched
            self._closing = True
        self._stop._ring()
        try:
            await runs.wait(watched, PATIENCE)
        except TimeoutError:
            log.warning(
                "The checkpointer is slow. Others may think for a moment that this run still works", extra=self.about()
            )

    async def _open(self, runs: Runs, was_stopped: bool) -> None:
        self._closing = False
        self.unsaved = None
        # Saved before the model or tool starts. Else nobody would know if the server died just after that.
        try:
            if not self._begun or self._id is None:
                await self._begin(runs, was_stopped)
            else:
                # The look is there so that nothing starts after a stop between two steps
                if self._was_away():
                    await self._look(runs, self._id)
                await runs.both(self._save(runs, self._id, working=True), self._look(runs, self._id))
        except ThreadBusy:
            log.debug("Run refused, because another one works in this thread", extra=self.about())
            raise
        except Exception as e:
            self.unsaved = e
            log.warning(
                "Couldn't save that a run works. It continues, and tries again until it works",
                exc_info=True,
                extra=self.about(),
            )
            if was_stopped:
                self._stop._end("before_crash")
        self._watched = Future()
        self._watch_task = runs.start(self._watch(runs, was_stopped, self._watched))

    async def _begin(self, runs: Runs, was_stopped: bool) -> str:
        """If it fails somewhere, call it again."""
        if self._id is None:
            last = await runs.read()
            if last and last.working:
                last = await self._unless_alive(runs, last)
            # Kept from here on. With another id at the next try, this run would wait for itself, and miss a stop
            self._id = _id_after(last.id if last else None)
        else:
            await self._look(runs, self._id)
        id = self._id
        await self._save(runs, id, working=True)
        self._looked = time.monotonic()
        # Looks after it saved, and `astop` does it the other way round. So one of them sees the other
        early = self._run_id is not None and await runs.stopped_early(self._run_id)
        if early or was_stopped:
            self._stop._end("before_start" if early else "before_crash")
            await runs.stop(id)  # for the case that this one dies too
        self._begun = True
        return id

    async def _unless_alive(self, runs: Runs, last: Run) -> Run:
        """Waits until that run isn't working any more, or must have died. Compares no clocks of two servers."""
        end = time.monotonic() + DEAD
        while time.monotonic() < end and not self._stop.stopped:
            await runs.pause(self._stop, lambda: self._closing or self._stop.stopped, BEAT / 8)
            if self._closing:  # the model or tool ended first, so there's nothing to save
                raise ThreadBusy(runs.thread_id)
            seen = await runs.read() or last
            if not seen.working:
                return seen
            if (seen.id, seen.beat) != (last.id, last.beat):
                raise ThreadBusy(runs.thread_id)
        if not self._stop.stopped:
            log.info(
                "The last run of this thread seems to have died. Starting without it",
                extra=self.about(last_run_id=last.run_id),
            )
        return await runs.read() or last

    async def _watch(self, runs: Runs, was_stopped_before: bool, ended: Future[None]) -> None:
        every, stop = self._check_every, self._stop
        assert every is not None
        next_beat = time.monotonic() + BEAT
        failed = not self._begun  # there was a warning already
        log.debug("Listener started", extra=self.about())
        try:
            while True:
                if self._id is not None:
                    _HERE[self._id] = stop
                left = next_beat - time.monotonic()
                was_stopped = stop.stopped
                seconds = left if left > 0 and (was_stopped or left < every) else every
                await runs.pause(stop, lambda s=was_stopped: self._closing or stop.stopped != s, seconds)
                if self._closing:
                    break
                try:
                    id = self._id if self._begun else None
                    if id is None:
                        id = await self._begin(runs, was_stopped_before)
                    elif not stop.stopped or self._was_away():
                        await self._look(runs, id)
                    if time.monotonic() >= next_beat:
                        await self._save(runs, id, working=True)
                        next_beat = time.monotonic() + BEAT
                    failed = False
                except Exception:  # LangGraph itself says it if the checkpointer is gone for good
                    if not failed:
                        log.warning(
                            "Couldn't look for a stop. Trying again until it works", exc_info=True, extra=self.about()
                        )
                    failed = True
            if self._id is None:
                return
            try:
                if self._was_away():
                    await self._look(runs, self._id)
                await self._save(runs, self._id, working=False)
            except Exception:
                log.warning("Couldn't save that a run stopped working", exc_info=True, extra=self.about())
        finally:
            if self._id is not None:
                _HERE.pop(self._id, None)
            log.debug("Listener ended", extra=self.about())
            ended.set_result(None)

    def _was_away(self) -> bool:
        """So long that another run may have begun. Then this one has to look before it saves anything."""
        return time.monotonic() - self._looked > BEAT

    async def _look(self, runs: Runs, id: str) -> None:
        seen = await runs.read(id)
        self._looked = time.monotonic()
        if seen is None:
            return
        if seen.id > id:  # the checkpointer is shallow, and the place belongs to another run now
            self._replaced = True
        elif seen.id < id:  # an older run wrote over this one before it knew
            await self._save(runs, id, working=True)
        elif seen.stopped:
            self._stop._end("checkpointer")

    async def _save(self, runs: Runs, id: str, *, working: bool) -> None:
        if self._replaced:
            return
        self._beat += 1
        await runs.write(id, self._beat, working=working, run_id=self._run_id, start=self._start, step=self._step)


def _done() -> Future[None]:
    future: Future[None] = Future()
    future.set_result(None)
    return future


def _id_after(last: str | None) -> str:
    """Checkpointers sort by id, and ids start with the time. So a server whose clock is behind needs some help."""
    id = empty_checkpoint()["id"]
    return id if last is None or id > last else str(UUID(int=UUID(last).int + 1))

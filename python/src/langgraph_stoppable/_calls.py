"""Model and tool calls that a stop can end from inside, so that the graph finishes normally.

Async calls run in a task, which a stop cancels. Sync calls run in a thread. Python can't cancel one, so the run goes
on without it, and the thread ends itself at the next token or the next thing it starts.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from collections.abc import Awaitable, Callable, Collection, Coroutine, Iterable, Mapping, Sequence
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeAlias, TypeVar
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler, Callbacks
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, RemoveMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk, GenerationChunk
from langchain_core.runnables.config import ensure_config, var_child_runnable_config
from langchain_core.tools import BaseTool, StructuredTool, Tool
from langchain_core.tracers.context import register_configure_hook
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp, GraphInterrupt
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from ._log import Field, log
from ._messages import (
    ASKED,
    DEFAULT_NOTICES,
    GIVEN_ELSEWHERE,
    Call,
    StopNotices,
    arepair,
    calls_of,
    interrupt_id,
    repair,
    stand_in,
)
from ._shared import ANY_CALL, RESUME_MAP, UNSURE, asave_mark, asave_start, save_mark, save_start
from ._stop import Level, Stop, current_stop, missing_note, stopped

ResultT = TypeVar("ResultT")
ToolResult: TypeAlias = "ToolMessage | Command[Any]"
Work: TypeAlias = "asyncio.Task[ResultT] | Future[ResultT]"
DEFAULT_TIMEOUT = 5.0


@dataclass(frozen=True, slots=True)
class CutOff:
    """A model call that a stop ended."""

    message: AIMessage | None
    """The text so far, or `None` if there was none."""


class _Ended(BaseException):
    """Ends what still works in a thread after a stop. Not an `Exception`, so that nobody logs it or tries again."""


class _Handler(BaseCallbackHandler):
    run_inline = True  # otherwise chunks go through a thread, and arrive out of order

    def _check(self) -> None:
        raise NotImplementedError

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        self._check()

    def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        self._check()


_HIDDEN = {"nostream", "langsmith:nostream"}  # LangGraph doesn't show what a model with such a tag says


class _Listener(_Handler):
    """Hears what a model streams. Only the last attempt counts, since retries and fallbacks start again."""

    def __init__(self) -> None:
        self._run: UUID | None = None
        self._id: str | None = None
        self._texts: list[str] = []  # not the chunks: adding those up parses all arguments again for every token
        self._hidden: set[UUID] = set()
        self._closed = False
        self._lock = threading.Lock()

    def _check(self) -> None:
        if self._closed:
            raise _Ended

    def on_chat_model_start(self, *args: Any, run_id: UUID, tags: list[str] | None = None, **kwargs: Any) -> None:
        self._check()
        if not _HIDDEN.isdisjoint(tags or []):
            self._hidden.add(run_id)

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self._check()
            if not isinstance(chunk, ChatGenerationChunk) or not isinstance(chunk.message, AIMessageChunk):
                return
            if run_id in self._hidden:
                return
            if run_id != self._run:
                self._run, self._id, self._texts = run_id, None, []
            self._id = self._id or chunk.message.id
            self._texts.append(str(chunk.message.text))

    def close(self) -> AIMessage | None:
        """The text so far. The model can't say any more after this.

        Only the text: half a thought has no signature, half a call no arguments, and half a reply no id that the
        provider knows. Any of them would make the next request fail.
        """
        with self._lock:
            self._closed = True
        text = "".join(self._texts)
        return AIMessage(text, id=self._id) if text.strip() else None

    def listen(self) -> None:
        """To everything that starts from here on in this context."""
        _LISTENER.set(self)  # for a model that gets the config of its node, which replaces this one
        config = ensure_config()
        callbacks: Callbacks = config.get("callbacks")
        # First in the list. Else the screen can get a token that comes just after `close`
        if callbacks is None:
            callbacks = [self]
        elif isinstance(callbacks, list):
            callbacks = [self, *callbacks]
        else:
            callbacks = callbacks.copy()
            callbacks.add_handler(self, inherit=True)
            for handlers in (callbacks.handlers, callbacks.inheritable_handlers):
                handlers.remove(self)
                handlers.insert(0, self)
        config["callbacks"] = callbacks
        var_child_runnable_config.set(config)


_LISTENER: ContextVar[_Listener | None] = ContextVar("stoppable_listener", default=None)
register_configure_hook(_LISTENER, inheritable=True)


class _Ender(_Handler):
    """Ends an agent that a tool started, when the agent runs in a thread: at its next token, model or tool."""

    def __init__(self, stop: Stop, *, tool_in_thread: bool) -> None:
        self._stop = stop
        self._tool_in_thread = tool_in_thread

    def _check(self) -> None:
        if self._stop.stopped and (self._tool_in_thread or not _in_loop()):
            raise _Ended

    def on_llm_new_token(self, *args: Any, **kwargs: Any) -> None:
        self._check()

    def on_tool_start(self, *args: Any, **kwargs: Any) -> None:
        self._check()


def _in_loop() -> bool:
    """Whether this is async code. A stop cancels that, and it may still use a model to clean up."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


_ENDER: ContextVar[_Ender | None] = ContextVar("stoppable_ender", default=None)
register_configure_hook(_ENDER, inheritable=True)


def model_call(
    call: Callable[[], ResultT], messages_of: Callable[[ResultT], Sequence[BaseMessage]]
) -> ResultT | CutOff:
    """Run a model. A stop gives back the text that was streamed so far, at once.

    Most graphs want `reply` instead.

    Args:
        call: Calls the model.
        messages_of: Finds the messages in what `call` returns.
    """
    stop = current_stop()
    if stop is None:
        return call()
    if stop.stopped:
        stop._shared.record()
        return CutOff(None)
    listener = _Listener()

    def work() -> ResultT:
        listener.listen()
        return call()

    with stop._shared.working():
        if stop.stopped:  # `carry_on` found that the user had stopped this before the crash
            return CutOff(None)
        log.debug("Model call started", extra=stop._shared.about())
        future = _in_thread(stop, work)
        try:
            stop._until(lambda: future.done() or stop.stopped)
        except BaseException:  # somebody ended the whole run
            listener.close()
            raise
    return _model_result(stop, future, listener, messages_of)


async def amodel_call(
    call: Callable[[], Awaitable[ResultT]],
    messages_of: Callable[[ResultT], Sequence[BaseMessage]],
    *,
    stop_timeout: float = DEFAULT_TIMEOUT,
) -> ResultT | CutOff:
    """Run a model. A stop ends it at once, and gives back the text that was streamed so far.

    Most graphs want `areply` instead.

    Args:
        call: Calls the model.
        messages_of: Finds the messages in what `call` returns.
        stop_timeout: How many seconds to wait, after a stop, for the cancelled model call to end. Usually that
            takes no time at all. Before a stop, there is no limit: a model can take as long as it needs.
    """
    stop = current_stop()
    if stop is None:
        return await call()
    if stop.stopped:
        await stop._shared.arecord()
        return CutOff(None)
    listener = _Listener()

    async def work() -> ResultT:
        listener.listen()
        return await call()

    async with stop._shared.aworking():
        if stop.stopped:  # as in `model_call`
            return CutOff(None)
        log.debug("Model call started", extra=stop._shared.about())
        task = await _until_stopped(stop, work(), stop_timeout)
    return _model_result(stop, task, listener, messages_of)


def _model_result(
    stop: Stop, work: Work[ResultT], listener: _Listener, messages_of: Callable[[ResultT], Sequence[BaseMessage]]
) -> ResultT | CutOff:
    if stop.stopped and not _succeeded(work):
        cut_off = CutOff(listener.close())
        log.info("Model call cut off by a stop", extra=stop._shared.about(kept_text=cut_off.message is not None))
        return cut_off
    failed = not _succeeded(work)
    log.debug("Model call ended", extra=stop._shared.about(outcome="failed" if failed else "done"))
    result = work.result()
    calls = {c.id for m in messages_of(result) for c in calls_of(m)}
    stop._asked |= calls
    stop._mine |= calls
    return result


def reply(
    call: Callable[[list[BaseMessage]], BaseMessage],
    messages: Sequence[BaseMessage],
    *,
    saver: BaseCheckpointSaver | None = None,
    messages_key: str = "messages",
    notices: StopNotices = DEFAULT_NOTICES,
) -> list[BaseMessage]:
    """The model node of a custom graph. Returns what to add to the messages. `areply` is for async nodes.

        def llm(state):
            return {"messages": reply(model.invoke, state["messages"], saver=saver)}

    **Pass the messages of the state as they are.** Trim them or add a system message inside `call`, because a repair
    saves the whole list again. The messages need LangGraph's `add_messages`.

    It repairs the conversation first, if an earlier run broke off. After a stop, what it returns has no tool calls,
    so the usual routing ends the turn. The text so far comes straight from the model, so clean it after `reply`
    and not inside `call`.

    Args:
        call: Calls the model with the messages that it gets. Trim them or add a system message in here.
        messages: The messages of the state, all of them and unchanged.
        saver: The graph's own checkpointer. With it, tools that had finished in a run that broke off keep their
            real result.
        messages_key: Where the graph's state has the messages.
        notices: Other texts for what the model is told after a stop.
    """
    repaired = repair(messages, saver=saver, messages_key=messages_key, notices=notices)
    whole = list(messages) if repaired is None else repaired
    return _to_add(model_call(lambda: call(whole), lambda m: [m]), messages, repaired, notices)


async def areply(
    call: Callable[[list[BaseMessage]], Awaitable[BaseMessage]],
    messages: Sequence[BaseMessage],
    *,
    saver: BaseCheckpointSaver | None = None,
    messages_key: str = "messages",
    notices: StopNotices = DEFAULT_NOTICES,
    stop_timeout: float = DEFAULT_TIMEOUT,
) -> list[BaseMessage]:
    """The model node of a custom graph. Returns what to add to the messages. `reply` is for sync nodes.

        async def llm(state):
            return {"messages": await areply(model.ainvoke, state["messages"], saver=saver)}

    **Pass the messages of the state as they are.** Trim them or add a system message inside `call`, because a repair
    saves the whole list again. The messages need LangGraph's `add_messages`.

    It repairs the conversation first, if an earlier run broke off. After a stop, what it returns has no tool calls,
    so the usual routing ends the turn. The text so far comes straight from the model, so clean it after `reply`
    and not inside `call`.

    Args:
        call: Calls the model with the messages that it gets. Trim them or add a system message in here.
        messages: The messages of the state, all of them and unchanged.
        saver: The graph's own checkpointer. With it, tools that had finished in a run that broke off keep their
            real result.
        messages_key: Where the graph's state has the messages.
        notices: Other texts for what the model is told after a stop.
        stop_timeout: How many seconds to wait, after a stop, for the cancelled model call to end. Usually that
            takes no time at all. Before a stop, there is no limit: a model can take as long as it needs.
    """
    repaired = await arepair(messages, saver=saver, messages_key=messages_key, notices=notices)
    whole = list(messages) if repaired is None else repaired
    answer = await amodel_call(lambda: call(whole), lambda m: [m], stop_timeout=stop_timeout)
    return _to_add(answer, messages, repaired, notices)


def _to_add(
    answer: BaseMessage | CutOff,
    messages: Sequence[BaseMessage],
    repaired: list[BaseMessage] | None,
    notices: StopNotices,
) -> list[BaseMessage]:
    new: list[BaseMessage]
    if isinstance(answer, CutOff):
        new = [answer.message] if answer.message else []
    elif stopped() and calls_of(answer):
        text = only_text(answer)
        new = [text] if text else []
    else:
        new = [answer]
    if not any(calls_of(m) for m in new):
        new += missing_note(messages, notices)
    if repaired is None:
        return new
    return [RemoveMessage(id=REMOVE_ALL_MESSAGES), *repaired, *new]


def only_text(message: BaseMessage) -> AIMessage | None:
    """What stays of a reply when none of its calls will run. So nobody asks about them either."""
    text = str(message.text)
    if not text.strip():
        return None
    return AIMessage(text, id=message.id, usage_metadata=getattr(message, "usage_metadata", None))


def tool_call(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolResult],
    *,
    notices: StopNotices = DEFAULT_NOTICES,
    stop_timeout: float = DEFAULT_TIMEOUT,
    never_rerun: Collection[str] = (),
) -> ToolResult:
    """Run a tool in a sync graph. After a stop, the run waits for it for up to `stop_timeout` seconds.

        ToolNode(tools, wrap_tool_call=tool_call, awrap_tool_call=atool_call)

    A tool that checks `stopped()` can end early, and the model reads what it returns. One that doesn't is left
    behind, and the model reads that it may or may not have taken effect.

    Args:
        request: What `ToolNode` passes on: the tool call, the tool and the state.
        handler: Runs the tool. `ToolNode` passes this on too.
        notices: Other texts for what the model is told after a stop.
        stop_timeout: How many seconds to wait, after a stop, for the tool to end. Then the run ends without it.
            Before a stop, there is no limit: a tool can take as long as it needs.
        never_rerun: Names of tools that `carry_on` must not run again if they may have worked before a crash. The
            model reads that they may or may not have taken effect. Use it with `durability="sync"`, else a crash can
            lose the call itself, and the model asks for it again.
    """
    stop = current_stop()
    may_have_run = _may_have_run(stop, request, never_rerun)
    if stop is None:
        if may_have_run:
            return stand_in(_call_of(request), "unfinished", notices)
        if request.tool_call["name"] in never_rerun:
            save_start()
        if id := _resumed_elsewhere():
            save_mark(GIVEN_ELSEWHERE, id)
        try:
            return handler(request)
        except GraphInterrupt:
            save_mark(ASKED, _own_interrupt())
            raise
    call = _call_of(request)
    if stop.stopped:
        stop._shared.record()
        return _not_started(stop, call, notices)

    def work() -> ToolResult:
        _ENDER.set(_Ender(stop, tool_in_thread=True))
        stop._new_level()
        return handler(request)

    level = stop._level()
    stop._enter(level)
    try:
        with stop._shared.working():
            if stop.stopped:
                return _not_started(stop, call, notices)
            if may_have_run:  # only here, because an old run that isn't dead raises `ThreadBusy` first
                return _not_again(stop, call, notices)
            if stop._shared.unsaved and call.name in never_rerun:
                raise stop._shared.unsaved  # after a crash, nobody would know that this had started
            if call.name in never_rerun and not stop._shared.saves:
                save_start()
            if id := _resumed_elsewhere():
                save_mark(GIVEN_ELSEWHERE, id)
            if stop.stopped:  # while it saved that
                return _not_started(stop, call, notices)
            stop._asked.discard(call.id)  # from here on, it may have had an effect. Also if somebody tries it again
            _log_start(stop, call)
            future = _in_thread(stop, work)
            stop._until(lambda: future.done() or stop.stopped)
            stop._until(future.done, stop_timeout)
    finally:
        stop._leave(level)
    if _asks(future) and not stop.stopped:
        save_mark(ASKED, _own_interrupt())
        # LangGraph shows the interrupt once the tools beside this one are done. Until then a stop still counts.
        time.sleep(0.01)  # they may only be starting
        stop._until(lambda: _calm(stop, level))
    _log_end(stop, future, call, stop_timeout, left_behind=not future.done())
    return _tool_result(stop, future, call, notices)


async def atool_call(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolResult]],
    *,
    notices: StopNotices = DEFAULT_NOTICES,
    stop_timeout: float = DEFAULT_TIMEOUT,
    never_rerun: Collection[str] = (),
) -> ToolResult:
    """Run a tool in an async graph. A stop cancels it, and waits up to `stop_timeout` seconds for it to end.

        ToolNode(tools, wrap_tool_call=tool_call, awrap_tool_call=atool_call)

    A sync tool runs in a thread, which can't be cancelled. It can check `stopped()` and end early, and the model
    reads what it returns. A tool that hasn't ended by then is left behind. The model reads that it may or
    may not have taken effect.

    Args:
        request: What `ToolNode` passes on: the tool call, the tool and the state.
        handler: Runs the tool. `ToolNode` passes this on too.
        notices: Other texts for what the model is told after a stop.
        stop_timeout: How many seconds to wait, after a stop, for the tool to end. Then the run ends without it.
            Before a stop, there is no limit: a tool can take as long as it needs.
        never_rerun: Names of tools that `carry_on` must not run again if they may have worked before a crash. The
            model reads that they may or may not have taken effect. Use it with `durability="sync"`, else a crash can
            lose the call itself, and the model asks for it again.
    """
    stop = current_stop()
    may_have_run = _may_have_run(stop, request, never_rerun)
    if stop is None:
        if may_have_run:
            return stand_in(_call_of(request), "unfinished", notices)
        if request.tool_call["name"] in never_rerun:
            await asave_start()
        if id := _resumed_elsewhere():
            await asave_mark(GIVEN_ELSEWHERE, id)
        try:
            return await handler(request)
        except GraphInterrupt:
            await asave_mark(ASKED, _own_interrupt())
            raise
    call = _call_of(request)
    if stop.stopped:
        await stop._shared.arecord()
        return _not_started(stop, call, notices)
    in_thread = _is_sync(request.tool)

    async def work() -> ToolResult:
        _ENDER.set(_Ender(stop, tool_in_thread=in_thread))
        stop._new_level()
        return await handler(request)

    level = stop._level()
    stop._enter(level)
    try:
        async with stop._shared.aworking():
            if stop.stopped:
                return _not_started(stop, call, notices)
            if may_have_run:  # only here, because an old run that isn't dead raises `ThreadBusy` first
                return _not_again(stop, call, notices)
            if stop._shared.unsaved and call.name in never_rerun:
                raise stop._shared.unsaved  # after a crash, nobody would know that this had started
            if call.name in never_rerun and not stop._shared.saves:
                await asave_start()
            if id := _resumed_elsewhere():
                await asave_mark(GIVEN_ELSEWHERE, id)
            if stop.stopped:  # while it saved that
                return _not_started(stop, call, notices)
            stop._asked.discard(call.id)  # as in `tool_call`
            _log_start(stop, call)
            task = await _until_stopped(stop, work(), stop_timeout, cancel=not in_thread)
    finally:
        stop._leave(level)
    if _asks(task) and not stop.stopped:
        await asave_mark(ASKED, _own_interrupt())
        # As in `tool_call`. In small steps, so that the others get their turns even if the event loop was blocked.
        # Not until all have started: other middleware can answer a call by itself, and that one never does.
        for _ in range(10):
            await asyncio.sleep(0.001)
        await stop._auntil(lambda: _calm(stop, level))
    left_behind = not task.done() or (in_thread and task.cancelled())  # only the task was cancelled, not the thread
    _log_end(stop, task, call, stop_timeout, left_behind=left_behind)
    return _tool_result(stop, task, call, notices)


def _call_of(request: ToolCallRequest) -> Call:
    return Call(request.tool_call["id"] or "", request.tool_call["name"])


def _about(stop: Stop, call: Call, **more: Field) -> dict[str, Field]:
    return stop._shared.about(tool=call.name, tool_call_id=call.id or None, **more)


def _log_start(stop: Stop, call: Call) -> None:
    log.debug("Tool %s started", call.name, extra=_about(stop, call))


def _log_end(stop: Stop, work: Work[ToolResult], call: Call, stop_timeout: float, *, left_behind: bool) -> None:
    if left_behind:
        log.warning(
            "Tool %s didn't end in time after a stop, and was left behind. It may still be working",
            call.name,
            extra=_about(stop, call, stop_timeout=stop_timeout),
        )
        return
    error = None if work.cancelled() else work.exception()
    if isinstance(error, GraphBubbleUp):  # it asks the user, or tells LangGraph where to go
        log.debug(
            "Tool %s ended", call.name, extra=_about(stop, call, outcome="interrupted" if _asks(work) else "done")
        )
    elif not stop.stopped or _succeeded(work):
        log.debug("Tool %s ended", call.name, extra=_about(stop, call, outcome="failed" if error else "done"))
    elif isinstance(error, Exception):  # nobody else says it, because the model only reads that it didn't finish
        about = _about(stop, call, error_type=type(error).__name__)
        log.warning("Tool %s failed while it was being stopped", call.name, extra=about)
        log.debug("The error of tool %s", call.name, exc_info=error, extra=about)  # its text can have personal data
    else:
        log.info("Tool %s cut off by a stop", call.name, extra=_about(stop, call))


def _not_started(stop: Stop, call: Call, notices: StopNotices) -> ToolMessage:
    # If this run didn't ask for the call, an earlier one may have started it before it asked for approval.
    return stand_in(call, "not_run" if call.id in stop._asked else "unfinished", notices)


def _not_again(stop: Stop, call: Call, notices: StopNotices) -> ToolMessage:
    log.info("Tool %s may have worked before a crash, and doesn't run again", call.name, extra=_about(stop, call))
    return stand_in(call, "unfinished", notices)


def names_of(tools: Collection[str]) -> frozenset[str]:
    if isinstance(tools, str):
        raise TypeError(f"`never_rerun` needs a list of names, such as [{tools!r}]")
    return frozenset(tools)


def _may_have_run(stop: Stop | None, request: ToolCallRequest, never_rerun: Collection[str]) -> bool:
    """Whether this tool must not run twice, and an earlier run may have started this call."""
    call = _call_of(request)
    if call.name not in names_of(never_rerun):
        return False
    configurable = ensure_config().get("configurable", {})
    unsure = (configurable.get(RESUME_MAP) or {}).get(UNSURE)
    if not unsure:
        return False
    is_new = stop is not None and call.id in stop._mine
    if unsure == ANY_CALL:
        return stop is not None and not is_new
    task = str(configurable.get("checkpoint_ns", ""))
    # A subagent goes on where it was, or starts again. If it does, its model asks for new calls
    return any(task == one or (task.startswith(f"{one}|") and not is_new) for one in unsure)


def _own_interrupt() -> str:
    """The id that the first interrupt of this tool has, or would have."""
    return interrupt_id(ensure_config().get("configurable", {}).get("checkpoint_ns", ""))


def _resumed_elsewhere() -> str | None:
    """The interrupt of this tool, if the run resumes it with LangGraph's own `Command(resume={id: value})`."""
    values = ensure_config().get("configurable", {}).get(RESUME_MAP)
    if not values or isinstance(values, Resume):
        return None
    id = _own_interrupt()
    return id if id in values else None


class Resume(dict[str, Any]):
    """The resume values for LangGraph. It hands this object on to the tools as it is."""

    def __init__(self, values: Mapping[Any, Any], earlier: Iterable[str]) -> None:
        super().__init__(values)
        self.earlier = frozenset(earlier)
        """Interrupts of this step that were resumed before. A tool that raises one again may have done its work
        already, in a run that died."""


def _calm(stop: Stop, level: Level) -> bool:
    return stop.stopped or not level.busy


def _tool_result(stop: Stop, work: Work[ToolResult], call: Call, notices: StopNotices) -> ToolResult:
    if not stop.stopped or _succeeded(work):
        return work.result()
    if work.done() and not work.cancelled() and isinstance(error := work.exception(), GraphInterrupt):
        resume = ensure_config().get("configurable", {}).get(RESUME_MAP)
        resumed = isinstance(resume, Resume) and any(i.id in resume.earlier for i in error.args[0])
        return stand_in(call, "unfinished" if resumed else "waiting", notices)
    if work.done() and not work.cancelled() and isinstance(work.exception(), GraphBubbleUp):
        return work.result()  # raises: LangGraph's own signals are not errors
    return stand_in(call, "unfinished", notices)


def _is_sync(tool: BaseTool | None) -> bool:
    """Whether LangChain runs it in a thread in async graphs."""
    if tool is None or getattr(tool, "coroutine", None) is not None:
        return False
    return type(tool)._arun in (BaseTool._arun, StructuredTool._arun, Tool._arun)


def _succeeded(work: Work[Any]) -> bool:
    return work.done() and not work.cancelled() and work.exception() is None


def _asks(work: Work[Any]) -> bool:
    return work.done() and not work.cancelled() and isinstance(work.exception(), GraphInterrupt)


def _in_thread(stop: Stop, work: Callable[[], ResultT]) -> Future[ResultT]:
    """Not one from a pool: a thread that is left behind would block a place in it, and the end of the program."""
    future: Future[ResultT] = Future()
    future.add_done_callback(lambda _: stop._ring())
    context = contextvars.copy_context()

    def run() -> None:
        try:
            result = context.run(work)
        except BaseException as e:
            future.set_exception(e)
        else:
            future.set_result(result)

    threading.Thread(target=run, name="stoppable", daemon=True).start()
    return future


async def _until_stopped(
    stop: Stop, work: Coroutine[Any, Any, ResultT], timeout: float, *, cancel: bool = True
) -> asyncio.Task[ResultT]:
    """Run `work` in a task of its own. On a stop, cancel it once. Gives the task back, maybe unfinished."""
    task = asyncio.ensure_future(work)
    bell = asyncio.ensure_future(stop._auntil(lambda: stop.stopped))
    try:
        await asyncio.wait([task, bell], return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            if cancel:
                task.cancel()
            await asyncio.wait([task], timeout=timeout)
            if not cancel:
                task.cancel()
    except asyncio.CancelledError:  # somebody cancelled the whole run
        task.cancel()
        await asyncio.wait([task], timeout=timeout)
        raise
    finally:
        bell.cancel()
        task.add_done_callback(_seen)
    return task


def _seen(task: asyncio.Task[Any]) -> None:
    """Else asyncio logs "exception was never retrieved" for a tool that fails after it was left behind."""
    if not task.cancelled():
        task.exception()

"""Stopping for `create_agent` and deepagents."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    hook_config,
)
from langchain_core.messages import AIMessage, BaseMessage, RemoveMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command

from ._calls import DEFAULT_TIMEOUT, CutOff, amodel_call, atool_call, model_call, names_of, only_text, tool_call
from ._messages import DEFAULT_NOTICES, StopNotices, arepair, calls_of, is_nothing, nothing, repair
from ._stop import current_stop, missing_note, stopped


class RepairMiddleware(AgentMiddleware):
    """Only repairs what an earlier run left. `StoppableMiddleware` does this too.

    Args:
        saver: The agent's own checkpointer. Without it, tools that finished beside an open interrupt lose their
            results when the user writes something else.
        notices: Other texts for what the model is told after a stop.
    """

    def __init__(self, saver: BaseCheckpointSaver | None = None, *, notices: StopNotices = DEFAULT_NOTICES) -> None:
        super().__init__()
        self._saver = saver
        self._texts = notices

    def before_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        return _replace(repair(state["messages"], saver=self._saver, notices=self._texts))

    async def abefore_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        return _replace(await arepair(state["messages"], saver=self._saver, notices=self._texts))


def _replace(repaired: list[BaseMessage] | None) -> dict[str, Any] | None:
    return None if repaired is None else {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *repaired]}


class StoppableMiddleware(RepairMiddleware):
    """Lets a `Stop` end the agent at any moment. **Put it last in the list of middleware.**

        agent = create_agent(model, tools, middleware=[..., StoppableMiddleware(saver)], checkpointer=saver)

    A stop cuts off everything that comes after it, together with the model or tool: a middleware there that
    removes personal data never sees the cut-off text, and one that logs tools never gets to its end.

    Args:
        saver: The agent's own checkpointer. Without it, tools that finished beside an open interrupt lose their
            results when the user writes something else.
        notices: Other texts for what the model is told after a stop.
        stop_timeout: How many seconds to wait, after a stop, for the model call or tool that was cut off to end.
            Then the run ends without it. Before a stop, there is no limit: they can take as long as they need.
        never_rerun: Names of tools that `carry_on` must not run again if they may have worked before a crash. The
            model reads that they may or may not have taken effect. Use it with `durability="sync"`, else a crash can
            lose the call itself, and the model asks for it again.
    """

    def __init__(
        self,
        saver: BaseCheckpointSaver | None = None,
        *,
        notices: StopNotices = DEFAULT_NOTICES,
        stop_timeout: float = DEFAULT_TIMEOUT,
        never_rerun: Collection[str] = (),
    ) -> None:
        super().__init__(saver, notices=notices)
        self._stop_timeout = stop_timeout
        self._never_rerun = names_of(never_rerun)

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        stop = current_stop()
        if stop is None or not stop.stopped:
            return None
        stop._shared.record()
        return {"jump_to": "end"}

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        stop = current_stop()
        if stop is None or not stop.stopped:
            return None
        await stop._shared.arecord()
        return {"jump_to": "end"}

    def wrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        return _response(model_call(lambda: handler(request), lambda r: r.result))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        return _response(
            await amodel_call(lambda: handler(request), lambda r: r.result, stop_timeout=self._stop_timeout)
        )

    @hook_config(can_jump_to=["end"])
    def after_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Makes sure that nobody asks for approval after a stop."""
        last = state["messages"][-1]
        if is_nothing(last):
            return {"jump_to": "end", "messages": [RemoveMessage(id=last.id or "")]}
        if not stopped():
            return None
        if not isinstance(last, AIMessage):
            return {"jump_to": "end"}  # nothing new. The approval middleware would ask about an older reply
        if not calls_of(last):
            return None  # no jump, because that skips other middleware. One may want to clean the text
        if text := only_text(last):
            return {"messages": [text]}
        # Nobody saw anything of this reply. The jump skips middleware that cleans arguments, so they can't stay.
        return {"jump_to": "end", "messages": [RemoveMessage(id=last.id or "")]}

    @hook_config(can_jump_to=["end"])
    async def aafter_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        return self.after_model(state, runtime)

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]]
    ) -> ToolMessage | Command[Any]:
        return tool_call(
            request, handler, notices=self._texts, stop_timeout=self._stop_timeout, never_rerun=self._never_rerun
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        return await atool_call(
            request, handler, notices=self._texts, stop_timeout=self._stop_timeout, never_rerun=self._never_rerun
        )

    def after_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        messages = missing_note(state["messages"], self._texts)
        return {"messages": messages} if messages else None

    async def aafter_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        return self.after_agent(state, runtime)


def _response(result: ModelResponse[Any] | CutOff) -> ModelResponse[Any]:
    if isinstance(result, CutOff):
        # Other middleware reads the first message. `after_model` takes it out again if it's empty.
        return ModelResponse(result=[result.message or nothing()])
    return result


class _DeepAgentsRepair(RepairMiddleware):
    """deepagents swaps a built-in middleware for one with the same name."""

    @property
    def name(self) -> str:
        return "PatchToolCallsMiddleware"


def deepagents_middleware(
    saver: BaseCheckpointSaver | None = None,
    *,
    notices: StopNotices = DEFAULT_NOTICES,
    stop_timeout: float = DEFAULT_TIMEOUT,
    never_rerun: Collection[str] = (),
) -> list[AgentMiddleware[Any, Any, Any]]:
    """What to add at the end of `create_deep_agent`'s middleware.

        create_deep_agent(model, middleware=[..., *deepagents_middleware(saver)], checkpointer=saver)

    deepagents has a repair of its own that runs first, and tells the model that a tool didn't complete even if
    it did. This replaces it.

    Args:
        saver: The agent's own checkpointer. Without it, tools that finished beside an open interrupt lose their
            results when the user writes something else.
        notices: Other texts for what the model is told after a stop.
        stop_timeout: How many seconds to wait, after a stop, for the model call or tool that was cut off to end.
            Then the run ends without it. Before a stop, there is no limit: they can take as long as they need.
        never_rerun: Names of tools that `carry_on` must not run again if they may have worked before a crash. The
            model reads that they may or may not have taken effect. Use it with `durability="sync"`, else a crash can
            lose the call itself, and the model asks for it again.
    """
    return [
        _DeepAgentsRepair(saver, notices=notices),
        StoppableMiddleware(saver, notices=notices, stop_timeout=stop_timeout, never_rerun=never_rerun),
    ]

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallRequest, wrap_tool_call
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, RemoveMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.constants import END, START
from langgraph.errors import GraphBubbleUp
from langgraph.graph import MessagesState, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from langgraph_stoppable import arepair
from langgraph_stoppable.middleware import RepairMiddleware


def build(model: BaseChatModel, tools: list[BaseTool], saver: BaseCheckpointSaver) -> CompiledStateGraph:
    # #region agent
    agent = create_agent(
        model,
        tools,
        middleware=[RepairMiddleware(saver)],
        checkpointer=saver,
    )
    # #endregion agent
    return agent


def build_graph(model: BaseChatModel, saver: BaseCheckpointSaver) -> CompiledStateGraph:
    async def llm(state: MessagesState) -> dict[str, list[BaseMessage]]:
        return {"messages": [await model.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("llm", llm)

    # #region node
    async def repair_thread(state: MessagesState) -> dict[str, list[BaseMessage]]:
        repaired = await arepair(state["messages"], saver=saver)
        if repaired is None:  # nothing was missing
            return {}
        return {"messages": [RemoveMessage(REMOVE_ALL_MESSAGES), *repaired]}

    graph.add_node("repair_thread", repair_thread)
    graph.add_edge(START, "repair_thread")
    graph.add_edge("repair_thread", "llm")  # your own node that calls the model
    # #endregion node
    graph.add_edge("llm", END)
    return graph.compile(checkpointer=saver)


# #region errors
@wrap_tool_call
async def return_errors(
    request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]
) -> ToolMessage | Command[Any]:
    try:
        return await handler(request)
    except GraphBubbleUp:  # interrupt() needs to get through
        raise
    except Exception as error:
        return ToolMessage(f"The tool failed: {error}", tool_call_id=request.tool_call["id"], status="error")


# #endregion errors

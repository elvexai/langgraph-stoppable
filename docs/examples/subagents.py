import asyncio

from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from langgraph_stoppable import stopped
from langgraph_stoppable.middleware import StoppableMiddleware, deepagents_middleware


def build_deep_agent(
    model: BaseChatModel, small_model: BaseChatModel, saver: BaseCheckpointSaver
) -> CompiledStateGraph:
    # #region deepagents
    agent = create_deep_agent(
        model,
        middleware=deepagents_middleware(saver),  # only here, not in the subagent
        subagents=[
            {
                "name": "researcher",
                "description": "Researches a question.",
                "system_prompt": "You are a thorough researcher.",
                "model": small_model,
            }
        ],
        checkpointer=saver,
    )
    # #endregion deepagents
    return agent


def build_agent(model: BaseChatModel, small_model: BaseChatModel, saver: BaseCheckpointSaver) -> CompiledStateGraph:
    # #region tool
    researcher = create_agent(small_model)

    @tool
    async def research(question: str) -> str:
        """Research a question."""
        result = await researcher.ainvoke({"messages": [("user", question)]})  # no control=Stop() here
        return result["messages"][-1].text

    agent = create_agent(model, [research], middleware=[StoppableMiddleware(saver)], checkpointer=saver)
    # #endregion tool
    return agent


def research_tool(researcher: CompiledStateGraph) -> BaseTool:
    # #region partial
    @tool
    async def research(question: str) -> str:
        """Research a question."""
        text = ""
        try:
            async for token, _ in researcher.astream({"messages": [("user", question)]}, stream_mode="messages"):
                text += token.text
        except asyncio.CancelledError:
            return f"Cut off by the user. So far: {text}"
        return text

    # #endregion partial
    return research


def sync_research_tool(small_model: BaseChatModel, tools: list[BaseTool]) -> BaseTool:
    # #region partial_sync
    researcher = create_agent(small_model, tools, middleware=[StoppableMiddleware()])

    @tool
    def research(question: str) -> str:
        """Research a question."""
        messages = researcher.invoke({"messages": [("user", question)]})["messages"]
        if stopped():
            return "Cut off by the user. So far:\n" + "\n".join(message.text for message in messages[1:])
        return messages[-1].text

    # #endregion partial_sync
    return research


def researcher_with_memory(small_model: BaseChatModel, tools: list[BaseTool]) -> CompiledStateGraph:
    # #region memory
    researcher = create_agent(
        small_model,
        tools,
        middleware=[StoppableMiddleware()],  # repairs the subagent's own conversation
        checkpointer=True,  # LangGraph then keeps it, in the checkpointer of the main agent
    )
    # #endregion memory
    return researcher

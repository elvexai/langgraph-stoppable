from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Send

from langgraph_stoppable import areply, atool_call, stopped


def build(model: BaseChatModel, tools: list[BaseTool], saver: BaseCheckpointSaver) -> CompiledStateGraph:
    # #region graph
    with_tools = model.bind_tools(tools)

    async def call_model(messages: list[BaseMessage]) -> AIMessage:
        return await with_tools.ainvoke([SystemMessage("You are a helpful assistant."), *messages])

    async def llm(state: MessagesState):
        # without this package: [await call_model(state["messages"])]
        return {"messages": await areply(call_model, state["messages"], saver=saver)}

    def route(state: MessagesState):
        calls = getattr(state["messages"][-1], "tool_calls", [])
        return [Send("tools", [call]) for call in calls] or END

    graph = StateGraph(MessagesState)
    graph.add_node("llm", llm)
    graph.add_node("tools", ToolNode(tools, awrap_tool_call=atool_call))
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, ["tools", END])
    graph.add_edge("tools", "llm")
    agent = graph.compile(checkpointer=saver)
    # #endregion graph
    return agent


sent: list[str] = []


async def send_email(text: str) -> None:
    sent.append(text)


# #region node
async def email_reply(state: MessagesState) -> dict[str, list[BaseMessage]]:
    if not stopped():  # don't send half a reply
        await send_email(state["messages"][-1].text)  # your own code
    return {}


# #endregion node

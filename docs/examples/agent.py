from collections.abc import AsyncIterator

from langgraph.graph.state import CompiledStateGraph

from langgraph_stoppable import Stop, astop


# #region chat
async def send(agent: CompiledStateGraph, thread_id: str, run_id: str, text: str) -> AsyncIterator[str]:
    """Send a message, and stream the reply. `run_id` is a new one for each message, such as a UUID."""
    async for token, _ in agent.astream(
        {"messages": [("user", text)]},
        {"configurable": {"thread_id": thread_id}},
        control=Stop(run_id=run_id),
        stream_mode="messages",
    ):
        yield token.text


async def stop_run(agent: CompiledStateGraph, thread_id: str, run_id: str) -> bool:
    """Call this from anywhere that has the same checkpointer."""
    return await astop(agent, {"configurable": {"thread_id": thread_id}}, run_id=run_id)


# #endregion chat

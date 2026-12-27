from collections.abc import Iterator

from langgraph.graph.state import CompiledStateGraph

from langgraph_stoppable import Stop, stop


# #region chat
def send(agent: CompiledStateGraph, thread_id: str, run_id: str, text: str) -> Iterator[str]:
    for token, _ in agent.stream(
        {"messages": [("user", text)]},
        {"configurable": {"thread_id": thread_id}},
        control=Stop(run_id=run_id),
        stream_mode="messages",
    ):
        yield token.text


def stop_run(agent: CompiledStateGraph, thread_id: str, run_id: str) -> bool:
    return stop(agent, {"configurable": {"thread_id": thread_id}}, run_id=run_id)


# #endregion chat

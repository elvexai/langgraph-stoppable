from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphDrained
from langgraph.graph.state import CompiledStateGraph

from langgraph_stoppable import Stop

# #region shutdown
running: set[Stop] = set()  # the runs on this server


async def run(
    agent: CompiledStateGraph,
    config: RunnableConfig,
    message: dict[str, Any],
    run_id: str,
    continue_later: Callable[[RunnableConfig], Awaitable[None]],  # yours. It could add a job to a queue, for example
) -> None:
    control = Stop(run_id=run_id)
    running.add(control)
    try:
        async for _ in agent.astream(message, config, control=control, stream_mode="messages"):
            ...  # show it on the page
    except GraphDrained:
        await continue_later(config)  # on another server
    finally:
        running.discard(control)


def shut_down() -> None:
    """Call this when the server is told to end, usually by the signal SIGTERM. Then wait until `running` is empty."""
    for control in tuple(running):
        control.request_drain()


# #endregion shutdown

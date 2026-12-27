from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from langgraph_stoppable import Stop, aopen_interrupts, astop


# #region queue
@dataclass
class Queue:
    """One for each thread."""

    messages: list[HumanMessage] = field(default_factory=list)
    run_id: str | None = None
    paused: bool = False


async def send_all(agent: CompiledStateGraph, config: RunnableConfig, queue: Queue) -> None:
    """Send everything in the queue, one message after the other."""
    queue.paused = False
    while queue.messages and not queue.paused:
        message = queue.messages.pop(0)
        queue.run_id = message.id  # each message starts one run, so its id works for the run too
        async for token, _ in agent.astream(
            {"messages": [message]}, config, control=Stop(run_id=queue.run_id), stream_mode="messages"
        ):
            print(token.text, end="")
        if await aopen_interrupts(agent, config):
            return  # a tool waits for the user. Call this again after the decision


async def send_now(agent: CompiledStateGraph, config: RunnableConfig, queue: Queue, message: HumanMessage) -> None:
    """Stop the reply, and send this message next."""
    queue.messages.insert(0, message)
    await astop(agent, config, run_id=queue.run_id)


async def stop_all(agent: CompiledStateGraph, config: RunnableConfig, queue: Queue) -> None:
    """Stop the reply, and send nothing else. The other messages stay in the queue."""
    queue.paused = True
    await astop(agent, config, run_id=queue.run_id)


# #endregion queue

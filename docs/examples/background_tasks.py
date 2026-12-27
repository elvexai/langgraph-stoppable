import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable
from contextvars import Context
from uuid import uuid4

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from langgraph_stoppable import Stop, aopen_interrupts

from .queueing import Queue, send_all


def for_one_reply(
    export_orders: Callable[[int], Awaitable[str]], delete_file: Callable[[int], Awaitable[None]]
) -> tuple[list[BaseTool], Callable[[CompiledStateGraph, str, str, str], Awaitable[None]]]:
    # #region reply
    jobs: defaultdict[str, dict[int, asyncio.Task[str]]] = defaultdict(dict)  # for each thread, by year

    async def export(year: int) -> str:
        try:
            return await export_orders(year)
        except asyncio.CancelledError:
            await delete_file(year)  # clean up what is half done
            raise

    @tool
    async def start_export(year: int, runtime: ToolRuntime) -> str:
        """Start an export of a year's orders. Do other work meanwhile, and call get_export before you answer."""
        jobs[runtime.config["configurable"]["thread_id"]][year] = asyncio.create_task(export(year))
        return "Started."

    @tool
    async def get_export(year: int, runtime: ToolRuntime) -> str:
        """Wait for an export that you started, and get the name of its file."""
        job = jobs[runtime.config["configurable"]["thread_id"]].get(year)
        return await job if job else "You haven't started this export."

    async def send(agent: CompiledStateGraph, thread_id: str, run_id: str, text: str) -> None:
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        try:
            async for token, _ in agent.astream(
                {"messages": [("user", text)]}, config, control=Stop(run_id=run_id), stream_mode="messages"
            ):
                print(token.text, end="")
        finally:
            if left := jobs.pop(thread_id, {}).values():
                for job in left:
                    job.cancel()  # does nothing if the job is done
                await asyncio.wait(left, timeout=5)  # the time to clean up

    # #endregion reply
    return [start_export, get_export], send


def for_later(
    export_orders: Callable[[int], Awaitable[str]], build: Callable[[list[BaseTool]], CompiledStateGraph]
) -> tuple[CompiledStateGraph, defaultdict[str, Queue], Callable[[str], None]]:
    # #region later
    queues: defaultdict[str, Queue] = defaultdict(Queue)  # for each thread
    loops: dict[str, asyncio.Task[None]] = {}
    jobs: set[asyncio.Task[None]] = set()

    def start_loop(thread_id: str) -> None:
        """Send what's in the queue. Also call this after you add a message of the user."""
        if thread_id not in loops or loops[thread_id].done():
            config = {"configurable": {"thread_id": thread_id}}
            loops[thread_id] = asyncio.create_task(send_all(agent, config, queues[thread_id]))

    async def export(thread_id: str, year: int) -> None:
        try:
            result = f"is done: {await export_orders(year)}"
        except Exception as error:
            result = f"failed: {type(error).__name__}"
        queue = queues[thread_id]
        queue.messages.append(HumanMessage(f"<job>The export of {year} {result}</job>", id=str(uuid4())))
        waiting = await aopen_interrupts(agent, {"configurable": {"thread_id": thread_id}})
        if not waiting and not queue.paused:
            start_loop(thread_id)

    @tool
    async def start_export(year: int, runtime: ToolRuntime) -> str:
        """Start an export of a year's orders. A <job> message tells you when it ends, so don't wait for it."""
        work = export(runtime.config["configurable"]["thread_id"], year)
        job = asyncio.create_task(work, context=Context())  # an empty context: it isn't part of this run
        jobs.add(job)  # asyncio can lose a task that nobody holds on to
        job.add_done_callback(jobs.discard)
        return "Started."

    # #endregion later
    agent = build([start_export])
    return agent, queues, start_loop

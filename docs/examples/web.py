import asyncio
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from langgraph_stoppable import Stop, astop


# #region web
class Message(BaseModel):
    run_id: str  # the page makes this up, a new one for each message
    text: str


def create_app(agent: CompiledStateGraph) -> FastAPI:
    app = FastAPI()
    runs: set[asyncio.Task[None]] = set()  # asyncio can drop a task that nobody holds on to

    async def run(thread_id: str, message: Message, tokens: asyncio.Queue[str | None]) -> None:
        try:
            async for token, _ in agent.astream(
                {"messages": [("user", message.text)]},
                {"configurable": {"thread_id": thread_id}},
                control=Stop(run_id=message.run_id),
                stream_mode="messages",
            ):
                if isinstance(token, AIMessageChunk):  # only what the model writes
                    tokens.put_nowait(token.text)
        finally:
            tokens.put_nowait(None)  # the end

    @app.post("/threads/{thread_id}/messages")
    async def send(thread_id: str, message: Message) -> StreamingResponse:
        tokens: asyncio.Queue[str | None] = asyncio.Queue()
        task = asyncio.create_task(run(thread_id, message, tokens))
        runs.add(task)
        task.add_done_callback(runs.discard)

        async def reply() -> AsyncIterator[str]:  # if the page is closed, only this ends, and not the run
            while (text := await tokens.get()) is not None:
                yield text
            await task  # raises if the run failed

        return StreamingResponse(reply(), media_type="text/plain")

    @app.post("/threads/{thread_id}/runs/{run_id}/stop")
    async def stop(thread_id: str, run_id: str) -> None:
        await astop(agent, {"configurable": {"thread_id": thread_id}}, run_id=run_id)

    return app


# #endregion web

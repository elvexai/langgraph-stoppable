# /// script
# requires-python = ">=3.11"
# dependencies = ["fastapi", "uvicorn", "langchain", "langgraph-stoppable"]
#
# [tool.uv.sources]
# langgraph-stoppable = { path = "../python" }
# ///
"""The same agent, stopped in three ways. Start it with `uv run app.py`.

It uses a fake model. The readme says how to use a real one.
"""

import asyncio
import json
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel, FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphDrained
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import RunControl
from pydantic import BaseModel, Field

from langgraph_stoppable import Stop, astop, mark_of
from langgraph_stoppable.middleware import StoppableMiddleware

Side = Literal["cancel", "control", "stoppable"]


# --- The tools ---


@tool
async def book_flight(person: str) -> str:
    """Find a flight to Lisbon for somebody, and pay for it."""
    await asyncio.sleep(1 if person == "Ana" else 6)  # Sam's takes longer, so that you can stop it
    return "Booked"


@tool
async def book_table(day: str) -> str:
    """Book a table. Before this runs, the user has to approve it."""
    return "Booked"


TOOLS = [book_flight, book_table]
PROMPT = (  # only a real model reads it
    "You help people plan weekends. Keep it short, in plain text without Markdown. "
    "When somebody asks you to book something, call the tools at once, without asking for details."
)


# --- The model. It's a fake one from LangChain, so the demo is free and needs no key ---

PLAN = """Saturday
Lunch: sardines by the river.
Evening: fado in a tiny bar.

Sunday
6:00: three palaces in Sintra.
13:00: a surf lesson.
17:00: four museums.
21:00: dancing until your flight."""

SLOWER = """Saturday stays: sardines and fado.

Sunday
Sleep in, then custard tarts.
A bench with a view."""

FORGOT = "I don't have a plan for Saturday yet. What would you like to keep?"
ONE_BOOKED = "Ana's flight. Sam's was cut off, so it may be booked too. Let's check first, so you don't pay twice."
BOTH_BOOKED = "Both flights, and both are paid. Shall I try to cancel them?"


def call(name: str, **args: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": str(uuid.uuid4())}


def reply(messages: list[BaseMessage]) -> AIMessage:
    """The reply depends only on what the model gets to read. It doesn't know which agent is asking."""
    refuse_like_a_provider(messages)
    if messages[-1].type == "tool":
        return AIMessage("Both flights are booked.")
    asked = messages[-1].text
    if "flights" in asked:
        flights = [call("book_flight", person="Ana"), call("book_flight", person="Sam")]
        return AIMessage("Looking for the best ones.", tool_calls=flights)
    if "What's booked" in asked:
        booked = sum(message.type == "tool" and message.text == "Booked" for message in messages)
        return AIMessage(BOTH_BOOKED if booked == 2 else ONE_BOOKED)
    if "Book" in asked:
        return AIMessage("I found one. Shall I book it?", tool_calls=[call("book_table", day="Saturday")])
    if "Friday" in asked:
        return AIMessage("Sure, Friday it is. Shall I book it?", tool_calls=[call("book_table", day="Friday")])
    if any(message.type == "ai" and "fado" in message.text for message in messages):
        return AIMessage(SLOWER)
    return AIMessage(PLAN if sum(message.type == "human" for message in messages) == 1 else FORGOT)


def refuse_like_a_provider(messages: list[BaseMessage]) -> None:
    """OpenAI, Anthropic and others refuse a conversation in which a tool call has no result."""
    called = {call["id"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls}
    if called - {message.tool_call_id for message in messages if isinstance(message, ToolMessage)}:
        raise ValueError("No reply. Providers refuse a chat with a missing tool result.")


class DemoModel(FakeListChatModel):
    responses: list[str] = Field(default_factory=list)  # not used, `reply` picks one
    sleep: float | None = 0.018  # seconds for each letter

    def bind_tools(self, *args: Any, **kwargs: Any) -> Runnable[Any, AIMessage]:
        return self

    async def _astream(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        answer = reply(messages)
        async for chunk in FakeListChatModel(responses=[answer.text], sleep=self.sleep)._astream(messages):
            yield chunk
        calls = [
            tool_call_chunk(name=call["name"], args=json.dumps(call["args"]), id=call["id"], index=i)
            for i, call in enumerate(answer.tool_calls)
        ]
        if calls:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=calls))


# --- The agents. Cancel and RunControl use the same plain one, and only stop it differently ---


def ask_first() -> HumanInTheLoopMiddleware:
    return HumanInTheLoopMiddleware(interrupt_on={"book_table": True})


def plain_agent(model: BaseChatModel) -> CompiledStateGraph:
    return create_agent(model, TOOLS, system_prompt=PROMPT, middleware=[ask_first()], checkpointer=InMemorySaver())


def stoppable_agent(model: BaseChatModel) -> CompiledStateGraph:
    saver = InMemorySaver()
    middleware = [ask_first(), StoppableMiddleware(saver)]
    return create_agent(model, TOOLS, system_prompt=PROMPT, middleware=middleware, checkpointer=saver)


# --- The web app ---


class Event(TypedDict):
    type: Literal["user", "text", "call", "result", "waiting", "error"]
    text: str
    id: NotRequired[str]  # of the tool call
    stopped: NotRequired[bool]


class Message(BaseModel):
    run_id: str  # the page makes this up, a new one for each message
    text: str


def create_app(model: BaseChatModel) -> FastAPI:
    app = FastAPI()
    agents: dict[Side, CompiledStateGraph] = {
        "cancel": plain_agent(model),
        "control": plain_agent(model),
        "stoppable": stoppable_agent(model),
    }
    controls: dict[str, RunControl] = {}
    runs: dict[str, asyncio.Task[None]] = {}

    async def run(side: Side, thread_id: str, message: Message, events: asyncio.Queue[Event | None]) -> None:
        control = Stop(run_id=message.run_id) if side == "stoppable" else RunControl()
        controls[message.run_id] = control
        try:
            async for mode, part in agents[side].astream(
                {"messages": [("user", message.text)]},
                thread(thread_id),
                control=control,
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages" and isinstance(part[0], AIMessageChunk) and part[0].text:
                    events.put_nowait({"type": "text", "text": part[0].text})
                elif mode == "updates" and isinstance(part, dict):
                    for update in part.values():
                        for new in (update or {}).get("messages", []) if isinstance(update, dict | None) else []:
                            for event in tool_events(new):
                                events.put_nowait(event)
        except GraphDrained:
            pass  # how a run ends after `request_drain`, unless that was its last step
        except Exception as error:  # the page shows it, whatever it is
            events.put_nowait({"type": "error", "text": str(error)})
        finally:
            events.put_nowait(None)
            del runs[message.run_id], controls[message.run_id]

    @app.post("/{side}/threads/{thread_id}/messages")
    async def send(side: Side, thread_id: str, message: Message) -> StreamingResponse:
        events: asyncio.Queue[Event | None] = asyncio.Queue()
        runs[message.run_id] = asyncio.create_task(run(side, thread_id, message, events))

        async def lines() -> AsyncIterator[str]:
            while (event := await events.get()) is not None:
                yield json.dumps(event) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    async def stop_cancel(thread_id: str, run_id: str) -> None:
        if task := runs.get(run_id):
            task.cancel()

    async def stop_control(thread_id: str, run_id: str) -> None:
        if control := controls.get(run_id):
            control.request_drain()

    async def stop_stoppable(thread_id: str, run_id: str) -> None:
        await astop(agents["stoppable"], thread(thread_id), run_id=run_id)

    stops: dict[Side, Callable[[str, str], Awaitable[None]]] = {
        "cancel": stop_cancel,
        "control": stop_control,
        "stoppable": stop_stoppable,
    }

    @app.post("/{side}/threads/{thread_id}/runs/{run_id}/stop")
    async def stop(side: Side, thread_id: str, run_id: str) -> None:
        await stops[side](thread_id, run_id)

    @app.get("/{side}/threads/{thread_id}")
    async def saved(side: Side, thread_id: str) -> list[Event]:
        """What is left of the conversation. The page loads it after a stop."""
        state = await agents[side].aget_state(thread(thread_id))
        events: list[Event] = []
        for message in state.values.get("messages", []):
            if mark_of(message) == "note":
                continue  # it tells the model that the user stopped here, and isn't for people
            if message.text and message.type in ("human", "ai"):
                events.append({"type": "user" if message.type == "human" else "text", "text": message.text})
            events += tool_events(message)
        if state.interrupts:
            events.append({"type": "waiting", "text": ""})
        return events

    @app.get("/")
    def page() -> HTMLResponse:
        about = "a fake one with scripted replies" if isinstance(model, DemoModel) else "real"
        html = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("ABOUT_THE_MODEL", about))

    return app


def thread(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def tool_events(message: BaseMessage) -> list[Event]:
    if isinstance(message, ToolMessage):
        stopped = mark_of(message) is not None
        return [{"type": "result", "id": message.tool_call_id, "text": message.text, "stopped": stopped}]
    if not isinstance(message, AIMessage):
        return []
    names = {"book_flight": "Flight for {person}", "book_table": "Table on {day}"}
    return [
        {"type": "call", "id": call["id"] or "", "text": names[call["name"]].format(**call["args"])}
        for call in message.tool_calls
    ]


if __name__ == "__main__":
    import uvicorn

    print("Open http://localhost:8765")
    model = init_chat_model(sys.argv[1]) if len(sys.argv) > 1 else DemoModel()
    uvicorn.run(create_app(model), port=8765, log_level="warning")

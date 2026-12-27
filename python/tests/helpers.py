"""What most test files need. The models are in `fakes.py`, the checkpointers in `savers.py`."""

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

CONFIG: RunnableConfig = {"configurable": {"thread_id": "1"}}
SLOW = "one two three four five six seven eight"


def say(text: str = "hi") -> dict[str, list[BaseMessage]]:
    return {"messages": [HumanMessage(text)]}


async def messages_of(graph: Any, config: RunnableConfig = CONFIG) -> list[BaseMessage]:
    return (await graph.aget_state(config)).values["messages"]


def results(messages: Sequence[BaseMessage]) -> dict[str | None, str]:
    return {m.name: m.text for m in messages if m.type == "tool"}


async def until(done: Callable[[], object], seconds: float = 5) -> None:
    async with asyncio.timeout(seconds):
        while not done():  # noqa: ASYNC110
            await asyncio.sleep(0.001)

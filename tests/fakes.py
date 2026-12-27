"""A model that streams a script, and the rules that every provider has for a conversation."""

import asyncio
import json
import re
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.chat_models import agenerate_from_stream, generate_from_stream
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk


def tc(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": f"toolu_{uuid.uuid4().hex[:12]}", "type": "tool_call"}


def ai(content: Any = "", *calls: dict[str, Any]) -> AIMessage:
    return AIMessage(content, tool_calls=list(calls))


class Scripted(BaseChatModel):
    """Says `turns` one after another, or what `follow` makes of the conversation so far."""

    turns: list[AIMessage] = []
    follow: Callable[[Sequence[BaseMessage]], AIMessage] | None = None
    seen: list[Any] = []
    delay: float = 0.0
    at: tuple[int, Callable[[], None]] | None = None  # calls it just before the n-th chunk
    fail_after: int | None = None  # the first attempt breaks off after so many chunks

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return generate_from_stream(self._stream(messages, stop, run_manager, **kwargs))

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        for part in self._parts(messages):
            time.sleep(self.delay)
            chunk = ChatGenerationChunk(message=part)
            if run_manager:
                run_manager.on_llm_new_token(part.text, chunk=chunk)
            yield chunk

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return await agenerate_from_stream(self._astream(messages, stop, run_manager, **kwargs))

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        for part in self._parts(messages):
            await asyncio.sleep(self.delay)
            chunk = ChatGenerationChunk(message=part)
            if run_manager:
                await run_manager.on_llm_new_token(part.text, chunk=chunk)
            yield chunk

    def _parts(self, messages):
        self.seen.append(list(messages))
        turn = self.follow(messages) if self.follow else self.turns[min(len(self.seen), len(self.turns)) - 1]
        for i, part in enumerate(chunks_of(turn)):
            if self.at and i == self.at[0]:
                self.at[1]()
            if self.fail_after is not None and i == self.fail_after:
                self.fail_after = None
                raise ConnectionError("the line broke")
            yield part


def chunks_of(turn: AIMessage) -> list[AIMessageChunk]:
    out = []
    text = [{"type": "text", "text": turn.content}] if turn.content else []
    blocks = turn.content if isinstance(turn.content, list) else text
    for i, block in enumerate(blocks):
        key = "thinking" if block["type"] == "thinking" else "text"
        out += [
            AIMessageChunk([{"type": block["type"], key: w, "index": i}]) for w in re.findall(r"\S+\s*", block[key])
        ]
        if block.get("signature"):
            out.append(AIMessageChunk([{"type": "thinking", "signature": block["signature"], "index": i}]))
    for i, call in enumerate(turn.tool_calls, len(blocks)):
        raw = json.dumps(call["args"])
        first = {"name": call["name"], "args": raw[:4], "id": call["id"], "index": i}
        out.append(AIMessageChunk("", tool_call_chunks=[first]))
        out.append(AIMessageChunk("", tool_call_chunks=[{"name": None, "args": raw[4:], "id": None, "index": i}]))
    usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
    return [*out, AIMessageChunk("", chunk_position="last", usage_metadata=usage)]


def problem(messages: Sequence[BaseMessage], ordered: bool = True) -> str | None:
    """What a provider would refuse, or `None`."""
    waiting: list[str] = []
    ids = set()
    for m in messages:
        if m.type == "system":
            continue
        if m.id and m.id in ids:
            return f"there twice: {m.id}"
        ids.add(m.id)
        if m.type == "tool":
            if m.tool_call_id not in waiting:
                return "a result for no open call"
            if ordered and waiting[0] != m.tool_call_id:
                return "results out of order"
            waiting.remove(m.tool_call_id)
            continue
        if waiting:
            return f"{m.type} before every call was answered"
        if m.type == "ai":
            if not m.tool_calls and not m.text.strip():
                return "an empty reply"
            waiting = [c["id"] for c in m.tool_calls]
            blocks = [b for b in m.content if isinstance(b, dict)] if isinstance(m.content, list) else []
            if any(b.get("type") == "thinking" and not b.get("signature") for b in blocks):
                return "thinking without a signature"
    return "unanswered at the end" if waiting else None


def show(messages: Sequence[BaseMessage]) -> str:
    lines = []
    for m in messages:
        calls = [f"{c['name']}#{c['id'][-4:]}" for c in getattr(m, "tool_calls", [])]
        extra = f" calls={calls}" if calls else f" for=#{m.tool_call_id[-4:]} {m.status}" if m.type == "tool" else ""
        lines.append(f"  {m.type:6}{m.text[:80]!r}{extra}")
    return "\n".join(lines)

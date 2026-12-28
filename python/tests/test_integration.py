"""The real providers. They must accept the conversation after a stop at the moments that matter.

    uv run --env-file ../.env pytest -m integration -n 5     # costs money: at most about $2.50 a run

The keys are in .env.sample. A provider without a key is skipped, but fails in CI. Without `-m integration`, only a
fake model runs, which tests the scenarios themselves.
"""

import asyncio
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from fakes import Scripted, ai, problem, tc
from langgraph_stoppable import Stop, aopen_interrupts, aresume, mark_of
from langgraph_stoppable.middleware import StoppableMiddleware
from usage import Usage

CONFIG = {"configurable": {"thread_id": "1"}, "recursion_limit": 12}
LIMIT = 3000  # tokens per reply, so that a run can't get expensive
MODELS = json.loads((Path(__file__).parents[2] / "scripts/models.json").read_text())  # see scripts/models.py


def named(provider: str) -> str:
    """The model for one of the providers below."""
    lab = provider.partition("-")[0]
    return os.environ.get(f"STOPPABLE_{lab.upper()}_MODEL") or MODELS.get(provider, MODELS[lab])["model"]


def anthropic():
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=named("anthropic"), max_tokens=LIMIT, thinking={"type": "adaptive"})


def openai(provider="openai", **options):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=named(provider), max_tokens=LIMIT, **options)


def gemini():
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = named("gemini")
    return ChatGoogleGenerativeAI(
        model=model, max_tokens=LIMIT, include_thoughts=True, thinking_level="low", api_key=os.environ["GEMINI_API_KEY"]
    )


OLD = {"use_responses_api": False, "reasoning_effort": "none"}
THINKS = {"use_responses_api": True, "reasoning": {"effort": "low", "summary": "auto"}}
NOT_STORED = {**THINKS, "store": False, "include": ["reasoning.encrypted_content"]}
PROVIDERS: dict[str, tuple[str, Callable[[], BaseChatModel]]] = {
    "anthropic": ("ANTHROPIC_API_KEY", anthropic),
    "openai-responses": ("OPENAI_API_KEY", lambda: openai(**THINKS)),
    "openai-not-stored": ("OPENAI_API_KEY", lambda: openai(**NOT_STORED)),
    "openai-completions": (
        "OPENAI_API_KEY",
        lambda: openai("openai-completions", **OLD),
    ),
    "gemini": ("GEMINI_API_KEY", gemini),
}


@tool
async def look(place: str) -> str:
    """Look what is in a place."""
    return f"There is a red ball in the {place}."


@tool
async def delete(place: str) -> str:
    """Delete everything in a place. This takes a minute."""
    await asyncio.sleep(60)
    return "Deleted."


@tool
async def pay(amount: int) -> str:
    """Pay an amount. The user is asked first, so call it right away."""
    return f"Paid {amount}." if interrupt(amount) == "yes" else f"The user said no to {amount}."


@dataclass
class Moment:
    """Stops when this is true, for a token that was streamed or a tool that was called."""

    prompt: str
    when: Callable[[BaseMessage, str], bool]  # the token, and all text so far
    fake: list[AIMessage]


WORDS = " ".join(f"word{i}" for i in range(60))
MOMENTS = {
    "at once": Moment("Think well, then write a poem about the sea.", lambda t, text: True, [ai(WORDS)]),
    "in the text": Moment("Write a story of 300 words about a ball.", lambda t, text: len(text) > 60, [ai(WORDS)]),
    "in a call": Moment(
        "Use the look tool on the kitchen right away.",
        lambda t, text: bool(getattr(t, "tool_call_chunks", None)),
        [ai("", tc("look", place="kitchen")), ai(WORDS)],
    ),
    "after a tool": Moment(
        "Use the look tool on the kitchen, and then write 200 words about what is there.",
        lambda t, text: t.type == "tool",
        [ai("", tc("look", place="kitchen")), ai(WORDS)],
    ),
    "in the text after a tool": Moment(
        "Say nothing yet and use the look tool on the kitchen. Then write 300 words about what is there.",
        lambda t, text: "ball" in text and len(text) > 60,
        [ai("", tc("look", place="kitchen")), ai("The red ball is " + WORDS)],
    ),
}


def models():
    for name, (key, make) in PROVIDERS.items():
        off = not os.environ.get(key) and not os.environ.get("CI")
        yield pytest.param(make, id=name, marks=[pytest.mark.integration, pytest.mark.skipif(off, reason=f"no {key}")])


ALL = [pytest.param(None, id="fake"), *models()]


def build(make, *turns: AIMessage):
    model = make() if make else Scripted(turns=[*turns, ai("yes")], seen=[], delay=0.001)
    if make:
        provider = next(name for name, (_, its) in PROVIDERS.items() if its is make)
        model.callbacks = [Usage(provider, named(provider))]
    saver = InMemorySaver()
    return create_agent(model, [look, delete, pay], middleware=[StoppableMiddleware(saver)], checkpointer=saver)


async def run(graph, input, when=None) -> str:
    """Gives the text that was on the screen."""
    stop, text = Stop(), ""
    if isinstance(input, str):
        input = {"messages": [HumanMessage(input)]}
    async with asyncio.timeout(120):
        async for token, _ in graph.astream(input, CONFIG, control=stop, stream_mode="messages"):
            if token.type == "AIMessageChunk":
                text += token.text
            if when and not stop.stopped and when(token, text):
                stop.stop()
    return text


async def goes_on(graph, make) -> list[BaseMessage]:
    """The next message works. Gives the conversation before it."""
    before = (await graph.aget_state(CONFIG)).values["messages"]
    wrong = problem(before)
    assert not wrong or (make is gemini and "signature" in wrong), wrong
    assert await run(graph, "Don't use any tools now. Just answer with the word yes.")
    return before


@pytest.mark.parametrize("moment", MOMENTS)
@pytest.mark.parametrize("make", ALL)
async def test_stop(make, moment):
    m = MOMENTS[moment]
    graph = build(make, *m.fake)
    seen = await run(graph, m.prompt, m.when)
    before = await goes_on(graph, make)
    assert mark_of(before[-1]) == "note", "the model was done before the stop"
    said = "".join(m.text for m in before if m.type == "ai")
    assert "".join(seen.split()) == "".join(said.split()), "the conversation has what was on the screen"


@pytest.mark.parametrize("make", ALL)
async def test_stop_beside_a_finished_tool(make):
    graph = build(make, ai("", tc("look", place="kitchen"), tc("delete", place="garage")))
    prompt = "In one go, call the look tool on the kitchen and the delete tool on the garage, in parallel."
    done: list[str] = []
    stop = Stop()

    async def click():
        while not done:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        stop.stop()

    clicking = asyncio.create_task(click())
    async with asyncio.timeout(50):
        async for name, payload in graph.astream(
            {"messages": [HumanMessage(prompt)]}, CONFIG, control=stop, stream_mode=["messages", "tasks"]
        ):
            if name == "tasks" and payload["name"] == "tools" and "input" in payload:
                done.append(payload["id"])
    await clicking
    before = await goes_on(graph, make)
    results = {m.name: m for m in before if m.type == "tool"}
    if set(results) != {"look", "delete"}:
        pytest.skip("the model didn't call both at once")
    assert "red ball" in results["look"].text and mark_of(results["delete"]) == "unfinished"


@pytest.mark.parametrize("make", ALL)
async def test_approvals(make):
    graph = build(make, ai("", tc("pay", amount=11), tc("pay", amount=22)), ai("done"))
    await run(graph, "In one go, call the pay tool twice, in parallel: for 11 and for 22.")
    open_ = {q.value: q.id for q in await aopen_interrupts(graph, CONFIG)}
    if set(open_) != {11, 22}:
        pytest.skip("the model didn't call both at once")
    await run(graph, await aresume(graph, {open_[22]: "yes"}, CONFIG))
    assert [q.value for q in await aopen_interrupts(graph, CONFIG)] == [11]
    await run(graph, "Don't pay anything now. Just answer with the word yes.")  # instead of the other yes
    before = await goes_on(graph, make)
    results = [m.text for m in before if m.type == "tool"]
    assert "Paid 22." in results and "Paid 11." not in results

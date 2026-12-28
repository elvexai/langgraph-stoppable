"""What the integration tests say about tokens and costs, and which models they choose. Free, with a fake server."""

import json
import sys
from pathlib import Path

import pytest
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from helpers import CONFIG, say
from langgraph_stoppable import Stop
from langgraph_stoppable.middleware import StoppableMiddleware
from test_providers import CASES, Server
from usage import Usage

sys.path.append(str(Path(__file__).parents[2] / "scripts"))
import costs
import models


@pytest.mark.parametrize("case, used", {"anthropic": (10, 9), "responses": (5, 5), "gemini": (5, 2)}.items())
async def test_counts_replies(case, used, tmp_path, monkeypatch):
    make, script, _ = CASES[case]
    file, saver = tmp_path / "usage.jsonl", InMemorySaver()
    async with Server() as server:
        model = make(server.url)
        model.callbacks = [Usage(case, "some-model", file)]
        graph = create_agent(model, [], middleware=[StoppableMiddleware(saver)], checkpointer=saver)
        server.reset([list(script(1, []))], 999)
        async for _ in graph.astream(say(), CONFIG, control=Stop(), stream_mode="messages"):
            pass
        server.reset([list(script(2, []))], 3)  # goes quiet after 3 events
        stop = Stop()
        async for _ in graph.astream(say(), CONFIG, control=stop, stream_mode="messages"):
            stop.stop()
    entries = [json.loads(line) for line in file.read_text().splitlines()]
    assert [(e["input"], e["output"]) for e in entries if "ended" in e] == [used]
    monkeypatch.setitem(costs.PRICES, "some-model", {"input": 1000, "output": 10_000, "cache_read": 100})
    cost = f"${(used[0] * 1000 + used[1] * 10_000) / 1_000_000:.4f}"
    assert f"| {case} | some-model | 2 | 1 | {used[0]} | {used[1]} | {cost} |" in costs.report(file)


def test_cached_input_is_cheaper(tmp_path, monkeypatch):
    file = tmp_path / "usage.jsonl"
    file.write_text(
        '{"provider": "a", "model": "b", "started": 1, "ended": 1, "input": 1000, "cached": 900, "output": 0}'
    )
    monkeypatch.setitem(costs.PRICES, "b", {"input": 1000, "output": 0, "cache_read": 100})
    assert "$0.1900" in costs.report(file)


def test_a_model_without_a_price(tmp_path):
    file = tmp_path / "usage.jsonl"
    file.write_text('{"provider": "a", "model": "b", "started": 1}\n')
    assert "| a | b | 1 | 1 | 0 | 0 | ? |" in costs.report(file) and "no price" in costs.report(file)


def test_chooses_the_newest_model():
    def model(id: str, released: str, price: float = 5, **more):
        about = {"id": id, "family": "x", "release_date": released, "tool_call": True, "reasoning": True}
        about |= {"modalities": {"output": ["text"]}, "cost": {"input": 1, "output": price, "cache_read": 0.1}}
        return id, {**about, "reasoning_options": [{"values": ["low"]}], **more}

    found = dict(
        [
            model("x-1", "2026-01-01"),
            model("x-1-5", "2026-02-01"),
            model("x-1-5-healthcare", "2026-03-01"),
            model("x-latest", "2026-03-01"),
            model("x-huge", "2026-03-01", 40, family="huge"),
            model("x-image", "2026-03-01", modalities={"output": ["image"]}),
            model("x-old", "2026-03-01", status="deprecated"),
            model("x-always-thinks", "2026-03-01", reasoning_options=[{"values": ["high"]}]),
        ]
    )
    best = {"model": "x-1-5", "released": "2026-02-01", "input": 1, "output": 5, "cache_read": 0.1}
    assert models.newest(found, "low") == best
    found |= dict([model("y-new", "2026-04-01", family=None)])
    assert models.newest(found, "low")["model"] == "y-new", "nobody says that it is a variant"

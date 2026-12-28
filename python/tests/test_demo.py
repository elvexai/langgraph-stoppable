"""The demo in `demo/` still works, and what it shows is true."""

import asyncio
import importlib.util
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType

from httpx import ASGITransport, AsyncClient

DEMO = Path(__file__).parents[2] / "demo"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("demo_app", DEMO / "app.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Events = list[dict[str, str]]


@asynccontextmanager
async def open_page(demo: ModuleType, sleep: float = 0.001) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(demo.create_app(demo.DemoModel(sleep=sleep)))
    async with AsyncClient(transport=transport, base_url="http://demo") as page:
        yield page


async def talk(
    page: AsyncClient, side: str, first: str, then: str, stop_after: float | None = 1.5
) -> tuple[Events, Events, Events]:
    """What is saved after the first message, the reply to the second one, and what is saved in the end."""

    async def send(run_id: str, text: str) -> Events:
        response = await page.post(f"/{side}/threads/1/messages", json={"run_id": run_id, "text": text})
        return [json.loads(line) for line in response.text.splitlines()]

    async def saved() -> Events:
        return (await page.get(f"/{side}/threads/1")).json()

    run = asyncio.create_task(send(f"{side}-1", first))
    if stop_after:
        await asyncio.sleep(stop_after)
        assert not run.done()
        await page.post(f"/{side}/threads/1/runs/{side}-1/stop")
    await run
    return await saved(), await send(f"{side}-2", then), await saved()


def kinds(events: Events) -> list[str]:
    return [event["type"] for event in events]


def text_of(events: Events) -> str:
    return "".join(event["text"] for event in events if event["type"] == "text")


async def test_page():
    async with open_page(load()) as page:
        assert "<title>" in (await page.get("/")).text


async def test_stopping_while_the_model_writes():
    demo = load()
    start = "Evening: fado.\nSunday: "
    demo.PLAN = start + "busy " * 10_000  # it's never done before the stop
    messages = "Plan me a weekend.", "Keep Saturday."
    async with open_page(demo) as page:
        (cancelled, forgot, _), (kept, slower, _) = await asyncio.gather(
            talk(page, "cancel", *messages), talk(page, "stoppable", *messages)
        )

    assert kinds(cancelled) == ["user"]  # what it had written is gone
    assert text_of(forgot) == demo.FORGOT

    assert kinds(kept) == ["user", "text"]
    assert kept[1]["text"].startswith(start)
    assert text_of(slower) == demo.SLOWER


async def test_run_control_lets_the_model_write_to_the_end():
    demo = load()
    demo.PLAN = "Evening: fado.\nSunday: " + "busy " * 600 + "The end."  # at least three seconds
    async with open_page(demo) as page:
        saved, slower, _ = await talk(page, "control", "Plan me a weekend.", "Keep Saturday.")

    assert text_of(saved) == demo.PLAN
    assert text_of(slower) == demo.SLOWER


async def test_stopping_while_tools_work():
    demo = load()
    messages = "Book flights for Ana and Sam.", "What's booked?"
    async with open_page(demo) as page:
        (_, refused, lost), (drained, both, _), (kept, one, _) = await asyncio.gather(
            *(talk(page, side, *messages, stop_after=3) for side in ("cancel", "control", "stoppable"))
        )

    assert kinds(refused) == ["error"]
    assert "result" not in kinds(lost)  # also the one for Ana, whose flight was booked

    assert [event["text"] for event in drained if event["type"] == "result"] == ["Booked", "Booked"]
    assert text_of(both) == demo.BOTH_BOOKED

    ana, sam = (event for event in kept if event["type"] == "result")
    assert (ana["text"], ana["stopped"]) == ("Booked", False)
    assert sam["stopped"]
    assert text_of(one) == demo.ONE_BOOKED


async def test_run_control_can_leave_a_call_without_a_result():
    async with open_page(load(), sleep=0.1) as page:  # so the stop comes before the tools start
        saved, refused, _ = await talk(page, "control", "Book flights for Ana and Sam.", "What's booked?")

    assert kinds(saved) == ["user", "text", "call", "call"]
    assert kinds(refused) == ["error"]


async def test_writing_instead_of_approving():
    messages = "Book Saturday.", "Make it Friday."
    async with open_page(load()) as page:
        (plain, refused, _), (kept, answer, end) = await asyncio.gather(
            *(talk(page, side, *messages, stop_after=None) for side in ("cancel", "stoppable"))
        )

    assert kinds(plain) == kinds(kept) == ["user", "text", "call", "waiting"]
    assert kinds(refused) == ["error"]
    assert "error" not in kinds(answer)
    assert kinds(end) == ["user", "text", "call", "result", "user", "text", "call", "waiting"]

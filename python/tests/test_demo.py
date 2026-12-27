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
async def open_page(demo: ModuleType) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(demo.create_app(demo.DemoModel(sleep=0.001)))
    async with AsyncClient(transport=transport, base_url="http://demo") as page:
        yield page


async def talk(page: AsyncClient, side: str, first: str, then: str, stop: bool = True) -> tuple[Events, Events, Events]:
    """What is saved after the first message, the reply to the second one, and what is saved in the end."""

    async def send(run_id: str, text: str) -> Events:
        response = await page.post(f"/{side}/threads/1/messages", json={"run_id": run_id, "text": text})
        return [json.loads(line) for line in response.text.splitlines()]

    async def saved() -> Events:
        return (await page.get(f"/{side}/threads/1")).json()

    run = asyncio.create_task(send(f"{side}-1", first))
    if stop:
        await asyncio.sleep(1.5)
        await page.post(f"/{side}/threads/1/runs/{side}-1/stop")
    await run
    return await saved(), await send(f"{side}-2", then), await saved()


async def both(demo: ModuleType, first: str, then: str, stop: bool = True) -> list[tuple[Events, Events, Events]]:
    async with open_page(demo) as page:
        return await asyncio.gather(*(talk(page, side, first, then, stop) for side in ("plain", "stoppable")))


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
    (plain, forgot, _), (kept, slower, _) = await both(demo, "Plan me a weekend.", "Keep Saturday.")

    assert kinds(plain) == ["user"]  # what it had written is gone
    assert text_of(forgot) == demo.FORGOT

    assert kinds(kept) == ["user", "text"]
    assert kept[1]["text"].startswith(start)
    assert text_of(slower) == demo.SLOWER


async def test_stopping_while_tools_work():
    demo = load()
    (_, refused, lost), (kept, answer, _) = await both(demo, "Email Ana and Sam.", "Who got it?")

    assert kinds(refused) == ["error"]
    assert "result" not in kinds(lost)  # also the one for Ana, which had been sent

    ana, sam = (event for event in kept if event["type"] == "result")
    assert (ana["text"], ana["stopped"]) == ("Sent", False)
    assert sam["stopped"]
    assert text_of(answer) == demo.WHO_GOT_IT


async def test_writing_instead_of_approving():
    demo = load()
    (plain, refused, _), (kept, answer, end) = await both(demo, "Book Saturday.", "Make it Friday.", stop=False)

    assert kinds(plain) == kinds(kept) == ["user", "text", "call", "waiting"]
    assert kinds(refused) == ["error"]
    assert "error" not in kinds(answer)
    assert kinds(end) == ["user", "text", "call", "result", "user", "text", "call", "waiting"]

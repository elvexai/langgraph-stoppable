# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright"]
# ///
"""Takes the pictures of the demo, which has to be running: `uv run pictures.py`. It needs Chrome."""

import argparse
import asyncio
from pathlib import Path

from playwright.async_api import Browser, Locator, async_playwright

# For each example: what to wait for before the next message, whether to stop then, and the next message
EXAMPLES = {
    "writing": (".text:has-text('surf')", True, "Too much! Keep Saturday, but make Sunday slower."),
    "tools": (".call.done", True, "Wrong dates! What's booked?"),
    "approval": (".call.waiting", False, "Actually, make it Friday."),
}
MARGIN = 14


async def take(browser: Browser, url: str, name: str, out: Path) -> None:
    wait_for, stop, then = EXAMPLES[name]
    width = 1000 if name == "approval" else 1230  # two or three columns
    page = await browser.new_page(viewport={"width": width, "height": 1400}, device_scale_factor=2)
    await page.goto(f"{url}?example={name}")
    button = page.locator("form button")
    ready: Locator = button.filter(has_text="Send")

    await button.click()
    for side in await page.locator("section:visible").all():
        await side.locator(wait_for).first.wait_for()
    if stop:
        await button.click()
    await ready.wait_for()
    await page.locator("input").fill(then)
    await button.click()
    await ready.wait_for()
    await page.wait_for_timeout(1000)  # text that is lost fades

    # Only as high as the longer chat
    empty = await page.evaluate("""() => Math.min(...[...document.querySelectorAll("section:not([hidden]) .chat")].map(
        (chat) => chat.getBoundingClientRect().bottom - chat.lastElementChild.getBoundingClientRect().bottom))""")
    await page.set_viewport_size({"width": width, "height": round(1400 - empty + 18)})
    box = await page.locator("main").bounding_box()
    assert box
    clip = {"x": box["x"] - MARGIN, "y": box["y"] - MARGIN}
    clip |= {"width": box["width"] + 2 * MARGIN, "height": box["height"] + 2 * MARGIN}
    await page.locator("nav").evaluate("nav => nav.style.visibility = 'hidden'")
    await page.locator("form").evaluate("form => form.style.visibility = 'hidden'")
    await page.screenshot(path=out / f"{name}.png", clip=clip)
    await page.close()


async def main(url: str, out: Path) -> None:
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel="chrome")
        await asyncio.gather(*(take(browser, url, name, out) for name in EXAMPLES))
        await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8765")
    parser.add_argument("--out", type=Path, default=Path(__file__).parents[1] / "docs/static/examples")
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(main(arguments.url, arguments.out))

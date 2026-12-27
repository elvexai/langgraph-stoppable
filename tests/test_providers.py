"""Real provider adapters in a real agent. A local server streams to them, and the agent is stopped after every single
event. Then the next message is sent, and the request that arrives must follow the provider's rules."""

import asyncio
import collections
import json

import pytest
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

import providers
from fakes import problem
from langgraph_stoppable import Stop, mark_of
from langgraph_stoppable.middleware import StoppableMiddleware


class Server:
    """Sends one script after another, `budget` events in all. Then it goes quiet, with the line still open."""

    async def __aenter__(self):
        self.reset([], 0)
        self.server = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *_):
        self.server.close()

    def reset(self, scripts, budget):
        self.scripts, self.budget, self.requests, self.dry = list(scripts), budget, [], asyncio.Event()

    async def handle(self, reader, writer):
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
            size = next(int(x.split(":")[1]) for x in head.split("\r\n") if x.startswith("content-length"))
            self.requests.append(json.loads(await reader.readexactly(size)))
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
            for e in self.scripts.pop(0):
                if self.budget <= 0:
                    self.dry.set()
                    await reader.read()
                    return
                self.budget -= 1
                writer.write(b"%x\r\n%s\r\n" % (len(e.encode()), e.encode()))
                await writer.drain()
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()


def anthropic(url, **options):
    from langchain_anthropic import ChatAnthropic

    options |= {"api_key": "x", "base_url": url, "max_tokens": 5000, "max_retries": 0}
    return ChatAnthropic(model="claude-opus-5-6", **options)


def openai(url, **options):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model="gpt-5", api_key="x", base_url=url + "/v1", max_retries=0, **options)


def gemini(url):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model="gemini-3-pro-preview", google_api_key="x", base_url=url, max_retries=1)


ENCRYPTED = {"use_responses_api": True, "store": False, "include": ["reasoning.encrypted_content"]}
CASES = {
    "anthropic": (lambda u: anthropic(u, thinking={"type": "adaptive"}), providers.anthropic, "anthropic"),
    "anthropic v1": (lambda u: anthropic(u, output_version="v1"), providers.anthropic, "anthropic"),
    "responses": (lambda u: openai(u, use_responses_api=True), providers.responses(False), "responses"),
    "responses, not stored": (lambda u: openai(u, **ENCRYPTED), providers.responses(True), "responses"),
    "responses v1": (
        lambda u: openai(u, use_responses_api=True, output_version="v1"),
        providers.responses(True),
        "responses",
    ),
    "completions": (lambda u: openai(u, use_responses_api=False), providers.completions, "completions"),
    "gemini": (gemini, providers.gemini, "gemini"),
}
IDS = ("msg", "rs", "resp")


@pytest.mark.parametrize("case", CASES)
async def test_the_next_request_is_valid(case):
    make, script, kind = CASES[case]
    first, second, third = list(script(1, ["look", "delete"])), list(script(2, [])), list(script(3, []))
    hang, started = [False], []

    @tool
    async def look(path: str) -> str:
        "look"
        return "found it"

    @tool
    async def delete(path: str) -> str:
        "delete"
        started.append(path)
        await asyncio.sleep(60 if hang[0] else 0)
        return "deleted"

    def agent(url):
        saver = InMemorySaver()
        return create_agent(make(url), [look, delete], middleware=[StoppableMiddleware(saver)], checkpointer=saver)

    async def send(graph, text, stop):
        """`ainvoke` wouldn't stream the model."""
        async for _ in graph.astream({"messages": [HumanMessage(text)]}, config, control=stop, stream_mode="messages"):
            pass
        return (await graph.aget_state(config)).values["messages"]

    config = {"configurable": {"thread_id": "1"}}
    wrong, whole = collections.defaultdict(list), set()
    others = providers.adapters()

    def elsewhere(messages, unfinished=()):  # the same conversation, continued with another provider
        for name, build in others.items():
            try:
                found = providers.faults(name, build([m.model_copy(deep=True) for m in messages]), unfinished)
            except Exception as e:
                found = [f"{type(e).__name__}: {e}"[:80]]
            yield from ((name, f) for f in found)

    async with Server() as server:
        graph = agent(server.url)  # without a stop first: what another provider refuses there is not about stopping
        server.reset([first, second], 999)
        done = await send(graph, "go", Stop())
        whole = set(elsewhere([*done, HumanMessage("and?")]))

        points = [*range(len(first)), "in the tool", *range(len(first), len(first) + len(second))]
        for point in points:
            hang[0] = point == "in the tool"
            started.clear()
            graph, stop = agent(server.url), Stop()
            server.reset([first, second], len(first) if hang[0] else point)
            run = asyncio.create_task(send(graph, "go", stop))
            async with asyncio.timeout(10):
                if hang[0]:
                    while not started:  # noqa: ASYNC110
                        await asyncio.sleep(0.002)
                else:
                    await server.dry.wait()
                await asyncio.sleep(0.02)
                stop.stop()
                messages = await run
            assert mark_of(messages[-1]) == "note"
            assert not (p := problem(messages)) or (kind == "gemini" and "signature" in p), (point, p)

            n = 1 if hang[0] or point < len(first) else 2
            unfinished = [] if hang[0] else [f"{p}_{n}" for p in IDS] + [f"chatcmpl-{n}", f"r{n}"]
            if n == 1 and not hang[0]:
                unfinished += [f"{p}_{t}" for p in ("fc", "call", "toolu") for t in ("look", "delete")]
            server.reset([third], 999)
            await send(graph, "and?", Stop())
            [request] = server.requests
            if kind == "gemini":
                sent = others["gemini"]([*messages, HumanMessage("and?")])
            else:
                sent = request.get("messages") or request["input"]
            for fault in providers.faults(kind, sent, unfinished):
                wrong[case, fault].append(point)
            for name, fault in set(elsewhere([*messages, HumanMessage("and?")], unfinished)) - whole:
                wrong[name, fault].append(point)
            if n == 2 and kind == "anthropic":
                assert "SIG1" in json.dumps(request), "finished reasoning must stay"
    assert not wrong

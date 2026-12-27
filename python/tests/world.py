"""Agents and graphs to stop, and tools that write down what they really did."""

import asyncio
import functools
import itertools
import random
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field

from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Send, interrupt

from fakes import Scripted, ai, tc
from langgraph_stoppable import areply, atool_call, reply, stopped, tool_call
from langgraph_stoppable.middleware import StoppableMiddleware, deepagents_middleware

SHAPES = {
    "agent": "create_agent",
    "neighbors": "with a middleware that uses every hook",
    "deep": "deepagents",
    "asks": "tools that ask",
    "twice": "tools that interrupt twice, and do something in between",
    "approval": "LangChain's approval middleware",
    "helpers": "subagents called by tools. They ask too",
    "stoppable helpers": "the same, and they have the middleware as well",
    "own toolnode": "own graph, all calls in one task. Resuming it is refused",
    "own send": "own graph, one task per call",
    "own subgraph": "own graph as a node of another one",
}
ASKING = {"asks", "twice", "approval", "helpers", "stoppable helpers", "own toolnode", "own send", "own subgraph"}


@dataclass
class World:
    shape: str
    rnd: random.Random
    sync: bool = False
    did: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    allowed: set[str] = field(default_factory=set)  # what a person said yes to
    plans: dict[str, list[list[str]]] = field(default_factory=dict)
    replies: Iterator[int] = field(default_factory=itertools.count)
    once: tuple[str, ...] = ()  # tools that must never run twice

    def __post_init__(self) -> None:
        if self.rnd.random() < 0.5:
            self.once = ("change", "thread", "pay")

    def plan(self, turn: str, calm: bool = False) -> None:
        """The tools of each reply in this turn. Always several at once in the first."""
        kinds = ["quick", "change", "stubborn", "thread", "polite", "change"]
        if not calm:  # calm: nothing that asks or fails, so that the conversation can end
            kinds += ["pay", "pay"] if self.shape in ASKING else ["shaky"]
        many = self.rnd.choices(kinds, k=self.rnd.randint(3, 8))
        self.plans[turn] = [many, self.rnd.choices(kinds, k=self.rnd.randint(1, 2))]

    def follow(self, messages):
        """The next reply follows from the conversation, so any worker can go on where another one was."""
        start = max(i for i, m in enumerate(messages) if m.type == "human" and m.text.startswith("Q"))
        turn = messages[start].text[1:]
        done = sum(m.type == "ai" and bool(m.tool_calls) for m in messages[start:])
        if done < len(self.plans[turn]):
            again = next(self.replies)  # another number if the model is asked again, because it then wants a new call
            calls = [tc(kind, n=f"{turn}/{done}{i}-{again}{kind}") for i, kind in enumerate(self.plans[turn][done])]
            return ai(f"R{turn} says {done} and looks", *calls)
        return ai(f"R{turn} is all there is")

    @functools.cached_property
    def tools(self):
        """The same ones for each worker, because making them takes longer than using them."""
        return self.sync_tools() if self.sync else self.async_tools()

    def in_threads(self):
        """Sync tools that async graphs can use too."""
        did = self.did

        @tool
        def thread(n: str) -> str:
            "Blocks a thread"
            time.sleep(0.001)
            did[n].append("start")
            time.sleep(0.001)
            did[n].append("done")
            return f"did {n}"

        @tool
        def polite(n: str) -> str:
            "Ends early after a stop, and says so"
            did[n].append("start")
            early = any(stopped(wait=0.001) for _ in range(3))
            did[n].append("done")
            return f"did {'some of ' if early else ''}{n}"

        return [thread, polite]

    def sync_tools(self):
        did, rnd = self.did, self.rnd

        def pause():
            time.sleep(rnd.random() * 0.003)

        @tool
        def quick(n: str) -> str:
            "Instant"
            did[n] += ["start", "done"]
            return f"did {n}"

        @tool
        def change(n: str) -> str:
            "Slow"
            pause()
            did[n].append("start")
            pause()
            did[n].append("done")
            return f"did {n}"

        @tool
        def shaky(n: str) -> str:
            "Often fails by itself"
            pause()
            did[n].append("start")
            pause()
            if rnd.random() < 0.3:
                raise ValueError("a tool broke")
            did[n].append("done")
            return f"did {n}"

        @tool
        def stubborn(n: str) -> str:
            "Several slow steps"
            for _ in range(3):
                pause()
            return change.invoke({"n": n})

        def asks(n: str) -> str:
            pause()
            if self.shape == "twice":
                if interrupt({"n": n, "first": True}) != "yes":
                    return f"refused {n}"
                did[n].append("hold")
            if self.shape != "approval" and interrupt({"n": n}) != "yes":
                return f"refused {n}"
            did[n].append("start")
            pause()
            did[n].append("done")
            return f"did {n}"

        def helper(n: str) -> str:
            return self.said(n, self.inner(n, asks).invoke({"messages": [HumanMessage("go")]}))

        pay = tool("pay", description="Needs a yes")(helper if "helpers" in self.shape else asks)
        return [quick, change, shaky, stubborn, pay, *self.in_threads()]

    def inner(self, n, asks):
        def follow(messages):
            return ai("INNER done") if messages[-1].type == "tool" else ai("INNER asks", tc("inner_pay", n=n))

        middleware = [StoppableMiddleware()] if self.shape == "stoppable helpers" else []
        return create_agent(Scripted(follow=follow), [tool("inner_pay", description="p")(asks)], middleware=middleware)

    def said(self, n, result):
        return next((m.text for m in result["messages"] if m.type == "tool"), f"nothing for {n}")

    def async_tools(self):
        did, rnd = self.did, self.rnd

        async def pause():
            await asyncio.sleep(rnd.random() * 0.003)

        @tool
        async def quick(n: str) -> str:
            "Instant"
            did[n] += ["start", "done"]
            return f"did {n}"

        @tool
        async def change(n: str) -> str:
            "Slow"
            await pause()
            did[n].append("start")
            await pause()
            did[n].append("done")
            return f"did {n}"

        @tool
        async def shaky(n: str) -> str:
            "Often fails by itself"
            await pause()
            did[n].append("start")
            await pause()
            if rnd.random() < 0.3:
                raise ValueError("a tool broke")
            did[n].append("done")
            return f"did {n}"

        @tool
        async def stubborn(n: str) -> str:
            "Ignores being cancelled"
            work = asyncio.create_task(change.ainvoke({"n": n}))
            while not work.done():
                try:
                    await asyncio.shield(work)
                except asyncio.CancelledError:
                    pass
            return work.result()

        async def asks(n: str) -> str:
            await pause()
            if self.shape == "twice":
                if interrupt({"n": n, "first": True}) != "yes":
                    return f"refused {n}"
                did[n].append("hold")
            if self.shape != "approval" and interrupt({"n": n}) != "yes":
                return f"refused {n}"
            did[n].append("start")
            await pause()
            did[n].append("done")
            return f"did {n}"

        async def helper(n: str) -> str:
            return self.said(n, await self.inner(n, asks).ainvoke({"messages": [HumanMessage("go")]}))

        pay = tool("pay", description="Needs a yes")(helper if "helpers" in self.shape else asks)
        return [quick, change, shaky, stubborn, pay, *self.in_threads()]

    def build(self, saver, timeout: float):
        model, tools = Scripted(follow=self.follow, seen=[]), self.tools
        ours = [StoppableMiddleware(saver, stop_timeout=timeout, never_rerun=self.once)]
        if self.shape == "neighbors":
            ours = [Neighbor(), *ours]
        if self.shape == "approval":
            ours = [HumanInTheLoopMiddleware(interrupt_on={"pay": True}), *ours]
        if self.shape == "deep":
            ours = deepagents_middleware(saver, stop_timeout=timeout, never_rerun=self.once)
            return model, create_deep_agent(model, tools=tools, middleware=ours, checkpointer=saver)
        if not self.shape.startswith("own"):
            return model, create_agent(model, tools, middleware=ours, checkpointer=saver)
        return model, own_graph(self.shape, model, tools, saver, timeout, sync=self.sync, once=self.once)


def own_graph(shape, model, tools, saver, timeout, sync=False, once=()):
    async def llm(state):
        return {"messages": await areply(model.ainvoke, state["messages"], saver=saver, stop_timeout=timeout)}

    def sync_llm(state):
        return {"messages": reply(model.invoke, state["messages"], saver=saver)}

    def one_task_each(state):
        return [Send("tools", [c]) for c in getattr(state["messages"][-1], "tool_calls", [])] or END

    graph = StateGraph(MessagesState)
    graph.add_node("llm", sync_llm if sync else llm)
    wrap = functools.partial(tool_call, stop_timeout=timeout, never_rerun=once)
    awrap = functools.partial(atool_call, stop_timeout=timeout, never_rerun=once)
    graph.add_node("tools", ToolNode(tools, wrap_tool_call=wrap, awrap_tool_call=awrap))
    graph.add_edge(START, "llm")
    graph.add_edge("tools", "llm")
    if shape == "own toolnode":
        graph.add_conditional_edges("llm", tools_condition)
    else:
        graph.add_conditional_edges("llm", one_task_each, ["tools", END])
    if shape != "own subgraph":
        return graph.compile(checkpointer=saver)

    def after(state):
        return {}

    parent = StateGraph(MessagesState)
    parent.add_node("agent", graph.compile())
    parent.add_node("after", after)
    parent.add_edge(START, "agent")
    parent.add_edge("agent", "after")
    return parent.compile(checkpointer=saver)


class Neighbor(AgentMiddleware):
    async def abefore_agent(self, state, runtime):
        await asyncio.sleep(0)

    async def abefore_model(self, state, runtime):
        await asyncio.sleep(0)

    async def aafter_model(self, state, runtime):
        await asyncio.sleep(0)

    async def aafter_agent(self, state, runtime):
        await asyncio.sleep(0)

    async def awrap_model_call(self, request, handler):
        return await handler(request)

    async def awrap_tool_call(self, request, handler):
        return await handler(request)

    def before_agent(self, state, runtime):
        time.sleep(0)

    def before_model(self, state, runtime):
        time.sleep(0)

    def after_model(self, state, runtime):
        time.sleep(0)

    def after_agent(self, state, runtime):
        time.sleep(0)

    def wrap_model_call(self, request, handler):
        return handler(request)

    def wrap_tool_call(self, request, handler):
        return handler(request)

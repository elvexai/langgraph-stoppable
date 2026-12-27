"""One server, as a process of its own. Each line that it reads is work: `["<database>", "<thread>", "<what>"]`"""

import asyncio
import json
import os
import sys
import time

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

import langgraph_stoppable._shared as shared
from fakes import Scripted, ai, tc
from langgraph_stoppable import Stop, ThreadBusy, acarry_on, astop, stopped
from langgraph_stoppable.middleware import StoppableMiddleware

shared.BEAT, shared.DEAD = 0.3, 1.5  # so that nobody waits long for a dead one
WORDS = " ".join(f"word{i}" for i in range(2000))


def say(*what):
    print(*what, flush=True)


@tool
async def slow_tool() -> str:
    """Works for a long time."""
    say("tool", os.getpid())
    await asyncio.sleep(60)
    return "done"


@tool
def blocking_tool() -> str:
    """Works for a long time in a thread, and looks for a stop."""
    say("tool", os.getpid())
    return "stopped early" if stopped(wait=60) else "done"


def open_saver(database: str):
    if database.endswith(".db"):
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        return AsyncSqliteSaver.from_conn_string(database)
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    return AsyncPostgresSaver.from_conn_string(database)


def make(saver, turns):
    model = Scripted(turns=turns, seen=[], delay=0.005)
    return create_agent(model, [slow_tool, blocking_tool], middleware=[StoppableMiddleware(saver)], checkpointer=saver)


async def main(database: str, thread: str, what: str) -> None:
    config = {"configurable": {"thread_id": thread}}
    async with open_saver(database) as saver:
        if what == "stop":
            graph = make(saver, [])
            say("stopped", await astop(graph, config))
            return
        first = {"text": ai(WORDS), "carry": ai("carried on")}.get(what) or ai("let me see", tc(what))
        graph = make(saver, [first, ai("all done")])
        input = await acarry_on(graph, config) if what == "carry" else {"messages": [HumanMessage(what)]}
        begun = False
        try:
            async for _ in graph.astream(input, config, control=Stop(), stream_mode="messages"):
                if not begun:
                    begun = True
                    say("text")
        except ThreadBusy:
            say("busy")
            return
        say("ended", time.time())


if __name__ == "__main__":
    for line in sys.stdin:  # until the tests are gone
        asyncio.run(main(*json.loads(line)))
        say("over")

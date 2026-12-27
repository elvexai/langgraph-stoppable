"""Whole conversations with everything at random: parallel tools, decisions, old decisions, stops and dying workers.

A failure prints the seed and what happened. STOPPABLE_CONVERSATIONS=2000 makes it a long run.
"""

import asyncio
import collections
import contextlib
import contextvars
import itertools
import os
import random
import re
import sys
import threading
import traceback
import uuid

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage

from fakes import problem, show
from langgraph_stoppable import (
    NotWaiting,
    SharedTask,
    Stop,
    acarry_on,
    aopen_interrupts,
    aresume,
    astop,
    carry_on,
    open_interrupts,
    resume,
)
from langgraph_stoppable import _shared as shared
from langgraph_stoppable import stop as stop_thread
from savers import KINDS, Worker, delays, open_saver, open_sync_saver
from world import ASKING, SHAPES, World

CONVERSATIONS = int(os.environ.get("STOPPABLE_CONVERSATIONS", "5"))
SEED = int(os.environ.get("STOPPABLE_SEED", "1"))
AT_ONCE = {"async": 6, "sync": 3}  # they mostly wait, so one process can play several
LONGEST = 0.1  # seconds until a sync run is stopped, at most
BROKEN = "a tool broke"
LATE = bool(os.environ.get("STOPPABLE_LATE_SAVES"))  # a dead worker's last save may land after the next one started


@pytest.fixture(autouse=True)
def even_sooner(other_servers, monkeypatch):
    monkeypatch.setattr(shared, "BEAT", 0.02)
    monkeypatch.setattr(shared, "DEAD", 0.06)


class Ears(BaseCallbackHandler):
    """What people saw on the screen."""

    run_inline = True

    def __init__(self):
        self.said = {}

    def on_llm_new_token(self, token, *, chunk=None, run_id, **kwargs):
        self.said[run_id] = self.said.get(run_id, "") + chunk.message.text


class Bell:
    """Rings at the n-th step that the event loop makes for its conversation. So a stop can come at any moment."""

    mine = contextvars.ContextVar("mine", default=None)

    def __init__(self):
        self.at = None
        self.count = 0
        self.mine.set(self)

    @classmethod
    def hang_up(cls):
        loop = asyncio.get_running_loop()
        real = loop.call_soon

        def call_soon(callback, *args, context=None):
            if bell := cls.mine.get() if context is None else context.get(cls.mine):
                bell.count += 1
                if bell.count == bell.at:
                    real(bell.rung.set)
            return real(callback, *args, context=context)

        loop.call_soon = call_soon

    def set(self, at):
        self.rung, self.at, self.count = asyncio.Event(), at, 0


class Conversation:
    sync = False
    shallow = False

    def __init__(self, shape, inner, rnd, bell, crashes, stats):
        self.shape, self.inner, self.rnd, self.bell, self.crashes, self.stats = shape, inner, rnd, bell, crashes, stats
        self.world = World(shape, rnd, self.sync)
        self.id = uuid.uuid4().hex[:6]
        self.config = {"configurable": {"thread_id": self.id}}
        self.users, self.shown, self.seen, self.trace, self.old = [], [], [], [], []

    async def state(self, graph):
        return await graph.aget_state(self.config)

    async def open_interrupts(self, graph):
        return await aopen_interrupts(graph, self.config)

    async def save(self, graph, given):
        return await aresume(graph, given, self.config)

    async def carry_on(self, graph):
        return await acarry_on(graph, self.config)

    def options(self):
        rnd = self.rnd
        durability = ["sync", "async", "exit"]
        if self.sync and self.shape == "deep":
            durability.remove("exit")  # LangGraph can lose finished results then. The production guide has it
        if self.shallow:
            durability.remove("async")  # LangGraph can lose interrupts then. The limitations have it
        return {
            "stream_mode": rnd.choice(["messages", "updates", ["values", "messages"]]),
            "durability": "sync" if self.crashes else rnd.choice(durability),
            "subgraphs": rnd.random() < 0.5,
        }

    async def run(self, graph, model, worker, input, *, last):
        self.run_id = self.rnd.choice([None, uuid.uuid4().hex])
        stop, ears = Stop(check_every=0.002, run_id=self.run_id), Ears()
        options = self.options()
        killed, error = await self.use(graph, worker, input, stop, ears, options, last)
        self.seen += model.seen
        if killed:
            return
        self.shown += [t.strip() for t in ears.said.values() if t.strip() and "INNER" not in t]
        if error:
            assert BROKEN in str(error), "".join(traceback.format_exception(error)[-12:])
            self.trace.append("  a tool broke")
            self.stats["broken by a tool"] += 1
        elif stop.stopped:
            state = await self.state(graph)
            messages = state.values["messages"] if state.values else []
            if state.interrupts:
                self.stats["asked just before the stop"] += 1
            elif messages:
                assert not state.tasks, "unfinished after a stop"
                assert not (p := self.problem(messages)), f"right after the stop: {p}"
                too_late = messages[-1].text.endswith("all there is")
                assert too_late or "stopped you" in messages[-1].text, "no note"

    async def use(self, graph, worker, input, stop, ears, options, last):
        rnd = self.rnd

        async def use():
            async for _ in graph.astream(input, {**self.config, "callbacks": [ears]}, control=stop, **options):
                pass

        self.bell.set(None if last else rnd.randint(1, rnd.choice([450, 2500])))
        task = asyncio.create_task(use())
        ring = asyncio.create_task(self.bell.rung.wait())
        await asyncio.wait([task, ring], return_when=asyncio.FIRST_COMPLETED)
        ring.cancel()
        killed = False
        if not task.done():
            killed = self.crashes and rnd.random() < 0.6
            self.trace.append(f"  {'killed' if killed else 'stopped'} at {self.bell.at} {options}")
            self.stats["killed" if killed else "stopped"] += 1
            if killed:
                worker.dead = True
                task.cancel()
            elif rnd.random() < 0.5:
                self.clicked(await astop(graph, self.config, run_id=self.run_id), stop)
            else:
                stop.stop()
            await asyncio.wait([task])
        if not LATE:
            await worker.landed()
        return killed, None if task.cancelled() else task.exception()

    def clicked(self, worked, stop):
        if worked:
            self.stats["stopped through the checkpointer"] += 1
        elif self.run_id:
            self.stats["stopped by its run_id, between two calls or before the first"] += 1
        else:
            stop.stop()

    def problem(self, messages):
        return problem(messages, ordered=self.shape != "approval")

    async def play(self):
        rnd = self.rnd
        for step in range(40):
            last = step > 6
            worker = Worker(self.inner)
            model, graph = self.world.build(worker, rnd.choice([5, 0.002]))
            open_ = await self.open_interrupts(graph)
            state = await self.state(graph)
            lost = self.crashes and await self.carry_on(graph)
            if lost and (last or rnd.random() < 0.7):  # a decision, and maybe other interrupts are still open
                self.trace.append("carries on with a decision")
                self.stats["carried on"] += 1
                await self.run(graph, model, worker, lost, last=last)
                continue
            if open_ and (last or self.shape == "own subgraph" or rnd.random() < 0.75):
                if await self.resume(graph, model, worker, open_, last=last):
                    continue
            elif not open_ and state.tasks and self.crashes and rnd.random() < 0.5:
                self.trace.append("carries on")
                self.stats["carried on"] += 1
                await self.run(graph, model, worker, await self.carry_on(graph), last=last)
                continue
            elif last and self.users and not state.tasks:
                break
            if len(self.users) > 9:
                raise AssertionError("never ends")
            turn = f"{self.id}.{len(self.users)}"
            self.world.plan(turn, calm=last)
            self.trace.append(f"Q{turn}{f' while {len(open_)} wait' if open_ else ''}")
            self.stats["messages instead of resuming"] += bool(open_)
            self.users.append("Q" + turn)
            await self.run(graph, model, worker, {"messages": [HumanMessage("Q" + turn, id=turn)]}, last=last)
        await asyncio.sleep(0.05 if self.sync else 0.01)  # tools that were left behind
        await self.check(graph)

    async def resume(self, graph, model, worker, open_, *, last):
        rnd, some = self.rnd, list(open_)
        if len(some) > 1 and rnd.random() < 0.5:
            some = rnd.sample(some, rnd.randint(1, len(some) - 1))
            self.stats["resumed some"] += 1
        yes = set()
        given = {q.id: self.decide(q.value, yes) for q in some}
        self.trace.append(f"resumes {len(some)} of {len(open_)}: {sorted(yes)}")
        try:
            command = await self.save(graph, given)
        except SharedTask:
            assert self.shape == "own toolnode"
            self.stats["refused, shared task"] += 1
            return False
        self.world.allowed |= yes
        with pytest.raises(NotWaiting):  # a double click
            await self.save(graph, given)
        await self.run(graph, model, worker, command, last=last)
        self.stats["resumed"] += 1
        return True

    def decide(self, value, yes):
        if "action_requests" not in value:
            ok = self.rnd.random() < 0.7
            if ok:
                yes.add(value["n"] + (" first" if value.get("first") else ""))
            return "yes" if ok else "no"
        decisions = []
        for action in value["action_requests"]:
            n = action["args"]["n"]
            if self.rnd.random() < 0.7:
                yes.add(n)
                decisions.append({"type": "approve"})
            else:
                decisions.append({"type": "reject", "message": f"refused {n}"})
        return {"decisions": decisions}

    async def check(self, graph):
        state = await self.state(graph)
        messages = self.final = state.values["messages"]
        for request in [*self.seen, messages]:
            assert not (p := self.problem(request)), p
        assert not state.tasks, "unfinished at the end"

        def read(ms):
            return [(m.type, m.id, m.text, getattr(m, "tool_call_id", None)) for m in ms if m.type != "system"]

        for before, after in itertools.pairwise([*self.seen, messages]):
            for old, new in itertools.zip_longest(read(before), read(after)[: len(read(before))]):
                assert old == new, f"changed what a model had read: {old} is now {new}"

        users = [m.text for m in messages if m.type == "human" and m.text.startswith("Q")]
        assert users == ([u for u in self.users if u in users] if self.crashes else self.users), "user messages"
        texts = [m.text.strip() for m in messages if m.type == "ai"]
        assert len(texts) == len(set(texts)), "the same text twice"
        missing = [t for t in self.shown if t not in texts]
        assert not missing, f"people saw {missing}, and the model doesn't know"
        assert not any("INNER" in t for t in texts), "a subagent's words"

        ids = {c["args"]["n"]: c["id"] for m in messages if m.type == "ai" for c in m.tool_calls}
        results = {m.tool_call_id: m.text for m in messages if m.type == "tool"}
        for n, events in self.world.did.items():
            if "start" in events and n.endswith("pay"):
                assert n in self.world.allowed, f"paid without a yes: {n}"
            if "hold" in events:
                assert n + " first" in self.world.allowed, f"held without a yes: {n}"
            assert n in ids, f"the model doesn't know about {n}"
            if "start" in events:
                assert re.match("did|Stopped before", results[ids[n]]), f"{n} happened, but reads: {results[ids[n]]}"
        for n, id in ids.items():
            text = results[id]
            if text.startswith("did"):
                assert "done" in self.world.did[n], f"{n} didn't happen, but reads: {text}"
            self.stats["real results" if text.startswith(("did", "refused")) else "stand-ins"] += 1


class SyncConversation(Conversation):
    """With a sync graph, in a thread. There a stop comes after a random time, and threads take turns very often."""

    sync = True

    async def state(self, graph):
        return graph.get_state(self.config)

    async def open_interrupts(self, graph):
        return open_interrupts(graph, self.config)

    async def save(self, graph, given):
        return resume(graph, given, self.config)

    async def carry_on(self, graph):
        return carry_on(graph, self.config)

    async def use(self, graph, worker, input, stop, ears, options, last):
        errors, over = [], threading.Event()

        def use():
            try:
                for _ in graph.stream(input, {**self.config, "callbacks": [ears]}, control=stop, **options):
                    pass
            except Exception as e:
                errors.append(e)
            finally:
                over.set()

        at = None if last else self.rnd.random() ** 2 * LONGEST
        threading.Thread(target=use, daemon=True).start()
        killed = False
        if not over.wait(at):
            killed = self.crashes and self.rnd.random() < 0.6
            self.trace.append(f"  {'killed' if killed else 'stopped'} after {at} {options}")
            self.stats["killed" if killed else "stopped"] += 1
            if killed:
                worker.dead = True
            elif self.rnd.random() < 0.5:
                self.clicked(stop_thread(graph, self.config, run_id=self.run_id), stop)
            else:
                stop.stop()
            assert over.wait(20), "hangs"
        return killed, errors[0] if errors else None


@contextlib.asynccontextmanager
async def world_for(sync, saver):
    if not sync:
        Bell.hang_up()
        async with open_saver(saver) as inner:
            yield Conversation, inner
        return
    before = sys.getswitchinterval()
    sys.setswitchinterval(0.00005)
    try:
        with open_sync_saver(saver) as inner:
            yield SyncConversation, inner
    finally:
        sys.setswitchinterval(before)


def expected_of(shape, crashes):
    resumed = ["resumed"] if shape in ASKING and shape != "own toolnode" else []
    return ["stopped", *(["killed", "carried on"] if crashes else []), *resumed]


async def play_many(shape, saver, seed, crashes, sync):
    delays.seed(seed)
    stats, failures, numbers = collections.Counter(), [], itertools.count()

    async def play(kind, inner):
        for i in numbers:
            # Some more if none was resumed yet, for example. Else the test wouldn't test that
            enough = i >= CONVERSATIONS and all(stats[what] for what in expected_of(shape, crashes))
            if enough or i >= max(100, CONVERSATIONS):
                return
            conversation = kind(shape, inner, random.Random(f"{seed}.{i}"), Bell(), crashes, stats)
            conversation.shallow = "shallow" in saver
            try:
                await conversation.play()
            except Exception as e:
                history = show(getattr(conversation, "final", []))
                failures.append("\n".join([f"#{i} {type(e).__name__}: {e}"[:4000], *conversation.trace, history]))

    async with world_for(sync, saver) as (kind, inner):
        if sync:
            await asyncio.gather(*(asyncio.to_thread(asyncio.run, play(kind, inner)) for _ in range(AT_ONCE["sync"])))
        else:
            await asyncio.gather(*(play(kind, inner) for _ in range(AT_ONCE["async"])))
    return stats, failures


@pytest.mark.parametrize("crashes", [False, True], ids=["stops", "crashes"])
@pytest.mark.parametrize("saver", KINDS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
def test_conversations(sync, shape, saver, crashes, record_property):
    if shape == "deep" and "shallow" in saver:
        pytest.skip("deepagents needs the older checkpoints. Without them, it loses all messages, also without us")
    if crashes and shape == "own subgraph":
        pytest.skip("LangGraph gives a subgraph's messages to the parent only at the end, so a crash loses them")
    stats, failures = asyncio.run(play_many(shape, saver, SEED, crashes, sync))
    name = f"{'sync' if sync else 'async'} {shape}, {saver}"
    print(f"{name}: {CONVERSATIONS} conversations, seed {SEED}, {dict(sorted(stats.items()))}")
    record_property("stats", dict(stats))
    assert not failures, f"{len(failures)} of {CONVERSATIONS} failed, seed {SEED}. First:\n" + "\n\n".join(failures[:2])
    assert not [what for what in expected_of(shape, crashes) if not stats[what]], "the test didn't test this"

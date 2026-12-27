"""Whole conversations with everything at random: parallel tools, decisions, old decisions, stops, planned shutdowns and
dying workers. Each run has settings of its own, also in the same thread.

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
from langgraph.errors import GraphDrained

from fakes import problem, show
from langgraph_stoppable import (
    NotWaiting,
    SharedTask,
    Stop,
    _resume,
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

SAVED_END = contextvars.ContextVar("SAVED_END", default=False)  # whether `stop` saw the end in what was saved
_has_ended = _resume._has_ended


async def has_ended(*args):
    SAVED_END.set(await _has_ended(*args))
    return SAVED_END.get()


CONVERSATIONS = int(os.environ.get("STOPPABLE_CONVERSATIONS", "5"))
SEED = int(os.environ.get("STOPPABLE_SEED", "1"))
ONE_SAVER = os.environ.get("STOPPABLE_SAVERS") == "one"  # CI does this for pull requests, because all of them take long
AT_ONCE = {"async": 6, "sync": 3}  # they mostly wait, so one process can play several
BROKEN = "a tool broke"
LATE = bool(os.environ.get("STOPPABLE_LATE_SAVES"))  # a dead worker's last save may land after the next one started


@pytest.fixture(autouse=True)
def even_sooner(other_servers, monkeypatch):
    monkeypatch.setattr(shared, "BEAT", 0.02)
    monkeypatch.setattr(shared, "DEAD", 0.06)
    monkeypatch.setattr(_resume, "_POLL", 0.002)
    monkeypatch.setattr(_resume, "_has_ended", has_ended)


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


class Pace:
    """When to stop sync runs, so that about two of three are stopped, however fast the computer is.

    With a fixed time, a slow computer stopped nearly every run before it could ask for approval.
    """

    def __init__(self):
        self.longest = 0.1  # seconds

    def learn(self, stopped):
        self.longest *= 1.1 if stopped else 1 / 1.2


class Conversation:
    sync = False
    shallow = False

    def __init__(self, shape, inner, rnd, bell, pace, crashes, stats):
        self.pace = pace
        self.shape, self.inner, self.rnd, self.bell, self.crashes, self.stats = shape, inner, rnd, bell, crashes, stats
        self.world = World(shape, rnd, self.sync)
        self.id = uuid.uuid4().hex[:6]
        self.config = {"configurable": {"thread_id": self.id}}
        self.users, self.shown, self.seen, self.unsaved, self.trace, self.old = [], [], [], [], [], []
        self.forgot = False
        self.lossy = False  # a worker died before everything was saved, so replies and calls can be gone
        # Told to stop through the checkpointer since the last message, or unknown: "exit" doesn't save the input
        self.was_told = False
        self.drained = False  # a run was shut down as planned, since the last message
        self.at_end = None  # what was saved when `stop` said that the run had ended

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
            "durability": rnd.choice(durability),
            "subgraphs": rnd.random() < 0.5,
        }

    async def run(self, graph, model, worker, input, *, last):
        self.run_id = self.rnd.choice([None, uuid.uuid4().hex])
        self.looks = self.rnd.random() < 0.7
        # A stop can't reach a run without one. But it can die, and never_rerun still counts
        # But after a loss, only a `Stop` can tell old calls from new ones. The docs ask for "sync" there
        self.has_stop = not self.crashes or self.lossy or self.rnd.random() < 0.8
        stop, ears = Stop(check_every=0.002 if self.looks else None, run_id=self.run_id), Ears()
        options = self.options()
        self.was_told |= options["durability"] == "exit"
        self.trace.append(f"  runs with looks={self.looks} has_stop={self.has_stop} {options}")
        began_at = (await self.snapshot(graph))[0]
        killed, error = await self.use(graph, worker, input, stop, ears, options, last)
        if killed and self.lossy:
            self.forgot = True  # a second crash after a loss: what the first one had started. The docs ask for "sync"
        seen, model.seen = model.seen, []
        if killed and options["durability"] != "sync":
            self.lossy = True
            self.unsaved += seen
        else:
            self.seen += seen
        if killed:
            return
        self.shown += [t.strip() for t in ears.said.values() if t.strip() and "INNER" not in t]
        if isinstance(error, GraphDrained):
            self.drained = True
            self.stats["shut down"] += 1
            command, now_at = await self.carry_on(graph), (await self.snapshot(graph))[0]
            # A subagent or subgraph can be told in the middle of a step of the outer graph
            between_steps = now_at != began_at and "helpers" not in self.shape and self.shape != "own subgraph"
            if between_steps and command:
                assert shared.UNSURE not in command.resume, "nothing of the next step had started"
        elif error:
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
            control = stop if self.has_stop else None
            async for _ in graph.astream(input, {**self.config, "callbacks": [ears]}, control=control, **options):
                pass

        self.bell.set(None if last else rnd.randint(1, rnd.choice([450, 2500])))
        task = asyncio.create_task(use())
        ring = asyncio.create_task(self.bell.rung.wait())
        await asyncio.wait([task, ring], return_when=asyncio.FIRST_COMPLETED)
        ring.cancel()
        killed = False
        if not task.done():
            killed = self.crashes and rnd.random() < 0.6
            how = self.ends_by(killed)
            self.trace.append(f"  {how} at {self.bell.at}")
            if killed:
                worker.dead = True
                task.cancel()
            elif how == "told to shut down":
                stop.request_drain()
            elif not self.has_stop:
                pass
            elif rnd.random() < 0.5:
                self.clicked(await self.click(graph), stop)
            else:
                stop.stop()
            await asyncio.wait([task])
        if not LATE:
            await worker.landed()
        await self.nothing_came_later(graph)
        return killed, None if task.cancelled() else task.exception()

    def ends_by(self, killed):
        drains = self.has_stop and self.rnd.random() < 0.2
        how = "killed" if killed else "told to shut down" if drains else "stopped" if self.has_stop else "left alone"
        self.stats[how] += 1
        return how

    async def click(self, graph):
        """Stops it, and sometimes waits for the end. Then nothing may change any more."""
        self.was_told = True
        wait = self.rnd.choice([None, 0.3]) if self.run_id and self.looks else None
        SAVED_END.set(False)
        try:
            worked = await self.stop(graph, wait)
        except TimeoutError:
            self.stats["not sure that it ended"] += 1
            return False
        if wait and SAVED_END.get():
            self.stats["waited for the end"] += 1
            self.at_end = await self.snapshot(graph)
        elif wait:  # a busy computer can make a run so slow that its server seems dead
            self.stats["seemed dead"] += 1
        return worked

    async def stop(self, graph, wait):
        return await astop(graph, self.config, run_id=self.run_id, wait=wait)

    async def snapshot(self, graph):
        state = await self.state(graph)
        messages = state.values.get("messages") if state.values else None
        return state.config["configurable"].get("checkpoint_id"), state.next, messages

    async def nothing_came_later(self, graph):
        if self.at_end:
            assert await self.snapshot(graph) == self.at_end, "it hadn't ended"
            self.at_end = None

    def clicked(self, worked, stop):
        if worked:
            self.stats["stopped through the checkpointer"] += 1
        elif self.run_id and self.looks:
            self.stats["stopped by its run_id, between two calls or before the first"] += 1
        else:
            stop.stop()

    def problem(self, messages):
        return problem(messages, ordered=self.shape != "approval")

    async def play(self):
        rnd = self.rnd
        worker = model = graph = None
        for step in range(40):
            last = step > 6
            # Mostly the same server goes on, as long as it lives. A new one for each step would take much longer
            if not worker or worker.dead or rnd.random() < 0.2:
                worker = Worker(self.inner)
                model, graph = self.world.build(worker, rnd.choice([5, 0.002]))
            open_ = await self.open_interrupts(graph)
            state = await self.state(graph)
            # LangGraph loses these if a new message comes instead, also without us
            must = self.drained and (state.next == ("__start__",) or self.shape == "own subgraph")
            lost = (self.crashes or self.drained) and await self.carry_on(graph)
            if lost and not self.shallow:
                assert self.was_told or shared.WAS_STOPPED not in lost.resume, "stopped by a stop for an older run"
            if lost and (last or must or rnd.random() < 0.7):  # a decision, and maybe other interrupts are still open
                self.trace.append("carries on with a decision")
                self.stats["carried on"] += 1
                await self.run(graph, model, worker, lost, last=last)
                continue
            if open_ and (last or self.shape == "own subgraph" or rnd.random() < 0.75):
                if await self.resume(graph, model, worker, open_, last=last):
                    continue
            elif not open_ and state.tasks and (must or ((self.crashes or self.drained) and rnd.random() < 0.5)):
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
            self.was_told = self.drained = False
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
        for request in [*self.seen, *self.unsaved, messages]:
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
            if n.endswith(self.world.once or ("no tool",)) and not self.forgot:
                assert events.count("start") < 2, f"worked twice: {n}"
            if n not in ids and self.lossy:
                continue
            assert n in ids, f"the model doesn't know about {n}"
            self.stats["worked twice"] += events.count("start") > 1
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

    async def stop(self, graph, wait):
        return stop_thread(graph, self.config, run_id=self.run_id, wait=wait)

    async def use(self, graph, worker, input, stop, ears, options, last):
        errors, over = [], threading.Event()

        def use():
            try:
                control = stop if self.has_stop else None
                for _ in graph.stream(input, {**self.config, "callbacks": [ears]}, control=control, **options):
                    pass
            except Exception as e:
                errors.append(e)
            finally:
                over.set()

        at = None if last else self.rnd.random() ** 2 * self.pace.longest
        threading.Thread(target=use, daemon=True).start()
        killed = False
        finished = over.wait(at)
        if not last:
            self.pace.learn(stopped=not finished)
        if not finished:
            killed = self.crashes and self.rnd.random() < 0.6
            how = self.ends_by(killed)
            self.trace.append(f"  {how} after {at}")
            if killed:
                worker.dead = True
            elif how == "told to shut down":
                stop.request_drain()
            elif not self.has_stop:
                pass
            elif self.rnd.random() < 0.5:
                self.clicked(await self.click(graph), stop)
            else:
                stop.stop()
            assert over.wait(20), "hangs"
        await self.nothing_came_later(graph)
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
    stats, failures, numbers, pace = collections.Counter(), [], itertools.count(), Pace()

    async def play(kind, inner):
        for i in numbers:
            # Some more if none was resumed yet, for example. Else the test wouldn't test that
            enough = i >= CONVERSATIONS and all(stats[what] for what in expected_of(shape, crashes))
            if enough or i >= max(100, CONVERSATIONS):
                return
            conversation = kind(shape, inner, random.Random(f"{seed}.{i}"), Bell(), pace, crashes, stats)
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


def combinations():
    """Each kind of graph with each checkpointer, or with one that is another one for the next seed."""
    for i, (sync, shape, crashes) in enumerate(itertools.product([False, True], SHAPES, [False, True])):
        if crashes and shape == "own subgraph":
            continue  # LangGraph gives a subgraph's messages to the parent only at the end, so a crash loses them
        # deepagents needs the older checkpoints. Without them, it loses all messages, also without us
        savers = [saver for saver in KINDS if shape != "deep" or "shallow" not in saver]
        for saver in [savers[(SEED + i) % len(savers)]] if ONE_SAVER else savers:
            name = f"{'sync' if sync else 'async'}-{shape}-{saver}-{'crashes' if crashes else 'stops'}"
            yield pytest.param(sync, shape, saver, crashes, id=name)


@pytest.mark.parametrize(("sync", "shape", "saver", "crashes"), list(combinations()))
def test_conversations(sync, shape, saver, crashes, record_property):
    stats, failures = asyncio.run(play_many(shape, saver, SEED, crashes, sync))
    name = f"{'sync' if sync else 'async'} {shape}, {saver}"
    print(f"{name}: {CONVERSATIONS} conversations, seed {SEED}, {dict(sorted(stats.items()))}")
    record_property("stats", dict(stats))
    assert not failures, f"{len(failures)} of {CONVERSATIONS} failed, seed {SEED}. First:\n" + "\n\n".join(failures[:2])
    assert not [what for what in expected_of(shape, crashes) if not stats[what]], "the test didn't test this"

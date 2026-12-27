"""Each combination of settings, for what one run leaves behind and the next one reads.

A run can differ from the one before it in the same thread: another server, another version of the app, another caller.
So the settings of both count.
"""

import asyncio

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphDrained

from fakes import Scripted, ai, tc
from helpers import CONFIG
from langgraph_stoppable import Stop, StopNotices, acarry_on, astop, carry_on, stop
from langgraph_stoppable.middleware import StoppableMiddleware
from savers import Shallow

UNFINISHED = StopNotices().unfinished
RUNS = {
    "looks": lambda: Stop(),
    "doesn't look": lambda: Stop(check_every=None),
    "no stop": lambda: None,
}


class Crash(BaseException):
    pass


def mortal(cls):
    """A dead worker saves nothing more."""

    class Mortal(cls):
        dead = False
        unreachable = False  # when a tool starts

        def put(self, config, checkpoint, metadata, new_versions):
            if self.unreachable and "stoppable_step" in metadata:
                raise ConnectionError("no database")
            if self.dead:
                return {"configurable": {**config["configurable"], "checkpoint_id": checkpoint["id"]}}
            return super().put(config, checkpoint, metadata, new_versions)

        def put_writes(self, *args, **kwargs):
            if not self.dead:
                super().put_writes(*args, **kwargs)

    return Mortal


class Before(AgentMiddleware):
    """Does something once, right before the model or right before the tools. So none of them has started yet."""

    def __init__(self):
        super().__init__()
        self.does = {}

    def before_model(self, state, runtime):
        self.does.pop("model", lambda: None)()

    def after_model(self, state, runtime):
        self.does.pop("tools", lambda: None)()


class Office:
    def __init__(self, is_async, saver):
        self.is_async, self.saver, self.sent, self.crashes = is_async, mortal(saver)(), [], False
        self.before = Before()
        self.model = Scripted(follow=self.follow, seen=[])

        def work(n):
            self.sent.append(n)
            if self.crashes:
                self.saver.dead = True
                raise Crash
            return f"sent {n}"

        if is_async:

            @tool
            async def send(n: str) -> str:
                "s"
                return work(n)
        else:

            @tool
            def send(n: str) -> str:
                "s"
                return work(n)

        ours = StoppableMiddleware(self.saver, never_rerun=["send"])
        self.graph = create_agent(self.model, [send], middleware=[self.before, ours], checkpointer=self.saver)

    def follow(self, messages):
        last = messages[-1]
        if last.type != "human":
            return ai("fine")
        asked = sum(m.type == "human" and m.text.startswith("send") for m in messages)
        return ai("look", tc("send", n=str(asked))) if last.text == "send" else ai("hello")

    def run(self, input, control, **options):
        if self.is_async:
            return asyncio.run(self.graph.ainvoke(input, CONFIG, control=control, **options))
        return self.graph.invoke(input, CONFIG, control=control, **options)

    def carry_on(self, control):
        given = asyncio.run(acarry_on(self.graph, CONFIG)) if self.is_async else carry_on(self.graph, CONFIG)
        self.run(given, control)

    def stop(self):
        return asyncio.run(astop(self.graph, CONFIG)) if self.is_async else stop(self.graph, CONFIG)

    def results(self):
        return [m.text for m in self.graph.get_state(CONFIG).values["messages"] if m.type == "tool"]


def say(text):
    return {"messages": [HumanMessage(text)]}


@pytest.fixture(autouse=True)
def soon_dead(monkeypatch):
    monkeypatch.setattr("langgraph_stoppable._shared.BEAT", 0.02)
    monkeypatch.setattr("langgraph_stoppable._shared.DEAD", 0.06)


both_apis = pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
savers = pytest.mark.parametrize("saver", [InMemorySaver, Shallow])
earlier = pytest.mark.parametrize("earlier", [None, *RUNS])
runs = pytest.mark.parametrize("how", RUNS)
durabilities = pytest.mark.parametrize("durability", ["sync", "async", "exit"])
goes_on = pytest.mark.parametrize("next_one", RUNS)


@both_apis
@savers
@earlier
@runs
@goes_on
def test_a_crash_in_a_tool_that_must_not_run_twice(is_async, saver, earlier, how, next_one):
    """With `durability="sync"`, as the docs ask for. The other two can lose the call, which `test_random.py` tries."""
    office = Office(is_async, saver)
    if earlier:
        office.run(say("send"), RUNS[earlier]())
    office.crashes = True
    with pytest.raises(Crash):
        office.run(say("send"), RUNS[how](), durability="sync")
    office.saver.dead = office.crashes = False
    office.carry_on(RUNS[next_one]())
    assert office.sent == (["1", "2"] if earlier else ["1"])
    assert office.results()[-1] == UNFINISHED


@both_apis
@savers
@earlier
@pytest.mark.parametrize("how", ["looks", "doesn't look"])  # only a `control` can be told to shut down
@durabilities
def test_a_planned_shutdown_before_the_tools(is_async, saver, earlier, how, durability):
    """Nothing had started, so the tool runs, and once."""
    office = Office(is_async, saver)
    if earlier:
        office.run(say("send"), RUNS[earlier]())
    control = RUNS[how]()
    office.before.does["tools"] = control.request_drain
    with pytest.raises(GraphDrained):
        office.run(say("send"), control, durability=durability)
    assert office.graph.get_state(CONFIG).next == ("tools",)
    office.carry_on(RUNS[how]())
    assert office.sent == (["1", "2"] if earlier else ["1"])
    assert office.results()[-1].startswith("sent")


@both_apis
@runs
def test_it_does_not_start_if_that_can_not_be_saved(is_async, how):
    office = Office(is_async, InMemorySaver)

    def fails():
        office.saver.unreachable = True

    office.before.does["tools"] = fails
    with pytest.raises(ConnectionError):
        office.run(say("send"), RUNS[how]())
    assert not office.sent


@both_apis
@runs
@pytest.mark.parametrize("where", ["model", "tools"])
def test_an_old_stop_is_not_for_a_newer_run(is_async, how, where):
    """The run before was stopped, and this one wasn't. So it has to go on after a crash."""
    office = Office(is_async, InMemorySaver)
    office.run(say("hello"), Stop())
    office.stop()

    def crash():
        office.saver.dead = True
        raise Crash

    office.before.does[where] = crash
    with pytest.raises(Crash):
        office.run(say("send"), RUNS[how](), durability="sync")
    office.saver.dead = False
    office.carry_on(Stop())
    assert office.sent == ["1"]
    assert office.results() == ["sent 1"]

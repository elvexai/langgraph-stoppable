"""Fixtures for more than one file."""

import pytest

import langgraph_stoppable._resume as resume
import langgraph_stoppable._shared as shared
from savers import KINDS, Forgets, drop_databases, open_saver


def pytest_sessionfinish():
    drop_databases()


@pytest.fixture
def other_servers(monkeypatch):
    """Nobody here knows that it's one process, and dead servers are noticed sooner."""
    monkeypatch.setattr(shared, "_HERE", Forgets())
    monkeypatch.setattr(shared, "BEAT", 0.05)
    monkeypatch.setattr(shared, "DEAD", 0.4)
    monkeypatch.setattr(resume, "_POLL", 0.01)


@pytest.fixture(params=KINDS)
def kind(request):
    return request.param


@pytest.fixture
async def saver(kind):
    async with open_saver(kind) as it:
        yield it

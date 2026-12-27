"""Checkpointers that are sometimes slow, and workers that can die in the middle of a save."""

import asyncio
import contextlib
import os
import random
import threading
import time
import uuid

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

POSTGRES = os.environ.get("STOPPABLE_POSTGRES")  # like "host=127.0.0.1 port=5432 user=postgres". A throwaway one
# LangGraph calls its shallow ones deprecated, but still has them. They keep only the latest checkpoint of a thread.
KINDS = ["memory", "sqlite", "shallow", *(["postgres", "shallow postgres"] if POSTGRES else [])]
delays = random.Random(1)  # `test_random.py` seeds it, so that a failure can be played again


def slow(cls):
    """For async graphs."""

    class Slow(cls):
        async def aput(self, *a, **k):
            await asyncio.sleep(delays.choice([0, 0, 0.002]))
            return await super().aput(*a, **k)

        # LangGraph looks for `task_path` in the signature, and leaves it out if it isn't there
        async def aput_writes(self, config, writes, task_id, task_path=""):
            await asyncio.sleep(delays.choice([0, 0, 0.002]))
            return await super().aput_writes(config, writes, task_id, task_path)

    return Slow


def slow_sync(cls):
    """For sync graphs. Not one class with the other: `aput` can call `put`, and that would block the loop."""

    class Slow(cls):
        def put(self, *a, **k):
            time.sleep(delays.choice([0, 0, 0.002]))
            return super().put(*a, **k)

        def put_writes(self, config, writes, task_id, task_path=""):
            time.sleep(delays.choice([0, 0, 0.002]))
            return super().put_writes(config, writes, task_id, task_path)

    return Slow


class Shallow(InMemorySaver):
    """Keeps only the latest checkpoint of each namespace, whatever is asked for. Like LangGraph's shallow Postgres."""

    def __init__(self):
        super().__init__()
        self._lock = threading.RLock()  # sync graphs save from several threads

    def put(self, config, checkpoint, metadata, new_versions):
        thread, ns = config["configurable"]["thread_id"], config["configurable"].get("checkpoint_ns", "")
        parent, new = config["configurable"].get("checkpoint_id"), checkpoint["id"]
        with self._lock:
            saved = super().put(config, checkpoint, metadata, new_versions)
            for id in [id for id in self.storage[thread][ns] if id != new]:
                del self.storage[thread][ns][id]
            for key in [k for k in self.writes if k[:2] == (thread, ns) and k[2] not in (new, parent)]:
                del self.writes[key]
        return saved

    def put_writes(self, config, writes, task_id, task_path=""):
        with self._lock:
            super().put_writes(config, writes, task_id, task_path)

    def get_tuple(self, config):
        its = {k: v for k, v in config["configurable"].items() if k != "checkpoint_id"}
        with self._lock:
            return super().get_tuple({**config, "configurable": its})

    def list(self, *args, **kwargs):
        with self._lock:
            yield from [*super().list(*args, **kwargs)]


_databases: dict[str, str] = {}


def database(kind: str) -> str:
    """An empty one. Each process has one for each kind, because making one takes longer than most tests."""
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver, ShallowPostgresSaver

    if kind in _databases:
        with psycopg.connect(_databases[kind], autocommit=True) as connection:
            connection.execute("truncate checkpoints, checkpoint_blobs, checkpoint_writes")
        return _databases[kind]
    name = f"stoppable_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(f"{POSTGRES} dbname=postgres", autocommit=True) as connection:
        connection.execute(f"create database {name}")
    _databases[kind] = f"{POSTGRES} dbname={name}"
    with (PostgresSaver if kind == "postgres" else ShallowPostgresSaver).from_conn_string(_databases[kind]) as saver:
        saver.setup()
    return _databases[kind]


def drop_databases() -> None:
    for where in _databases.values():
        import psycopg

        with psycopg.connect(f"{POSTGRES} dbname=postgres", autocommit=True) as connection:
            connection.execute(f"drop database {where.rpartition('=')[2]} with (force)")
    _databases.clear()


@contextlib.contextmanager
def open_sync_saver(kind: str):
    if kind in ("memory", "shallow"):
        yield slow_sync(InMemorySaver if kind == "memory" else Shallow)()
    elif kind == "sqlite":
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        with contextlib.closing(sqlite3.connect(":memory:", check_same_thread=False)) as connection:
            saver = slow_sync(SqliteSaver)(connection)
            saver.setup()
            yield saver
    else:
        from langgraph.checkpoint.postgres import PostgresSaver, ShallowPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        options = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
        with ConnectionPool(database(kind), min_size=2, max_size=12, kwargs=options) as pool:
            yield slow_sync(PostgresSaver if kind == "postgres" else ShallowPostgresSaver)(pool)


@contextlib.asynccontextmanager
async def open_saver(kind: str):
    if kind in ("memory", "shallow"):
        yield slow(InMemorySaver if kind == "memory" else Shallow)()
    elif kind == "sqlite":
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with aiosqlite.connect(":memory:") as connection:
            saver = slow(AsyncSqliteSaver)(connection)
            await saver.setup()
            yield saver
    else:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from langgraph.checkpoint.postgres.shallow import AsyncShallowPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        options = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
        async with AsyncConnectionPool(database(kind), min_size=2, max_size=12, kwargs=options) as pool:
            yield slow(AsyncPostgresSaver if kind == "postgres" else AsyncShallowPostgresSaver)(pool)


class Dead(Exception):
    pass


class Worker(BaseCheckpointSaver):
    """What one worker sees of the real checkpointer. A dead worker saves nothing more."""

    def __init__(self, inner):
        self.inner = inner
        self.saving = set()
        self.serde = inner.serde
        self.dead = False

    @property
    def config_specs(self):
        return self.inner.config_specs

    def get_next_version(self, *a):
        return self.inner.get_next_version(*a)

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)

    async def aget_tuple(self, config):
        return await self.inner.aget_tuple(config)

    def alist(self, *a, **k):
        return self.inner.alist(*a, **k)

    async def aput(self, *a, **k):
        if self.dead:
            raise Dead
        return await self._save(self.inner.aput(*a, **k))

    async def aput_writes(self, config, writes, task_id, task_path=""):
        if self.dead:
            raise Dead
        return await self._save(self.inner.aput_writes(config, writes, task_id, task_path))

    async def _save(self, work):
        """Goes on when the worker is cancelled, like a request that a database already has."""
        task = asyncio.ensure_future(work)
        self.saving.add(task)
        task.add_done_callback(self.saving.discard)
        return await asyncio.shield(task)

    async def landed(self):
        """The next worker starts after the last save of a dead one. Otherwise see the production guide."""
        while self.saving:
            await asyncio.wait(self.saving)

    async def aget_delta_channel_history(self, **k):
        return await self.inner.aget_delta_channel_history(**k)

    def get_tuple(self, config):
        return self.inner.get_tuple(config)

    def list(self, *a, **k):
        return self.inner.list(*a, **k)

    def put(self, *a, **k):
        if self.dead:
            raise Dead
        return self.inner.put(*a, **k)

    def put_writes(self, config, writes, task_id, task_path=""):
        if self.dead:
            raise Dead
        return self.inner.put_writes(config, writes, task_id, task_path)

    def get_delta_channel_history(self, **k):
        return self.inner.get_delta_channel_history(**k)


class Forgets(dict):
    """In place of the list of runs in this process. Then a stop has to go through the checkpointer."""

    def __setitem__(self, *_):
        pass

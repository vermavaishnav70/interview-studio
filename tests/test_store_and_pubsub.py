from __future__ import annotations

import asyncio
import sqlite3
from typing import Any

import pytest

from backend.db import normalize_async_database_url, redact_database_url
from backend.models import CandidateProfile, InterviewSession
from backend.store import BoundedTTLCache, InterviewStore, SessionEventBus


def _make_profile(pid: str, name: str = "Alex", created_at: str | None = None) -> CandidateProfile:
    kwargs: dict[str, Any] = {
        "id": pid,
        "candidate_name": name,
        "target_role": "Backend Engineer",
    }
    if created_at is not None:
        kwargs["created_at"] = created_at
    return CandidateProfile(**kwargs)


def _make_session(
    sid: str,
    profile: CandidateProfile,
    gateway_session_id: str | None = None,
) -> InterviewSession:
    return InterviewSession(
        id=sid,
        profile_id=profile.id,
        profile=profile,
        gateway_session_id=gateway_session_id,
    )


# --- 1. BoundedTTLCache tests ---


def test_bounded_ttl_cache_lru_eviction_and_ttl_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("backend.store.time.monotonic", lambda: now[0])

    cache: BoundedTTLCache[str, int] = BoundedTTLCache(max_entries=2, ttl_seconds=10.0)
    cache["a"] = 1
    cache["b"] = 2
    assert len(cache) == 2

    # Touch "a" so "b" becomes least-recently used
    assert cache.get("a") == 1
    cache["c"] = 3
    assert "b" not in cache
    assert cache.get("a") == 1
    assert cache.get("c") == 3

    # Advance past TTL -> entries expire
    now[0] = 111.0
    assert cache.get("a") is None
    assert "c" not in cache
    assert len(cache) == 0


def test_normalize_async_database_url() -> None:
    assert (
        normalize_async_database_url("postgres://u:p@host:5432/db")
        == "postgresql+asyncpg://u:p@host:5432/db"
    )
    assert (
        normalize_async_database_url("postgresql://u:p@host:5432/db")
        == "postgresql+asyncpg://u:p@host:5432/db"
    )
    assert (
        normalize_async_database_url("sqlite+aiosqlite:///local.db")
        == "sqlite+aiosqlite:///local.db"
    )


def test_redact_database_url_hides_password() -> None:
    redacted = redact_database_url("postgresql+asyncpg://alice:s3cr3t-pass@db.example.com:5432/app")
    assert "s3cr3t-pass" not in redacted
    assert "alice" in redacted
    assert "db.example.com:5432/app" in redacted
    assert redact_database_url("sqlite+aiosqlite:///local.db") == "sqlite+aiosqlite:///local.db"
    assert redact_database_url("://not a valid url") == "<redacted-database-url>"
    assert redact_database_url(None) == ""


# --- 2. Async SQLAlchemy CRUD, Legacy Migration & user_id Scoping ---


@pytest.mark.asyncio
async def test_legacy_sqlite_schema_migration_adds_user_id(tmp_path) -> None:
    db_file = tmp_path / "legacy.db"
    legacy_profile = _make_profile("prof-legacy-1", name="Legacy User")
    legacy_session = _make_session("int-legacy-1", legacy_profile, gateway_session_id="gw-legacy-1")

    # Create pre-multi-tenancy tables without user_id column
    conn = sqlite3.connect(db_file)
    try:
        conn.execute(
            """
            CREATE TABLE profiles (
                id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE interviews (
                id TEXT PRIMARY KEY,
                gateway_session_id TEXT,
                payload TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO profiles (id, payload, created_at) VALUES (?, ?, ?)",
            (legacy_profile.id, legacy_profile.model_dump_json(), legacy_profile.created_at),
        )
        conn.execute(
            "INSERT INTO interviews (id, gateway_session_id, payload, updated_at) VALUES (?, ?, ?, ?)",
            (
                legacy_session.id,
                legacy_session.gateway_session_id,
                legacy_session.model_dump_json(),
                legacy_session.updated_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    local_store = InterviewStore(db_path=str(db_file))
    await local_store.init()
    try:
        assert local_store.get_profile("prof-legacy-1") is not None
        assert local_store.get_session("int-legacy-1") is not None
        assert local_store.get_by_gateway_session("gw-legacy-1") is not None
        assert [p.id for p in local_store.list_profiles(user_id="dev-local")] == ["prof-legacy-1"]
        assert [s.id for s in local_store.list_sessions(user_id="dev-local")] == ["int-legacy-1"]

        # Verify user_id column now exists in SQLite schema
        conn = sqlite3.connect(db_file)
        try:
            prof_cols = {row[1] for row in conn.execute("PRAGMA table_info(profiles)").fetchall()}
            int_cols = {row[1] for row in conn.execute("PRAGMA table_info(interviews)").fetchall()}
            assert "user_id" in prof_cols
            assert "user_id" in int_cols
        finally:
            conn.close()
    finally:
        await local_store.close()


@pytest.mark.asyncio
async def test_store_crud_and_user_id_scoping_persists_across_reload(tmp_path) -> None:
    db_file = tmp_path / "scoped.db"
    s1 = InterviewStore(db_path=str(db_file))
    await s1.init()
    try:
        p_alice = _make_profile("prof-alice", name="Alice", created_at="2026-01-01T00:00:00Z")
        p_bob = _make_profile("prof-bob", name="Bob", created_at="2026-01-02T00:00:00Z")
        await s1.save_profile(p_alice, user_id="user-alice")
        await s1.save_profile(p_bob, user_id="user-bob")

        sess_alice = _make_session("int-alice", p_alice)
        sess_bob = _make_session("int-bob", p_bob)
        await s1.save_session(sess_alice, user_id="user-alice")
        await s1.save_session(sess_bob, user_id="user-bob")
        await s1.bind_gateway_session("int-alice", "gw-alice")

        assert [p.id for p in s1.list_profiles()] == ["prof-bob", "prof-alice"]
        assert [p.id for p in s1.list_profiles(user_id="user-alice")] == ["prof-alice"]
        assert [p.id for p in s1.list_profiles(user_id="user-bob")] == ["prof-bob"]
        assert [s.id for s in s1.list_sessions(user_id="user-alice")] == ["int-alice"]
        assert [s.id for s in s1.list_sessions(user_id="user-bob")] == ["int-bob"]
    finally:
        await s1.close()

    # Reload into a brand-new InterviewStore and verify user_id ownership persists
    s2 = InterviewStore(db_path=str(db_file))
    await s2.init()
    try:
        assert [p.id for p in s2.list_profiles(user_id="user-alice")] == ["prof-alice"]
        assert [p.id for p in s2.list_profiles(user_id="user-bob")] == ["prof-bob"]
        assert [s.id for s in s2.list_sessions(user_id="user-alice")] == ["int-alice"]
        assert s2.get_by_gateway_session("gw-alice") is not None
        ok, err = await s2.check_db_health()
        assert ok is True
        assert err is None
    finally:
        await s2.close()


@pytest.mark.asyncio
async def test_bounded_cache_eviction_and_async_db_fallback(tmp_path) -> None:
    db_file = tmp_path / "bounded.db"
    local_store = InterviewStore(
        db_path=str(db_file),
        cache_max_entries=2,
        cache_ttl_seconds=60.0,
    )
    await local_store.init()
    try:
        p1 = _make_profile("prof-1", name="One")
        p2 = _make_profile("prof-2", name="Two")
        p3 = _make_profile("prof-3", name="Three")
        await local_store.save_profile(p1)
        await local_store.save_profile(p2)
        await local_store.save_profile(p3)

        # prof-1 was evicted from bounded in-memory cache
        assert local_store.get_profile("prof-1") is None
        assert len(local_store._profiles) == 2

        # Async DB fallback reloads prof-1 and re-populates the cache
        fetched_profile = await local_store.aget_profile("prof-1")
        assert fetched_profile is not None
        assert fetched_profile.candidate_name == "One"
        assert local_store.get_profile("prof-1") is not None

        # Same check for sessions & gateway_session_id lookup
        sess1 = _make_session("int-1", p1, gateway_session_id="gw-1")
        sess2 = _make_session("int-2", p2, gateway_session_id="gw-2")
        sess3 = _make_session("int-3", p3, gateway_session_id="gw-3")
        await local_store.save_session(sess1)
        await local_store.save_session(sess2)
        await local_store.save_session(sess3)

        assert local_store.get_session("int-1") is None
        assert local_store.get_by_gateway_session("gw-1") is None

        fetched_session = await local_store.aget_session("int-1")
        assert fetched_session is not None
        assert fetched_session.id == "int-1"

        # Evict again and verify aget_by_gateway_session falls back to DB
        local_store._sessions.clear()
        local_store._gateway_map.clear()
        fetched_by_gw = await local_store.aget_by_gateway_session("gw-2")
        assert fetched_by_gw is not None
        assert fetched_by_gw.id == "int-2"
    finally:
        await local_store.close()


# --- 3. SessionEventBus In-Memory & Redis Pub/Sub Tests ---


class _FakeUIWebSocket:
    def __init__(self, fail_send: bool = False) -> None:
        self.messages: list[dict[str, Any]] = []
        self.closed = False
        self.fail_send = fail_send

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self.fail_send:
            raise RuntimeError("socket disconnected")
        self.messages.append(payload)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True


class _FakeRedisPubSub:
    def __init__(self, queue: asyncio.Queue[dict[str, Any] | None]) -> None:
        self._queue = queue
        self.subscribed_patterns: list[str] = []
        self.unsubscribed_patterns: list[str] = []
        self.closed = False

    async def psubscribe(self, pattern: str) -> None:
        self.subscribed_patterns.append(pattern)

    async def punsubscribe(self, pattern: str) -> None:
        self.unsubscribed_patterns.append(pattern)

    async def listen(self):
        while True:
            item = await self._queue.get()
            if item is None:
                return
            yield item

    async def aclose(self) -> None:
        self.closed = True
        await self._queue.put(None)


class _FakeAsyncRedis:
    def __init__(self, fail_publish: bool = False) -> None:
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.published: list[tuple[str, str]] = []
        self.fail_publish = fail_publish
        self.closed = False
        self.pubsub_instance = _FakeRedisPubSub(self.queue)

    def pubsub(self) -> _FakeRedisPubSub:
        return self.pubsub_instance

    async def publish(self, channel: str, message: str) -> int:
        if self.fail_publish:
            raise ConnectionError("redis unavailable")
        self.published.append((channel, message))
        await self.queue.put(
            {
                "type": "pmessage",
                "pattern": "interview:events:*",
                "channel": channel,
                "data": message,
            }
        )
        return 1

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_session_event_bus_in_memory_delivery_and_stale_cleanup() -> None:
    bus = SessionEventBus(redis_url="")
    await bus.start()

    good_ws = _FakeUIWebSocket()
    stale_ws = _FakeUIWebSocket(fail_send=True)
    await bus.subscribe("int-1", good_ws)  # type: ignore[arg-type]
    await bus.subscribe("int-1", stale_ws)  # type: ignore[arg-type]

    await bus.publish("int-1", {"type": "turn", "text": "hello"})
    assert good_ws.messages == [{"type": "turn", "text": "hello"}]
    # Stale socket should have been evicted
    assert stale_ws not in bus._subscribers.get("int-1", set())

    await bus.close_all()
    assert good_ws.closed is True
    assert bus._subscribers == {}


@pytest.mark.asyncio
async def test_session_event_bus_redis_pubsub_publish_receive_and_close() -> None:
    fake_redis = _FakeAsyncRedis()
    bus = SessionEventBus(redis_client=fake_redis)
    await bus.start()

    assert fake_redis.pubsub_instance.subscribed_patterns == ["interview:events:*"]

    ws = _FakeUIWebSocket()
    await bus.subscribe("int-redis-1", ws)  # type: ignore[arg-type]

    await bus.publish("int-redis-1", {"type": "transcript", "text": "via redis"})
    await asyncio.sleep(0.02)

    assert len(fake_redis.published) == 1
    assert fake_redis.published[0][0] == "interview:events:int-redis-1"
    assert ws.messages == [{"type": "transcript", "text": "via redis"}]

    # If Redis publish fails at runtime, bus falls back to local delivery
    fake_redis.fail_publish = True
    await bus.publish("int-redis-1", {"type": "transcript", "text": "local fallback"})
    assert ws.messages[-1] == {"type": "transcript", "text": "local fallback"}

    await bus.close_all()
    assert ws.closed is True
    assert fake_redis.closed is True
    assert fake_redis.pubsub_instance.closed is True
    assert bus._listener_task is None

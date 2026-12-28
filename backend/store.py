from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, AsyncIterator, Generic, TypeVar

from fastapi import WebSocket
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from backend.config import settings
from backend.db import (
    Base,
    InterviewRow,
    ProfileRow,
    create_db_engine,
    create_session_factory,
    normalize_async_database_url,
    redact_database_url,
)
from backend.models import CandidateProfile, InterviewSession, utc_now_iso
from backend.services.resume_analyzer import sanitize_profile_projects

logger = logging.getLogger(__name__)

_STORE_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\uf000-\uf8ff]+")
_MISSING = object()

K = TypeVar("K")
V = TypeVar("V")


class BoundedTTLCache(Generic[K, V]):
    """OrderedDict-backed LRU cache with per-entry TTL eviction."""

    def __init__(self, max_entries: int = 500, ttl_seconds: float = 900.0) -> None:
        self._max_entries = max(1, int(max_entries))
        self._ttl_seconds = float(ttl_seconds)
        self._data: OrderedDict[K, tuple[V, float]] = OrderedDict()

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    def _expires_at(self) -> float:
        if self._ttl_seconds <= 0:
            return float("inf")
        return time.monotonic() + self._ttl_seconds

    def _evict_expired(self, now: float | None = None) -> None:
        if not self._data or self._ttl_seconds <= 0:
            return
        current = time.monotonic() if now is None else now
        expired_keys = [k for k, (_, exp) in self._data.items() if exp <= current]
        for k in expired_keys:
            self._data.pop(k, None)

    def get(self, key: K, default: Any = None) -> Any:
        entry = self._data.get(key)
        if entry is None:
            return default
        value, exp = entry
        if exp <= time.monotonic():
            self._data.pop(key, None)
            return default
        self._data.move_to_end(key)
        return value

    def set(self, key: K, value: V) -> None:
        now = time.monotonic()
        self._data[key] = (value, self._expires_at())
        self._data.move_to_end(key)
        if len(self._data) > self._max_entries:
            self._evict_expired(now)
        while len(self._data) > self._max_entries:
            self._data.popitem(last=False)

    def __setitem__(self, key: K, value: V) -> None:
        self.set(key, value)

    def __getitem__(self, key: K) -> V:
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __contains__(self, key: object) -> bool:
        entry = self._data.get(key)  # type: ignore[arg-type]
        if entry is None:
            return False
        _, exp = entry
        if exp <= time.monotonic():
            self._data.pop(key, None)  # type: ignore[arg-type]
            return False
        return True

    def pop(self, key: K, default: Any = _MISSING) -> Any:
        entry = self._data.pop(key, None)
        if entry is None:
            if default is _MISSING:
                raise KeyError(key)
            return default
        value, exp = entry
        if exp <= time.monotonic():
            if default is _MISSING:
                raise KeyError(key)
            return default
        return value

    def clear(self) -> None:
        self._data.clear()

    def values(self) -> list[V]:
        self._evict_expired()
        return [value for value, _ in self._data.values()]

    def keys(self) -> list[K]:
        self._evict_expired()
        return list(self._data.keys())

    def items(self) -> list[tuple[K, V]]:
        self._evict_expired()
        return [(key, value) for key, (value, _) in self._data.items()]

    def __len__(self) -> int:
        self._evict_expired()
        return len(self._data)


class SessionEventBus:
    """Broadcasts live interview events to UI WebSocket subscribers, with optional Redis Pub/Sub."""

    CHANNEL_PREFIX = "interview:events:"

    def __init__(
        self,
        redis_url: str | None = None,
        redis_client: Any | None = None,
    ) -> None:
        self._subscribers: dict[str, set[WebSocket]] = {}
        self._global_subscribers: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._redis_url_override = redis_url
        self._redis: Any | None = redis_client
        self._pubsub: Any | None = None
        self._listener_task: asyncio.Task[None] | None = None
        self._redis_active = False
        self._seen_event_ids: OrderedDict[str, None] = OrderedDict()
        self._max_seen_events = 2048

    async def start(self) -> None:
        """Start Redis Pub/Sub listener when redis_url (or an injected client) is configured."""
        if self._listener_task is not None and not self._listener_task.done():
            return

        redis_url = (
            self._redis_url_override
            if self._redis_url_override is not None
            else settings.redis_url.strip()
        )
        if self._redis is None:
            if not redis_url:
                return
            try:
                import redis.asyncio as aioredis

                self._redis = aioredis.from_url(redis_url, decode_responses=True)
            except Exception as exc:
                logger.warning("Redis client initialization failed, using local bus: %s", exc)
                self._redis = None
                self._redis_active = False
                return

        try:
            self._pubsub = self._redis.pubsub()
            await self._pubsub.psubscribe(f"{self.CHANNEL_PREFIX}*")
            self._redis_active = True
            self._listener_task = asyncio.create_task(
                self._listen_redis(), name="session-event-bus-redis"
            )
            logger.info("SessionEventBus subscribed to Redis pattern %s*", self.CHANNEL_PREFIX)
        except Exception as exc:
            logger.warning("Redis Pub/Sub subscribe failed, falling back to local bus: %s", exc)
            self._redis_active = False
            await self._cleanup_redis()

    async def _listen_redis(self) -> None:
        pubsub = self._pubsub
        if pubsub is None:
            return
        try:
            async for message in pubsub.listen():
                if not isinstance(message, dict):
                    continue
                if message.get("type") != "pmessage":
                    continue
                raw_channel = message.get("channel", "")
                channel = (
                    raw_channel.decode("utf-8", errors="ignore")
                    if isinstance(raw_channel, bytes)
                    else str(raw_channel)
                )
                if not channel.startswith(self.CHANNEL_PREFIX):
                    continue
                interview_id = channel[len(self.CHANNEL_PREFIX) :]
                raw_data = message.get("data")
                if isinstance(raw_data, bytes):
                    raw_data = raw_data.decode("utf-8", errors="ignore")
                try:
                    payload = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
                except Exception:
                    continue
                if isinstance(payload, dict):
                    await self._deliver_local(interview_id, payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Redis Pub/Sub listener stopped unexpectedly: %s", exc)
            self._redis_active = False

    async def _cleanup_redis(self) -> None:
        self._redis_active = False
        task = self._listener_task
        self._listener_task = None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task

        pubsub = self._pubsub
        self._pubsub = None
        if pubsub is not None:
            with suppress(Exception):
                await pubsub.punsubscribe(f"{self.CHANNEL_PREFIX}*")
            with suppress(Exception):
                aclose = getattr(pubsub, "aclose", None) or getattr(pubsub, "close", None)
                if aclose is not None:
                    res = aclose()
                    if asyncio.iscoroutine(res):
                        await res

        client = self._redis
        self._redis = None
        if client is not None:
            with suppress(Exception):
                aclose = getattr(client, "aclose", None) or getattr(client, "close", None)
                if aclose is not None:
                    res = aclose()
                    if asyncio.iscoroutine(res):
                        await res

    async def subscribe(self, interview_id: str, ws: WebSocket) -> None:
        async with self._lock:
            self._subscribers.setdefault(interview_id, set()).add(ws)

    async def unsubscribe(self, interview_id: str, ws: WebSocket) -> None:
        async with self._lock:
            subs = self._subscribers.get(interview_id)
            if subs:
                subs.discard(ws)
                if not subs:
                    self._subscribers.pop(interview_id, None)

    async def _deliver_local(self, interview_id: str, payload: dict[str, Any]) -> None:
        event_id = payload.get("_event_id")
        if isinstance(event_id, str):
            if event_id in self._seen_event_ids:
                return
            self._seen_event_ids[event_id] = None
            while len(self._seen_event_ids) > self._max_seen_events:
                self._seen_event_ids.popitem(last=False)
            deliver_payload = {k: v for k, v in payload.items() if k != "_event_id"}
        else:
            deliver_payload = payload

        async with self._lock:
            targets = list(self._subscribers.get(interview_id, set())) + list(
                self._global_subscribers
            )
        stale: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(deliver_payload)
            except Exception:
                stale.append(ws)
        if stale:
            async with self._lock:
                subs = self._subscribers.get(interview_id)
                for ws in stale:
                    if subs:
                        subs.discard(ws)
                    self._global_subscribers.discard(ws)
                if subs is not None and not subs:
                    self._subscribers.pop(interview_id, None)

    async def publish(self, interview_id: str, payload: dict[str, Any]) -> None:
        envelope = dict(payload)
        envelope.setdefault("_event_id", uuid.uuid4().hex)
        if self._redis is not None and self._redis_active:
            try:
                await self._redis.publish(
                    f"{self.CHANNEL_PREFIX}{interview_id}",
                    json.dumps(envelope),
                )
                return
            except Exception as exc:
                logger.warning(
                    "Redis publish failed for interview_id=%s, delivering locally: %s",
                    interview_id,
                    exc,
                )
        await self._deliver_local(interview_id, envelope)

    async def close_all(self, code: int = 1001, reason: str = "Server shutting down") -> None:
        await self._cleanup_redis()
        async with self._lock:
            all_ws: set[WebSocket] = set(self._global_subscribers)
            for subs in self._subscribers.values():
                all_ws.update(subs)
            self._subscribers.clear()
            self._global_subscribers.clear()
        for ws in all_ws:
            try:
                await ws.close(code=code, reason=reason)
            except Exception:
                pass


class InterviewStore:
    def __init__(
        self,
        db_path: str | None = None,
        database_url: str | None = None,
        cache_max_entries: int | None = None,
        cache_ttl_seconds: float | None = None,
    ) -> None:
        self._explicit_db_path = db_path is not None
        self.db_path = db_path if db_path is not None else settings.database_path
        self.database_url = database_url

        max_entries = (
            settings.cache_max_entries
            if cache_max_entries is None
            else cache_max_entries
        )
        ttl_seconds = (
            float(settings.cache_ttl_seconds)
            if cache_ttl_seconds is None
            else float(cache_ttl_seconds)
        )

        self._profiles: BoundedTTLCache[str, CandidateProfile] = BoundedTTLCache(
            max_entries=max_entries, ttl_seconds=ttl_seconds
        )
        self._sessions: BoundedTTLCache[str, InterviewSession] = BoundedTTLCache(
            max_entries=max_entries, ttl_seconds=ttl_seconds
        )
        self._gateway_map: BoundedTTLCache[str, str] = BoundedTTLCache(
            max_entries=max_entries, ttl_seconds=ttl_seconds
        )
        self._active_session_locks: dict[str, list[Any]] = {}
        self._profile_owners: BoundedTTLCache[str, str] = BoundedTTLCache(
            max_entries=max_entries, ttl_seconds=ttl_seconds
        )
        self._session_owners: BoundedTTLCache[str, str] = BoundedTTLCache(
            max_entries=max_entries, ttl_seconds=ttl_seconds
        )

        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None
        self._active_url: str | None = None
        self.bus = SessionEventBus()

    def _resolve_database_url(self) -> str:
        if self.database_url:
            return normalize_async_database_url(self.database_url)
        if self._explicit_db_path or self.db_path != settings.database_path:
            return f"sqlite+aiosqlite:///{self.db_path}"
        if settings.database_url.strip() or settings.postgres_host.strip():
            return settings.effective_database_url
        return f"sqlite+aiosqlite:///{self.db_path}"

    async def _ensure_engine(self, *, clear_cache_on_switch: bool = False) -> AsyncEngine:
        target_url = self._resolve_database_url()
        if self._engine is not None and self._active_url == target_url:
            return self._engine

        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None
            if clear_cache_on_switch:
                self._profiles.clear()
                self._sessions.clear()
                self._gateway_map.clear()
                self._profile_owners.clear()
                self._session_owners.clear()

        if target_url.startswith("sqlite") and ":memory:" not in target_url:
            sqlite_path = target_url.split(":///", 1)[-1]
            if sqlite_path and "/" in sqlite_path:
                Path(sqlite_path).expanduser().parent.mkdir(parents=True, exist_ok=True)

        self._engine = create_db_engine(target_url)
        self._session_factory = create_session_factory(self._engine)
        self._active_url = target_url
        return self._engine

    @asynccontextmanager
    async def get_session_lock(self, interview_id: str) -> AsyncIterator[asyncio.Lock]:
        entry = self._active_session_locks.get(interview_id)
        if entry is None:
            entry = [asyncio.Lock(), 0]
            self._active_session_locks[interview_id] = entry
        lock: asyncio.Lock = entry[0]
        entry[1] += 1
        try:
            async with lock:
                yield lock
        finally:
            entry[1] -= 1
            if entry[1] <= 0 and self._active_session_locks.get(interview_id) is entry:
                self._active_session_locks.pop(interview_id, None)

    async def check_db_health(self) -> tuple[bool, str | None]:
        try:
            await self._ensure_engine()
            assert self._session_factory is not None
            async with self._session_factory() as db:
                result = await db.execute(text("SELECT 1"))
                val = result.scalar()
                if val != 1:
                    return False, "Unexpected database health query result"
            return True, None
        except Exception as exc:
            logger.error("Database health check failed: %s", exc)
            return False, str(exc)

    async def _ensure_legacy_sqlite_columns(self, engine: AsyncEngine) -> None:
        """Add user_id column + index to legacy SQLite tables that predate multi-tenancy."""
        async with engine.begin() as conn:
            if conn.dialect.name != "sqlite":
                return

            for table_name, index_name in (
                ("profiles", "ix_profiles_user_id"),
                ("interviews", "ix_interviews_user_id"),
            ):
                res = await conn.execute(text(f"PRAGMA table_info({table_name})"))
                columns = {row[1] for row in res.fetchall()}
                if columns and "user_id" not in columns:
                    await conn.execute(
                        text(
                            f"ALTER TABLE {table_name} "
                            "ADD COLUMN user_id TEXT NOT NULL DEFAULT 'dev-local'"
                        )
                    )
                    logger.info("Migrated legacy SQLite table=%s to include user_id", table_name)
                if columns:
                    await conn.execute(
                        text(
                            f"CREATE INDEX IF NOT EXISTS {index_name} "
                            f"ON {table_name} (user_id)"
                        )
                    )

    async def init(self) -> None:
        engine = await self._ensure_engine(clear_cache_on_switch=True)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await self._ensure_legacy_sqlite_columns(engine)

        assert self._session_factory is not None
        skipped_profiles = 0
        skipped_interviews = 0

        async with self._session_factory() as db:
            profile_rows = (
                await db.execute(
                    select(ProfileRow)
                    .order_by(ProfileRow.created_at.asc())
                )
            ).scalars().all()

            dirty = False
            for row in profile_rows:
                try:
                    profile = CandidateProfile.model_validate_json(row.payload)
                except Exception as exc:
                    skipped_profiles += 1
                    logger.warning("Skipping corrupted profile row id=%s: %s", row.id, exc)
                    continue
                if sanitize_profile_projects(profile):
                    row.payload = profile.model_dump_json()
                    dirty = True
                owner_id = row.user_id or profile.user_id or "dev-local"
                profile.user_id = owner_id
                self._profiles[profile.id] = profile
                self._profile_owners[profile.id] = owner_id

            interview_rows = (
                await db.execute(
                    select(InterviewRow)
                    .order_by(InterviewRow.updated_at.asc())
                )
            ).scalars().all()

            for row in interview_rows:
                try:
                    session = InterviewSession.model_validate_json(row.payload)
                except Exception as exc:
                    skipped_interviews += 1
                    logger.warning("Skipping corrupted interview row id=%s: %s", row.id, exc)
                    continue
                if session.current_question and _STORE_CTRL_RE.search(session.current_question):
                    session.current_question = _STORE_CTRL_RE.sub(
                        "", session.current_question
                    ).strip()
                    row.payload = session.model_dump_json()
                    dirty = True
                owner_id = row.user_id or session.user_id or "dev-local"
                session.user_id = owner_id
                self._sessions[session.id] = session
                self._session_owners[session.id] = owner_id
                if session.gateway_session_id:
                    self._gateway_map[session.gateway_session_id] = session.id

            if dirty:
                await db.commit()

        await self.bus.start()
        logger.info(
            "Store initialized url=%s profiles=%d interviews=%d skipped_profiles=%d skipped_interviews=%d",
            redact_database_url(self._active_url),
            len(self._profiles),
            len(self._sessions),
            skipped_profiles,
            skipped_interviews,
        )

    async def close(self) -> None:
        await self.bus.close_all()
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None
            self._active_url = None

    def _profile_user_id(self, profile: CandidateProfile, user_id: str | None = None) -> str:
        return user_id or getattr(profile, "user_id", None) or self._profile_owners.get(profile.id, "dev-local")

    def _session_user_id(self, session: InterviewSession, user_id: str | None = None) -> str:
        return user_id or getattr(session, "user_id", None) or self._session_owners.get(session.id, "dev-local")

    async def save_profile(
        self, profile: CandidateProfile, user_id: str | None = None
    ) -> CandidateProfile:
        await self._ensure_engine()
        assert self._session_factory is not None
        effective_user_id = self._profile_user_id(profile, user_id=user_id)
        profile.user_id = effective_user_id
        async with self._session_factory() as db:
            await db.merge(
                ProfileRow(
                    id=profile.id,
                    user_id=effective_user_id,
                    payload=profile.model_dump_json(),
                    created_at=profile.created_at,
                )
            )
            await db.commit()
        self._profiles[profile.id] = profile
        self._profile_owners[profile.id] = effective_user_id
        return profile

    def get_profile(self, profile_id: str) -> CandidateProfile | None:
        return self._profiles.get(profile_id)

    async def aget_profile(self, profile_id: str) -> CandidateProfile | None:
        cached = self._profiles.get(profile_id)
        if cached is not None:
            return cached
        await self._ensure_engine()
        assert self._session_factory is not None
        async with self._session_factory() as db:
            row = await db.get(ProfileRow, profile_id)
            if row is None:
                return None
            try:
                profile = CandidateProfile.model_validate_json(row.payload)
            except Exception as exc:
                logger.warning("Corrupted profile row id=%s: %s", profile_id, exc)
                return None
            owner_id = row.user_id or profile.user_id or "dev-local"
            profile.user_id = owner_id
            self._profiles[profile.id] = profile
            self._profile_owners[profile.id] = owner_id
            return profile

    def list_profiles(self, user_id: str | None = None) -> list[CandidateProfile]:
        profiles = self._profiles.values()
        if user_id is not None:
            profiles = [
                p
                for p in profiles
                if (self._profile_owners.get(p.id) or p.user_id or "dev-local") == user_id
            ]
        return sorted(profiles, key=lambda p: p.created_at, reverse=True)

    async def alist_profiles(self, user_id: str | None = None) -> list[CandidateProfile]:
        await self._ensure_engine()
        assert self._session_factory is not None
        stmt = select(ProfileRow).order_by(ProfileRow.created_at.desc())
        if user_id is not None:
            stmt = stmt.where(ProfileRow.user_id == user_id)
        async with self._session_factory() as db:
            rows = (await db.execute(stmt)).scalars().all()
        results: list[CandidateProfile] = []
        for row in rows:
            try:
                profile = CandidateProfile.model_validate_json(row.payload)
            except Exception as exc:
                logger.warning("Corrupted profile row id=%s: %s", row.id, exc)
                continue
            owner_id = row.user_id or profile.user_id or "dev-local"
            profile.user_id = owner_id
            self._profiles[profile.id] = profile
            self._profile_owners[profile.id] = owner_id
            results.append(profile)
        return results

    async def save_session(
        self, session: InterviewSession, user_id: str | None = None
    ) -> InterviewSession:
        await self._ensure_engine()
        assert self._session_factory is not None
        session.updated_at = utc_now_iso()
        effective_user_id = self._session_user_id(session, user_id=user_id)
        session.user_id = effective_user_id
        async with self._session_factory() as db:
            await db.merge(
                InterviewRow(
                    id=session.id,
                    user_id=effective_user_id,
                    gateway_session_id=session.gateway_session_id,
                    payload=session.model_dump_json(),
                    updated_at=session.updated_at,
                )
            )
            await db.commit()
        self._sessions[session.id] = session
        self._session_owners[session.id] = effective_user_id
        if session.gateway_session_id:
            self._gateway_map[session.gateway_session_id] = session.id
        return session

    def get_session(self, interview_id: str) -> InterviewSession | None:
        return self._sessions.get(interview_id)

    async def aget_session(self, interview_id: str) -> InterviewSession | None:
        await self._ensure_engine()
        assert self._session_factory is not None
        cached = self._sessions.get(interview_id)
        async with self._session_factory() as db:
            if cached is not None:
                db_updated_at = (
                    await db.execute(
                        select(InterviewRow.updated_at).where(InterviewRow.id == interview_id)
                    )
                ).scalar_one_or_none()
                if db_updated_at == cached.updated_at:
                    return cached
            row = await db.get(InterviewRow, interview_id)
            if row is None:
                self._sessions.pop(interview_id, None)
                return None
            try:
                session = InterviewSession.model_validate_json(row.payload)
            except Exception as exc:
                logger.warning("Corrupted interview row id=%s: %s", interview_id, exc)
                return None
            owner_id = row.user_id or session.user_id or "dev-local"
            session.user_id = owner_id
            self._sessions[session.id] = session
            self._session_owners[session.id] = owner_id
            if session.gateway_session_id:
                self._gateway_map[session.gateway_session_id] = session.id
            return session

    def get_by_gateway_session(self, gateway_session_id: str) -> InterviewSession | None:
        iid = self._gateway_map.get(gateway_session_id)
        return self._sessions.get(iid) if iid else None

    async def aget_by_gateway_session(
        self, gateway_session_id: str
    ) -> InterviewSession | None:
        cached = self.get_by_gateway_session(gateway_session_id)
        if cached is not None:
            return cached
        await self._ensure_engine()
        assert self._session_factory is not None
        async with self._session_factory() as db:
            row = (
                await db.execute(
                    select(InterviewRow).where(
                        InterviewRow.gateway_session_id == gateway_session_id
                    )
                )
            ).scalars().first()
            if row is None:
                return None
            try:
                session = InterviewSession.model_validate_json(row.payload)
            except Exception as exc:
                logger.warning(
                    "Corrupted interview row gateway_session_id=%s: %s",
                    gateway_session_id,
                    exc,
                )
                return None
            owner_id = row.user_id or session.user_id or "dev-local"
            session.user_id = owner_id
            self._sessions[session.id] = session
            self._session_owners[session.id] = owner_id
            if session.gateway_session_id:
                self._gateway_map[session.gateway_session_id] = session.id
            return session

    async def bind_gateway_session(
        self, interview_id: str, gateway_session_id: str
    ) -> InterviewSession | None:
        async with self.get_session_lock(interview_id):
            session = await self.aget_session(interview_id)
            if not session:
                return None
            session.gateway_session_id = gateway_session_id
            self._gateway_map[gateway_session_id] = interview_id
            await self.save_session(session)
            return session

    def list_sessions(self, user_id: str | None = None) -> list[InterviewSession]:
        sessions = self._sessions.values()
        if user_id is not None:
            sessions = [
                s
                for s in sessions
                if (self._session_owners.get(s.id) or s.user_id or "dev-local") == user_id
            ]
        return sorted(sessions, key=lambda s: s.updated_at, reverse=True)

    async def alist_sessions(self, user_id: str | None = None) -> list[InterviewSession]:
        await self._ensure_engine()
        assert self._session_factory is not None
        stmt = select(InterviewRow).order_by(InterviewRow.updated_at.desc())
        if user_id is not None:
            stmt = stmt.where(InterviewRow.user_id == user_id)
        async with self._session_factory() as db:
            rows = (await db.execute(stmt)).scalars().all()
        results: list[InterviewSession] = []
        for row in rows:
            try:
                session = InterviewSession.model_validate_json(row.payload)
            except Exception as exc:
                logger.warning("Corrupted interview row id=%s: %s", row.id, exc)
                continue
            owner_id = row.user_id or session.user_id or "dev-local"
            session.user_id = owner_id
            self._sessions[session.id] = session
            self._session_owners[session.id] = owner_id
            if session.gateway_session_id:
                self._gateway_map[session.gateway_session_id] = session.id
            results.append(session)
        return results


store = InterviewStore()

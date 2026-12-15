from __future__ import annotations

import asyncio
import re
import aiosqlite
from typing import Any
from fastapi import WebSocket

from backend.config import settings
from backend.models import CandidateProfile, InterviewSession, utc_now_iso
from backend.services.resume_analyzer import sanitize_profile_projects

_STORE_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\uf000-\uf8ff]+")


class SessionEventBus:
    """Broadcasts live interview events (from Voice Gateway or REST turns) to UI WebSocket subscribers."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[WebSocket]] = {}
        self._global_subscribers: set[WebSocket] = set()
        self._lock = asyncio.Lock()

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

    async def publish(self, interview_id: str, payload: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._subscribers.get(interview_id, set())) + list(
                self._global_subscribers
            )
        stale: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        if stale:
            async with self._lock:
                subs = self._subscribers.get(interview_id)
                for ws in stale:
                    if subs:
                        subs.discard(ws)
                    self._global_subscribers.discard(ws)


class InterviewStore:
    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or settings.database_path
        self._profiles: dict[str, CandidateProfile] = {}
        self._sessions: dict[str, InterviewSession] = {}
        self._gateway_map: dict[str, str] = {}  # gateway_session_id -> interview_id
        self.bus = SessionEventBus()

    async def init(self) -> None:
        if self.db_path != ":memory:" and "/" in self.db_path:
            from pathlib import Path
            Path(self.db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS interviews (
                    id TEXT PRIMARY KEY,
                    gateway_session_id TEXT,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            await db.commit()

            async with db.execute("SELECT payload FROM profiles") as cur:
                async for (payload,) in cur:
                    profile = CandidateProfile.model_validate_json(payload)
                    if sanitize_profile_projects(profile):
                        await db.execute(
                            "UPDATE profiles SET payload = ? WHERE id = ?",
                            (profile.model_dump_json(), profile.id),
                        )
                    self._profiles[profile.id] = profile

            async with db.execute("SELECT payload FROM interviews") as cur:
                async for (payload,) in cur:
                    session = InterviewSession.model_validate_json(payload)
                    if session.current_question and _STORE_CTRL_RE.search(session.current_question):
                        session.current_question = _STORE_CTRL_RE.sub("", session.current_question).strip()
                        await db.execute(
                            "UPDATE interviews SET payload = ? WHERE id = ?",
                            (session.model_dump_json(), session.id),
                        )
                    self._sessions[session.id] = session
                    if session.gateway_session_id:
                        self._gateway_map[session.gateway_session_id] = session.id
            await db.commit()

    async def save_profile(self, profile: CandidateProfile) -> CandidateProfile:
        self._profiles[profile.id] = profile
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO profiles (id, payload, created_at)
                VALUES (?, ?, ?)
                """,
                (profile.id, profile.model_dump_json(), profile.created_at),
            )
            await db.commit()
        return profile

    def get_profile(self, profile_id: str) -> CandidateProfile | None:
        return self._profiles.get(profile_id)

    def list_profiles(self) -> list[CandidateProfile]:
        return sorted(
            self._profiles.values(), key=lambda p: p.created_at, reverse=True
        )

    async def save_session(self, session: InterviewSession) -> InterviewSession:
        session.updated_at = utc_now_iso()
        self._sessions[session.id] = session
        if session.gateway_session_id:
            self._gateway_map[session.gateway_session_id] = session.id
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO interviews (id, gateway_session_id, payload, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    session.id,
                    session.gateway_session_id,
                    session.model_dump_json(),
                    session.updated_at,
                ),
            )
            await db.commit()
        return session

    def get_session(self, interview_id: str) -> InterviewSession | None:
        return self._sessions.get(interview_id)

    def get_by_gateway_session(self, gateway_session_id: str) -> InterviewSession | None:
        iid = self._gateway_map.get(gateway_session_id)
        return self._sessions.get(iid) if iid else None

    async def bind_gateway_session(
        self, interview_id: str, gateway_session_id: str
    ) -> InterviewSession | None:
        session = self._sessions.get(interview_id)
        if not session:
            return None
        session.gateway_session_id = gateway_session_id
        self._gateway_map[gateway_session_id] = interview_id
        await self.save_session(session)
        return session

    def list_sessions(self) -> list[InterviewSession]:
        return sorted(
            self._sessions.values(), key=lambda s: s.updated_at, reverse=True
        )


store = InterviewStore()

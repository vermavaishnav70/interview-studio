from __future__ import annotations

import asyncio
import json
import logging
import random
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx
import websockets

from backend.config import settings
from backend.models import InterviewTurn
from backend.services.interview_orchestrator import (
    build_default_rounds,
    build_opening_question,
    record_interruption_on_session,
    stream_interviewer_response,
)
from backend.services.report_generator import generate_assessment_report
from backend.store import store
from backend.telemetry import record_voice_error

logger = logging.getLogger(__name__)

_MAX_SEEN_TURNS = 4096
_MAX_ENDED_SESSIONS = 1024
_MAX_SEQ_ENTRIES = 1024


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_frame(raw: Any) -> dict[str, Any] | None:
    """Safely decode an incoming WebSocket frame into a JSON object, or return None if malformed."""
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            logger.warning("Ignoring non-UTF8 binary frame from Voice Gateway")
            return None
    if not isinstance(raw, str):
        logger.warning("Ignoring unexpected frame type from Voice Gateway: %s", type(raw).__name__)
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Ignoring malformed JSON frame from Voice Gateway: %s", exc)
        return None
    if not isinstance(parsed, dict):
        logger.warning("Ignoring non-object JSON frame from Voice Gateway: %s", type(parsed).__name__)
        return None
    return parsed


class VoiceGatewayAgent:
    """Connects to Voice Gateway using its documented v1 JSON protocol."""

    def __init__(self) -> None:
        self.connected = False
        self.last_error = ""
        self.heartbeat_interval_s = 10.0
        self._stop = asyncio.Event()
        self._connection: Any = None
        self._seq: dict[str, int] = {}
        self._active_tasks: dict[str, tuple[str, asyncio.Task[None]]] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._spoken_text: dict[tuple[str, str], list[str]] = {}
        self._seen_turns: set[tuple[str, str]] = set()
        self._seen_turns_order: deque[tuple[str, str]] = deque()
        self._ended_gateway_sessions: set[str] = set()
        self._finalized_report_sessions: set[str] = set()

    def stop(self) -> None:
        self._stop.set()

    def _track_bg_task(self, task: asyncio.Task[Any]) -> None:
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _record_seen_turn(self, dedupe: tuple[str, str]) -> None:
        if dedupe in self._seen_turns:
            return
        self._seen_turns.add(dedupe)
        self._seen_turns_order.append(dedupe)
        while len(self._seen_turns_order) > _MAX_SEEN_TURNS:
            oldest = self._seen_turns_order.popleft()
            self._seen_turns.discard(oldest)

    def _cleanup_gateway_state(self, gateway_id: str) -> None:
        self._seq.pop(f"{gateway_id}:outbound", None)
        self._seen_turns = {pair for pair in self._seen_turns if pair[0] != gateway_id}
        self._seen_turns_order = deque(
            pair for pair in self._seen_turns_order if pair[0] != gateway_id
        )
        self._spoken_text = {k: v for k, v in self._spoken_text.items() if k[0] != gateway_id}
        self._ended_gateway_sessions.discard(gateway_id)
        self._finalized_report_sessions.discard(gateway_id)

    async def shutdown(self) -> None:
        """Stop the agent loop, close the socket, and cancel any in-flight session/report tasks."""
        self._stop.set()
        connection = self._connection
        if connection is not None:
            try:
                await connection.close()
            except Exception as exc:
                logger.debug("Error closing Voice Gateway websocket during shutdown: %s", exc)
            self._connection = None
        self.connected = False

        tasks_to_cancel: list[asyncio.Task[Any]] = []
        for _, task in list(self._active_tasks.values()):
            if not task.done():
                task.cancel()
                tasks_to_cancel.append(task)
        self._active_tasks.clear()

        for task in list(self._bg_tasks):
            if not task.done():
                task.cancel()
                tasks_to_cancel.append(task)
        self._bg_tasks.clear()

        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

    async def reconnect(self) -> None:
        """Close the current socket so the loop reconnects with updated settings."""
        self._stop.clear()
        connection = self._connection
        if connection is not None:
            try:
                await connection.close()
            except Exception as exc:
                logger.debug("Error closing Voice Gateway websocket during reconnect: %s", exc)

    def _frame(self, kind: str, session_id: str | None = None, **payload: Any) -> dict[str, Any]:
        frame: dict[str, Any] = {
            "v": 1, "type": kind, "event_id": f"evt-{uuid.uuid4().hex}",
            "agent_id": settings.voice_gateway_agent_id, "timestamp": now(),
        }
        if session_id:
            key = f"{session_id}:outbound"
            if len(self._seq) >= _MAX_SEQ_ENTRIES and key not in self._seq:
                active_keys = {f"{gid}:outbound" for gid in self._active_tasks}
                evictable = next((k for k in self._seq if k not in active_keys), None)
                if evictable is not None:
                    self._seq.pop(evictable, None)
            self._seq[key] = self._seq.get(key, 0) + 1
            frame.update(session_id=session_id, seq=self._seq[key])
        frame.update(payload)
        return frame

    async def send(self, kind: str, session_id: str | None = None, **payload: Any) -> bool:
        connection = self._connection
        if connection is None:
            return False
        try:
            await connection.send(json.dumps(self._frame(kind, session_id, **payload)))
            return True
        except Exception as exc:
            record_voice_error("send_error")
            logger.warning("Failed to send Voice Gateway frame type=%s session_id=%s: %s", kind, session_id, exc)
            return False

    async def run_forever(self) -> None:
        delay = 0.5
        fatal = {"unsupported_version", "agent_id_mismatch"}
        while not self._stop.is_set() and settings.voice_gateway_enabled:
            try:
                async with websockets.connect(
                    settings.voice_gateway_ws_url,
                    additional_headers={"Authorization": f"Bearer {settings.voice_gateway_agent_key}"},
                    open_timeout=8,
                    ping_interval=20,
                    ping_timeout=15,
                    close_timeout=5,
                ) as ws:
                    self._connection = ws
                    await ws.send(json.dumps({
                        "type": "agent.hello", "agent_id": settings.voice_gateway_agent_id,
                        "instance_id": f"interview-platform-{uuid.uuid4().hex[:8]}",
                        "v": 1, "timestamp": now(),
                    }))
                    raw_first = await asyncio.wait_for(ws.recv(), timeout=10)
                    first = _parse_frame(raw_first)
                    if first is None:
                        raise ConnectionError("Gateway sent malformed handshake frame")
                    if first.get("type") == "agent.rejected":
                        code = str(first.get("code", ""))
                        self.last_error = str(first.get("message", code))
                        record_voice_error(code or "agent_rejected")
                        logger.error("Voice Gateway rejected agent code=%s message=%s", code, self.last_error)
                        if code in fatal:
                            return
                        raise ConnectionError(self.last_error)
                    if first.get("type") != "agent.ready":
                        raise ConnectionError("Gateway did not complete agent.ready handshake")
                    try:
                        hb = float(first.get("heartbeat_interval_s", 10))
                        self.heartbeat_interval_s = max(1.0, min(120.0, hb))
                    except (TypeError, ValueError):
                        self.heartbeat_interval_s = 10.0
                    self.connected, self.last_error, delay = True, "", 0.5
                    logger.info(
                        "Connected to Voice Gateway url=%s agent_id=%s heartbeat_s=%.1f",
                        settings.voice_gateway_ws_url,
                        settings.voice_gateway_agent_id,
                        self.heartbeat_interval_s,
                    )
                    async for message in ws:
                        if self._stop.is_set():
                            break
                        event = _parse_frame(message)
                        if event is None:
                            continue
                        try:
                            await self._handle(event)
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            record_voice_error("event_handle_error")
                            logger.exception(
                                "Unhandled error processing Voice Gateway event type=%s: %s",
                                event.get("type"),
                                exc,
                            )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = str(exc)
                close_code = getattr(getattr(exc, "rcvd", None), "code", None)
                record_voice_error(f"ws_close_{close_code}" if close_code is not None else "connection_error")
                logger.warning(
                    "Voice Gateway connection closed/failed close_code=%s error=%s",
                    close_code,
                    self.last_error,
                )
                if close_code in {4400, 4401, 4403}:
                    logger.error("Stopping Voice Gateway reconnect loop due to fatal close_code=%s", close_code)
                    return
            finally:
                self.connected = False
                self._connection = None
            if not self._stop.is_set():
                jitter = random.uniform(0.0, min(0.5, delay * 0.25))
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=delay + jitter)
                except asyncio.TimeoutError:
                    pass
                delay = min(15.0, delay * 2)

    async def _resolve_session(self, event: dict[str, Any]) -> Any:
        gateway_id = str(event.get("session_id") or "").strip()
        if not gateway_id:
            logger.warning("Ignoring session.started frame missing session_id")
            return None
        session = await store.aget_by_gateway_session(gateway_id)
        config = event.get("agent_config") if isinstance(event.get("agent_config"), dict) else {}
        interview_id = str(config.get("interview_id") or "").strip()
        profile_id = str(config.get("profile_id") or "").strip()
        if session is None and interview_id:
            session = await store.aget_session(interview_id)
        if session is None:
            profile = await store.aget_profile(profile_id) if profile_id else None
            if (
                profile is None
                and not settings.auth_enabled
                and not interview_id
                and not profile_id
            ):
                profiles = store.list_profiles()
                profile = profiles[0] if profiles else None
            if profile is None:
                return None
            from backend.models import InterviewSession
            session = InterviewSession(
                id=f"int-{uuid.uuid4().hex[:10]}",
                user_id=profile.user_id,
                profile_id=profile.id,
                profile=profile,
                rounds=build_default_rounds(profile),
            )
            opening = build_opening_question(session)
            session.turns.append(opening)
            await store.save_session(session)
        await store.bind_gateway_session(session.id, gateway_id)
        checkpoint = event.get("checkpoint") if isinstance(event.get("checkpoint"), dict) else {}
        if event.get("resumed"):
            if checkpoint.get("round_index") is not None and session.rounds:
                try:
                    idx = int(checkpoint["round_index"])
                    session.current_round_index = max(0, min(idx, len(session.rounds) - 1))
                except (TypeError, ValueError):
                    pass
            if checkpoint.get("warning_count") is not None:
                try:
                    session.warning_count = max(0, int(checkpoint["warning_count"]))
                except (TypeError, ValueError):
                    pass
            await store.save_session(session)
        return session

    async def _handle(self, event: dict[str, Any]) -> None:
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        gateway_id = str(event.get("session_id") or "").strip() or None
        if kind == "heartbeat.ping":
            await self.send("heartbeat.pong", nonce=event.get("nonce"))
            return
        if kind == "session.started":
            session = await self._resolve_session(event)
            if session:
                await store.bus.publish(session.id, {"type": "voice.session", "connected": True})
            return
        if not gateway_id:
            return
        session = await store.aget_by_gateway_session(gateway_id)
        if not session:
            return
        if kind == "transcript.partial":
            # Keep partial ASR transcripts in-memory & broadcast live; avoid hammering SQLite on every partial token.
            session.live_partial_transcript = str(event.get("text", ""))
            await store.bus.publish(session.id, {"type": "transcript.partial", "text": session.live_partial_transcript})
        elif kind == "transcript.final":
            turn_id = str(event.get("turn_id", ""))
            dedupe = (gateway_id, turn_id)
            if not turn_id or dedupe in self._seen_turns:
                return
            if session.status == "completed":
                if gateway_id not in self._ended_gateway_sessions:
                    reason = session.ended_reason or "interview_completed"
                    if len(self._ended_gateway_sessions) >= _MAX_ENDED_SESSIONS:
                        self._ended_gateway_sessions.clear()
                    self._ended_gateway_sessions.add(gateway_id)
                    await self.send("session.ended", gateway_id, reason=reason)
                    await store.bus.publish(session.id, {"type": "voice.session", "connected": False, "reason": reason})
                return
            self._record_seen_turn(dedupe)
            active = self._active_tasks.get(gateway_id)
            if active is not None:
                _, old_task = active
                if not old_task.done():
                    old_task.cancel()
                    try:
                        await old_task
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        pass
            task = asyncio.create_task(self._process_final(session, gateway_id, turn_id, str(event.get("text", ""))))
            self._active_tasks[gateway_id] = (turn_id, task)
        elif kind == "user.interrupted":
            turn_id = str(event.get("turn_id", ""))
            key = (gateway_id, turn_id)
            active = self._active_tasks.get(gateway_id)
            if active is not None and session.status != "completed":
                active_turn_id, task = active
                if (not turn_id or active_turn_id == turn_id) and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        pass
            if session.status == "completed" and gateway_id not in self._ended_gateway_sessions:
                if len(self._ended_gateway_sessions) >= _MAX_ENDED_SESSIONS:
                    self._ended_gateway_sessions.clear()
                self._ended_gateway_sessions.add(gateway_id)
                reason = session.ended_reason or "interview_completed"
                await self.send("session.ended", gateway_id, reason=reason)
            heard = str(event.get("heard_text", "")).strip()
            async with store.get_session_lock(session.id):
                updated = record_interruption_on_session(session, heard)
                if updated is None and heard and session.rounds:
                    active_round = session.rounds[session.current_round_index]
                    session.turns.append(
                        InterviewTurn(
                            turn_id=f"reply-{turn_id or uuid.uuid4().hex[:8]}",
                            speaker="interviewer",
                            round_type=active_round.round_type,
                            interviewer_name=active_round.interviewer_name,
                            text=heard,
                            heard_text=heard,
                            interrupted=True,
                            adaptation_type="follow_up_probe",
                            adaptation_reason="Candidate barged in; retained only the words confirmed as heard by the gateway.",
                            topic_tag="voice_interruption",
                        )
                    )
                await store.save_session(session)
            self._spoken_text.pop(key, None)
            await store.bus.publish(session.id, {"type": "user.interrupted", "heard_text": heard})
        elif kind == "playback.finished":
            await store.bus.publish(session.id, {"type": "playback.finished", "turn_id": event.get("turn_id")})
        elif kind == "session.ended":
            active = self._active_tasks.pop(gateway_id, None)
            if active is not None and not active[1].done():
                active[1].cancel()
            session.live_partial_transcript = ""
            if session.turns and session.status != "completed":
                try:
                    session.report = await generate_assessment_report(session)
                except Exception as exc:
                    logger.warning("Failed to generate report on session.ended interview=%s: %s", session.id, exc)
            await store.save_session(session)
            await store.bus.publish(session.id, {"type": "voice.session", "connected": False})
            self._cleanup_gateway_state(gateway_id)

    async def _process_final(self, session: Any, gateway_id: str, turn_id: str, text: str) -> None:
        key = (gateway_id, turn_id)
        spoken: list[str] = []
        self._spoken_text[key] = spoken
        try:
            async with store.get_session_lock(session.id):
                await store.bus.publish(session.id, {"type": "transcript.final", "text": text})
                chunks: list[str] = []
                send_failed = False
                async for sentence in stream_interviewer_response(session, text, turn_id=turn_id):
                    chunks.append(sentence)
                    spoken.append(sentence)
                    ok = await self.send("speak", gateway_id, turn_id=turn_id, text=sentence, final=False)
                    if self._connection is not None and not ok:
                        send_failed = True
                        break
                    await store.bus.publish(session.id, {"type": "interviewer.chunk", "text": sentence})
                if send_failed:
                    return
                await store.save_session(session)
                final_ok = await self.send("speak", gateway_id, turn_id=turn_id, text="", final=True, checkpoint={
                    "interview_id": session.id,
                    "round_index": session.current_round_index,
                    "warning_count": session.warning_count,
                    "ended_reason": session.ended_reason,
                    "history": [{"role": t.speaker, "text": t.heard_text or t.text} for t in session.turns[-20:]],
                    "turn_count": len(session.turns),
                })
                if self._connection is not None and not final_ok:
                    return
                await store.bus.publish(session.id, {"type": "interviewer.final", "text": " ".join(chunks)})
                if session.status == "completed":
                    reason = session.ended_reason or "interview_completed"
                    if gateway_id not in self._ended_gateway_sessions:
                        if len(self._ended_gateway_sessions) >= _MAX_ENDED_SESSIONS:
                            self._ended_gateway_sessions.clear()
                        self._ended_gateway_sessions.add(gateway_id)
                        # Send session.ended BEFORE generating the LLM report so an interruption
                        # during report generation can never cancel session shutdown on the gateway.
                        await self.send("session.ended", gateway_id, reason=reason)
                        self._seq.pop(f"{gateway_id}:outbound", None)

                    if gateway_id not in self._finalized_report_sessions:
                        self._finalized_report_sessions.add(gateway_id)

                        async def _finalize_report_and_notify() -> None:
                            try:
                                async with store.get_session_lock(session.id):
                                    if session.report is None:
                                        session.report = await generate_assessment_report(session)
                                        await store.save_session(session)
                            except asyncio.CancelledError:
                                raise
                            except Exception as exc:
                                logger.warning(
                                    "Background report generation failed interview=%s: %s",
                                    session.id,
                                    exc,
                                )
                            await store.bus.publish(
                                session.id, {"type": "voice.session", "connected": False, "reason": reason}
                            )

                        self._track_bg_task(asyncio.create_task(_finalize_report_and_notify()))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            record_voice_error("agent_turn_error")
            logger.exception("Error processing final transcript interview=%s turn_id=%s", session.id, turn_id)
            await self.send("error", gateway_id, code="agent_turn_error", message=str(exc)[:300], retryable=True, turn_id=turn_id)
        finally:
            active = self._active_tasks.get(gateway_id)
            if active is not None and active[0] == turn_id:
                self._active_tasks.pop(gateway_id, None)
            self._spoken_text.pop(key, None)


agent = VoiceGatewayAgent()


async def gateway_status() -> dict[str, Any]:
    result: dict[str, Any] = {
        "enabled": settings.voice_gateway_enabled,
        "connected": agent.connected,
        "agent_id": settings.voice_gateway_agent_id,
        "last_error": agent.last_error,
        "gateway_reachable": False,
        "registered": False,
    }
    if not settings.voice_gateway_enabled:
        return result
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            response = await client.get(f"{settings.voice_gateway_http_url.rstrip('/')}/api/agents")
            response.raise_for_status()
            body = response.json()
        agents = body.get("agents", []) if isinstance(body, dict) else body
        result["gateway_reachable"] = True
        if isinstance(agents, list):
            result["registered"] = any(
                isinstance(a, dict)
                and a.get("agent_id") == settings.voice_gateway_agent_id
                and a.get("connected")
                for a in agents
            )
    except Exception as exc:
        result["last_error"] = result["last_error"] or str(exc)
    return result


async def gateway_proxy(method: str, path: str, *, json_body: dict[str, Any] | None = None,
                        token: str | None = None) -> httpx.Response:
    base_url = settings.voice_gateway_http_url.rstrip("/")
    if token:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" and host not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError(
                "Remote Voice Gateway requests carrying credentials must use https://"
            )
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(timeout=20) as client:
        return await client.request(method, f"{base_url}{path}", json=json_body, headers=headers)

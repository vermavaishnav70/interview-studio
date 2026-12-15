from __future__ import annotations

import asyncio
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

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


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VoiceGatewayAgent:
    """Connects to Voice Gateway using its documented v1 JSON protocol."""

    def __init__(self) -> None:
        self.connected = False
        self.last_error = ""
        self.heartbeat_interval_s = 10.0
        self._stop = asyncio.Event()
        self._connection: Any = None
        self._seq: dict[str, int] = {}
        self._tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._spoken_text: dict[tuple[str, str], list[str]] = {}
        self._seen_turns: set[tuple[str, str]] = set()
        self._ended_gateway_sessions: set[str] = set()

    def stop(self) -> None:
        self._stop.set()

    async def reconnect(self) -> None:
        """Close the current socket so the loop reconnects with updated settings."""
        connection = self._connection
        if connection is not None:
            await connection.close()

    def _frame(self, kind: str, session_id: str | None = None, **payload: Any) -> dict[str, Any]:
        frame: dict[str, Any] = {
            "v": 1, "type": kind, "event_id": f"evt-{uuid.uuid4().hex}",
            "agent_id": settings.voice_gateway_agent_id, "timestamp": now(),
        }
        if session_id:
            key = f"{session_id}:outbound"
            self._seq[key] = self._seq.get(key, 0) + 1
            frame.update(session_id=session_id, seq=self._seq[key])
        frame.update(payload)
        return frame

    async def send(self, kind: str, session_id: str | None = None, **payload: Any) -> None:
        if self._connection is not None:
            await self._connection.send(json.dumps(self._frame(kind, session_id, **payload)))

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
                ) as ws:
                    self._connection = ws
                    await ws.send(json.dumps({
                        "type": "agent.hello", "agent_id": settings.voice_gateway_agent_id,
                        "instance_id": f"interview-platform-{uuid.uuid4().hex[:8]}",
                        "v": 1, "timestamp": now(),
                    }))
                    first = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
                    if first.get("type") == "agent.rejected":
                        code = str(first.get("code", ""))
                        self.last_error = str(first.get("message", code))
                        if code in fatal:
                            return
                        raise ConnectionError(self.last_error)
                    if first.get("type") != "agent.ready":
                        raise ConnectionError("Gateway did not complete agent.ready handshake")
                    self.heartbeat_interval_s = float(first.get("heartbeat_interval_s", 10))
                    self.connected, self.last_error, delay = True, "", 0.5
                    async for message in ws:
                        if self._stop.is_set():
                            break
                        await self._handle(json.loads(message))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = str(exc)
                close_code = getattr(getattr(exc, "rcvd", None), "code", None)
                if close_code in {4400, 4401, 4403}:
                    return
            finally:
                self.connected = False
                self._connection = None
            if not self._stop.is_set():
                await asyncio.sleep(delay)
                delay = min(8.0, delay * 2)

    async def _resolve_session(self, event: dict[str, Any]) -> Any:
        gateway_id = event["session_id"]
        session = store.get_by_gateway_session(gateway_id)
        config = event.get("agent_config") or {}
        interview_id = config.get("interview_id")
        if session is None and interview_id:
            session = store.get_session(str(interview_id))
        if session is None:
            profile = store.get_profile(str(config.get("profile_id", "")))
            profile = profile or (store.list_profiles()[0] if store.list_profiles() else None)
            if profile is None:
                return None
            from backend.models import InterviewSession
            session = InterviewSession(
                id=f"int-{uuid.uuid4().hex[:10]}", profile_id=profile.id, profile=profile,
                rounds=build_default_rounds(profile),
            )
            opening = build_opening_question(session)
            session.turns.append(opening)
            await store.save_session(session)
        await store.bind_gateway_session(session.id, gateway_id)
        checkpoint = event.get("checkpoint") or {}
        if event.get("resumed"):
            if checkpoint.get("round_index") is not None:
                session.current_round_index = min(int(checkpoint["round_index"]), len(session.rounds) - 1)
            if checkpoint.get("warning_count") is not None:
                session.warning_count = int(checkpoint["warning_count"])
            await store.save_session(session)
        return session

    async def _handle(self, event: dict[str, Any]) -> None:
        kind, gateway_id = event.get("type"), event.get("session_id")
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
        session = store.get_by_gateway_session(gateway_id)
        if not session:
            return
        if kind == "transcript.partial":
            session.live_partial_transcript = str(event.get("text", ""))
            await store.save_session(session)
            await store.bus.publish(session.id, {"type": "transcript.partial", "text": session.live_partial_transcript})
        elif kind == "transcript.final":
            turn_id = str(event.get("turn_id", ""))
            dedupe = (gateway_id, turn_id)
            if not turn_id or dedupe in self._seen_turns or session.status == "completed":
                return
            self._seen_turns.add(dedupe)
            key = (gateway_id, turn_id)
            old = self._tasks.get(key)
            if old and not old.done():
                old.cancel()
            task = asyncio.create_task(self._process_final(session, gateway_id, turn_id, str(event.get("text", ""))))
            self._tasks[key] = task
        elif kind == "user.interrupted":
            turn_id = str(event.get("turn_id", ""))
            key = (gateway_id, turn_id)
            task = self._tasks.get(key)
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            heard = str(event.get("heard_text", "")).strip()
            updated = record_interruption_on_session(session, heard)
            if updated is None and heard:
                active_round = session.rounds[session.current_round_index]
                session.turns.append(
                    InterviewTurn(
                        turn_id=f"reply-{turn_id}",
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
            session.live_partial_transcript = ""
            if session.turns and session.status != "completed":
                session.report = await generate_assessment_report(session)
            await store.save_session(session)
            await store.bus.publish(session.id, {"type": "voice.session", "connected": False})
            self._seq.pop(f"{gateway_id}:outbound", None)

    async def _process_final(self, session: Any, gateway_id: str, turn_id: str, text: str) -> None:
        key = (gateway_id, turn_id)
        spoken: list[str] = []
        self._spoken_text[key] = spoken
        try:
            await store.bus.publish(session.id, {"type": "transcript.final", "text": text})
            chunks: list[str] = []
            async for sentence in stream_interviewer_response(session, text, turn_id=turn_id):
                chunks.append(sentence)
                spoken.append(sentence)
                await self.send("speak", gateway_id, turn_id=turn_id, text=sentence, final=False)
                await store.bus.publish(session.id, {"type": "interviewer.chunk", "text": sentence})
            if session.status == "completed":
                session.report = await generate_assessment_report(session)
            await store.save_session(session)
            await self.send("speak", gateway_id, turn_id=turn_id, text="", final=True, checkpoint={
                "interview_id": session.id,
                "round_index": session.current_round_index,
                "warning_count": session.warning_count,
                "ended_reason": session.ended_reason,
                "history": [{"role": t.speaker, "text": t.heard_text or t.text} for t in session.turns[-20:]],
                "turn_count": len(session.turns),
            })
            await store.bus.publish(session.id, {"type": "interviewer.final", "text": " ".join(chunks)})
            if session.status == "completed" and gateway_id not in self._ended_gateway_sessions:
                self._ended_gateway_sessions.add(gateway_id)
                reason = session.ended_reason or "interview_completed"
                await self.send("session.ended", gateway_id, reason=reason)
                await store.bus.publish(session.id, {"type": "voice.session", "connected": False, "reason": reason})
                self._seq.pop(f"{gateway_id}:outbound", None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.send("error", gateway_id, code="agent_turn_error", message=str(exc)[:300], retryable=True, turn_id=turn_id)
        finally:
            self._tasks.pop(key, None)
            if key not in self._tasks:
                self._spoken_text.pop(key, None)


agent = VoiceGatewayAgent()


async def gateway_status() -> dict[str, Any]:
    result: dict[str, Any] = {"enabled": settings.voice_gateway_enabled, "connected": agent.connected,
                              "agent_id": settings.voice_gateway_agent_id, "last_error": agent.last_error,
                              "gateway_reachable": False, "registered": False}
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            response = await client.get(f"{settings.voice_gateway_http_url.rstrip('/')}/api/agents")
            response.raise_for_status()
            body = response.json()
        agents = body.get("agents", []) if isinstance(body, dict) else body
        result["gateway_reachable"] = True
        result["registered"] = any(a.get("agent_id") == settings.voice_gateway_agent_id and a.get("connected") for a in agents)
    except Exception as exc:
        result["last_error"] = result["last_error"] or str(exc)
    return result


async def gateway_proxy(method: str, path: str, *, json_body: dict[str, Any] | None = None,
                        token: str | None = None) -> httpx.Response:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(timeout=20) as client:
        return await client.request(method, f"{settings.voice_gateway_http_url.rstrip('/')}{path}", json=json_body, headers=headers)

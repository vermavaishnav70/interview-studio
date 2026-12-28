from __future__ import annotations

import asyncio
import ipaddress
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.auth import (
    AuthenticatedUser,
    authenticate_websocket,
    get_current_user,
    issue_ws_ticket,
    require_admin,
)
from backend.config import settings
from backend.models import CandidateProfile, InterviewSession, RoleLevel
from backend.rate_limit import enforce_llm_rate_limit, rate_limiter, ws_limiter
from backend.services.interview_orchestrator import build_default_rounds, build_opening_question, stream_interviewer_response
from backend.services.llm_client import llm_service
from backend.services.report_generator import generate_assessment_report
from backend.services.resume_analyzer import ResumeValidationError, analyze_resume_and_jd, extract_text_from_upload
from backend.store import store
from backend.telemetry import (
    configure_logging,
    reset_request_id,
    set_request_id,
    setup_telemetry,
)
from backend.voice_gateway_client.client import agent, gateway_proxy, gateway_status


configure_logging(settings.log_level, settings.log_format)
logger = logging.getLogger("backend.api")


@asynccontextmanager
async def lifespan(application: FastAPI):
    settings.validate_production_settings()
    await store.init()
    task = asyncio.create_task(agent.run_forever()) if settings.voice_gateway_enabled else None
    application.state.voice_task = task
    logger.info(
        "Interview Studio API started voice_enabled=%s llm_configured=%s cors_origins=%s",
        settings.voice_gateway_enabled,
        llm_service.is_configured,
        settings.cors_origins_list,
    )
    yield
    logger.info("Shutting down Interview Studio API")
    await agent.shutdown()
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    await rate_limiter.close()
    await store.close()


app = FastAPI(title="Interview Studio API", version="1.0.0", lifespan=lifespan)

_cors_origins = settings.cors_origins_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials="*" not in _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


_HTTPS_EXEMPT_PATHS = {"/api/health", "/api/ready"}


def _is_trusted_proxy(client_host: str | None) -> bool:
    raw = (getattr(settings, "trusted_proxy_hosts", "") or "").strip()
    if not raw or not client_host:
        return False
    host = client_host.strip().lower()
    entries = [e.strip().lower() for e in raw.split(",") if e.strip()]
    if "*" in entries or host in entries:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    for entry in entries:
        if "/" in entry:
            try:
                if ip in ipaddress.ip_network(entry, strict=False):
                    return True
            except ValueError:
                continue
    return False


def _effective_scheme(headers: Any, url_scheme: str, client_host: str | None = None) -> str:
    if _is_trusted_proxy(client_host):
        forwarded_proto = (headers.get("x-forwarded-proto") or "").strip()
        if forwarded_proto:
            first = forwarded_proto.split(",")[0].strip().lower()
            if first:
                return first
    return (url_scheme or "").lower()


def _should_enforce_https() -> bool:
    return bool(settings.enforce_https or settings.environment == "production")


@app.middleware("http")
async def https_enforcement_middleware(request: Request, call_next):
    if _should_enforce_https():
        client_host = request.client.host if request.client else None
        scheme = _effective_scheme(request.headers, request.url.scheme, client_host)
        if request.url.path not in _HTTPS_EXEMPT_PATHS and scheme != "https":
            https_url = str(request.url.replace(scheme="https"))
            return RedirectResponse(url=https_url, status_code=307)
        response = await call_next(request)
        if scheme == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response
    return await call_next(request)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    req_token = set_request_id(request_id)
    start = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - start) * 1000.0
            logger.exception(
                "request_id=%s method=%s path=%s status=500 duration_ms=%.1f",
                request_id,
                request.method,
                request.url.path,
                duration_ms,
            )
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": request_id},
                headers={"X-Request-ID": request_id},
            )
        duration_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response
    finally:
        reset_request_id(req_token)


setup_telemetry(app, settings)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", uuid.uuid4().hex[:12])
    logger.exception("Unhandled error request_id=%s path=%s: %s", request_id, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
        headers={"X-Request-ID": request_id},
    )


async def restart_voice_agent() -> None:
    if not settings.voice_gateway_enabled:
        return
    await agent.reconnect()
    task = getattr(app.state, "voice_task", None)
    if task is None or task.done():
        app.state.voice_task = asyncio.create_task(agent.run_forever())


class AnalyzeText(BaseModel):
    resume_text: str = Field(min_length=20, max_length=200_000)
    target_role: str = Field(default="Software Engineer", max_length=120)
    role_level: RoleLevel = "mid"
    job_description: str = Field(default="", max_length=50_000)

    @field_validator("resume_text")
    @classmethod
    def _resume_not_blank(cls, v: str) -> str:
        if len(v.strip()) < 20:
            raise ValueError("Resume text must contain at least 20 non-whitespace characters")
        return v


class CreateSession(BaseModel):
    profile_id: str = Field(min_length=1, max_length=64)
    questions_per_round: int = Field(default=4, ge=1, le=8)


class CandidateAnswer(BaseModel):
    text: str = Field(min_length=1, max_length=12000)
    client_turn_id: str | None = Field(default=None, max_length=64)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Answer text cannot be empty")
        return v


def _is_loopback_host(hostname: str | None) -> bool:
    return (hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}


def _ensure_secure_gateway_url(url: str, *, allow_ws: bool = False) -> str:
    parsed = urlparse(url)
    allowed_secure = {"wss"} if allow_ws else {"https"}
    allowed_insecure = {"ws"} if allow_ws else {"http"}
    if parsed.scheme in allowed_secure:
        return url
    if parsed.scheme in allowed_insecure and _is_loopback_host(parsed.hostname):
        return url
    expected = "wss://" if allow_ws else "https://"
    raise ValueError(
        f"Remote Voice Gateway URL must use {expected} (insecure scheme is allowed only for loopback hosts)"
    )


class VoiceConfig(BaseModel):
    http_url: str | None = None
    ws_url: str | None = None
    agent_id: str | None = Field(default=None, max_length=100)
    api_key: str | None = Field(default=None, max_length=512)

    @field_validator("http_url")
    @classmethod
    def _validate_http_url(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        cleaned = v.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("http_url must start with http:// or https://")
        return _ensure_secure_gateway_url(cleaned, allow_ws=False)

    @field_validator("ws_url")
    @classmethod
    def _validate_ws_url(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        cleaned = v.strip()
        if not cleaned.startswith(("ws://", "wss://")):
            raise ValueError("ws_url must start with ws:// or wss://")
        return _ensure_secure_gateway_url(cleaned, allow_ws=True)


class CreateVoiceSession(BaseModel):
    interview_id: str = Field(min_length=1, max_length=64)


class VoiceOffer(BaseModel):
    model_config = ConfigDict(extra="allow")

    session_token: str = Field(min_length=1)
    sdp: str = Field(min_length=1)
    type: str = Field(default="offer", min_length=1)
    session_id: str | None = None


def _can_access(owner_id: str, user: AuthenticatedUser) -> bool:
    return user.is_admin or owner_id == user.user_id


async def _owned_profile(profile_id: str, user: AuthenticatedUser) -> CandidateProfile:
    profile = await store.aget_profile(profile_id)
    if not profile or not _can_access(profile.user_id, user):
        raise HTTPException(404, "Candidate profile not found")
    return profile


async def _owned_session(session_id: str, user: AuthenticatedUser) -> InterviewSession:
    session = await store.aget_session(session_id)
    if not session or not _can_access(session.user_id, user):
        raise HTTPException(404, "Interview session not found")
    return session


@app.get("/api/auth/me")
async def auth_me(user: AuthenticatedUser = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "user_id": user.user_id,
        "email": user.email,
        "role": user.role,
        "is_admin": user.is_admin,
        "auth_enabled": settings.auth_enabled,
    }


@app.post("/api/auth/ws-ticket")
async def create_ws_ticket(
    body: CreateVoiceSession,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, str]:
    await _owned_session(body.interview_id, user)
    return {"ticket": issue_ws_ticket(user, body.interview_id)}


@app.get("/api/health")
async def health() -> dict[str, Any]:
    db_ok, db_error = await store.check_db_health()
    return {
        "status": "ok" if db_ok else "degraded",
        "database": {"ok": db_ok, "error": db_error},
        "llm": {"configured": llm_service.is_configured},
        "voice": {
            "enabled": settings.voice_gateway_enabled,
            "connected": agent.connected,
            "last_error": agent.last_error,
        },
        "counts": {
            "profiles": len(store.list_profiles()),
            "interviews": len(store.list_sessions()),
        },
    }


@app.get("/api/ready")
async def readiness() -> JSONResponse:
    db_ok, db_error = await store.check_db_health()
    payload = {
        "ready": db_ok,
        "database": {"ok": db_ok, "error": db_error},
        "llm_configured": llm_service.is_configured,
    }
    return JSONResponse(status_code=200 if db_ok else 503, content=payload)


@app.get("/api/profiles")
async def list_profiles(user: AuthenticatedUser = Depends(get_current_user)) -> list[dict[str, Any]]:
    profiles = await store.alist_profiles(user_id=None if user.is_admin else user.user_id)
    return [p.model_dump(mode="json") for p in profiles]


@app.post("/api/profiles/analyze", dependencies=[Depends(enforce_llm_rate_limit)])
async def analyze_text(
    body: AnalyzeText,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        profile = await analyze_resume_and_jd(
            body.resume_text, body.target_role, body.job_description, role_level=body.role_level
        )
    except ResumeValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    profile.user_id = user.user_id
    await store.save_profile(profile, user_id=user.user_id)
    return profile.model_dump(mode="json")


@app.post("/api/profiles/upload", dependencies=[Depends(enforce_llm_rate_limit)])
async def upload_resume(
    file: UploadFile = File(...),
    target_role: str = Form("Software Engineer"),
    role_level: RoleLevel = Form("mid"),
    job_description: str = Form(""),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    filename = file.filename or "resume.txt"
    if not filename.lower().endswith((".pdf", ".docx", ".txt", ".md")):
        raise HTTPException(415, "Upload a PDF, DOCX, TXT, or Markdown resume")
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(413, f"Resume must be {settings.max_upload_size_mb} MB or smaller")
    if not content:
        raise HTTPException(422, "The uploaded file is empty")
    try:
        text = extract_text_from_upload(filename, content)
    except Exception as exc:
        raise HTTPException(422, f"Could not extract resume text: {exc}") from exc
    if len(text.strip()) < 20:
        raise HTTPException(422, "The uploaded file did not contain enough readable text")
    try:
        profile = await analyze_resume_and_jd(
            text, target_role, job_description, role_level=role_level
        )
    except ResumeValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    profile.user_id = user.user_id
    await store.save_profile(profile, user_id=user.user_id)
    return profile.model_dump(mode="json")


@app.get("/api/profiles/{profile_id}")
async def get_profile(
    profile_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    profile = await _owned_profile(profile_id, user)
    return profile.model_dump(mode="json")


@app.post("/api/interviews")
async def create_interview(
    body: CreateSession,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    profile = await store.aget_profile(body.profile_id)
    if not profile or not _can_access(profile.user_id, user):
        raise HTTPException(404, "Analyze a resume before starting an interview")
    session = InterviewSession(
        id=f"int-{uuid.uuid4().hex[:10]}",
        user_id=user.user_id,
        profile_id=profile.id,
        profile=profile,
        rounds=build_default_rounds(profile, body.questions_per_round),
    )
    opening = build_opening_question(session)
    session.turns.append(opening)
    await store.save_session(session, user_id=user.user_id)
    await store.bus.publish(session.id, {"type": "interviewer.final", "text": opening.text, "turn": opening.model_dump(mode="json")})
    return session.model_dump(mode="json")


@app.get("/api/interviews")
async def list_interviews(user: AuthenticatedUser = Depends(get_current_user)) -> list[dict[str, Any]]:
    sessions = await store.alist_sessions(user_id=None if user.is_admin else user.user_id)
    return [s.model_dump(mode="json", exclude={"profile"}) for s in sessions]


@app.get("/api/interviews/{interview_id}")
async def get_interview(
    interview_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    return (await _owned_session(interview_id, user)).model_dump(mode="json")


@app.post("/api/interviews/{interview_id}/turn", dependencies=[Depends(enforce_llm_rate_limit)])
async def candidate_turn(
    interview_id: str,
    body: CandidateAnswer,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    async with store.get_session_lock(interview_id):
        session = await _owned_session(interview_id, user)
        if body.client_turn_id:
            for idx, existing in enumerate(session.turns):
                if existing.speaker == "candidate" and existing.turn_id == body.client_turn_id:
                    recorded = session.turns[idx : idx + 2]
                    return {
                        "type": "turn.completed",
                        "turns": [t.model_dump(mode="json") for t in recorded],
                        "session": session.model_dump(mode="json"),
                    }
        if session.status == "completed":
            raise HTTPException(409, "This interview is complete")
        before = len(session.turns)
        async for _ in stream_interviewer_response(
            session, body.text.strip(), turn_id=body.client_turn_id
        ):
            pass
        await store.save_session(session, user_id=session.user_id)
        new_turns = session.turns[before:]
        if session.status == "completed":
            await generate_assessment_report(session)
            await store.save_session(session, user_id=session.user_id)
        payload = {"type": "turn.completed", "turns": [t.model_dump(mode="json") for t in new_turns],
                   "session": session.model_dump(mode="json")}
    await store.bus.publish(interview_id, payload)
    return payload


@app.post("/api/interviews/{interview_id}/report", dependencies=[Depends(enforce_llm_rate_limit)])
async def get_report(
    interview_id: str,
    force: bool = Query(default=False),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    async with store.get_session_lock(interview_id):
        session = await _owned_session(interview_id, user)
        if not session.turns:
            raise HTTPException(409, "Complete at least one interview turn first")
        if not force and session.status == "completed" and session.report is not None:
            return session.report.model_dump(mode="json")
        report = await generate_assessment_report(session)
        await store.save_session(session, user_id=session.user_id)
        return report.model_dump(mode="json")


@app.websocket("/api/interviews/{interview_id}/events")
async def interview_events(websocket: WebSocket, interview_id: str) -> None:
    if _should_enforce_https():
        ws_host = websocket.client.host if websocket.client else None
        ws_scheme = _effective_scheme(websocket.headers, websocket.url.scheme, ws_host)
        if ws_scheme not in {"https", "wss"}:
            await websocket.close(code=4403)
            return
    try:
        user = await authenticate_websocket(websocket, interview_id=interview_id)
    except HTTPException:
        await websocket.close(code=4401)
        return
    session = await store.aget_session(interview_id)
    if not session or not _can_access(session.user_id, user):
        await websocket.close(code=4404)
        return
    if not ws_limiter.acquire(user.user_id):
        await websocket.close(code=4429)
        return
    try:
        await websocket.accept()
        await store.bus.subscribe(interview_id, websocket)
        while True:
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("WebSocket error interview_id=%s: %s", interview_id, exc)
    finally:
        await store.bus.unsubscribe(interview_id, websocket)
        ws_limiter.release(user.user_id)


@app.get("/api/voice/status")
async def voice_status() -> dict[str, Any]:
    return await gateway_status()


@app.post("/api/voice/config")
async def voice_config(
    body: VoiceConfig,
    _admin: AuthenticatedUser = Depends(require_admin),
) -> dict[str, Any]:
    if body.http_url:
        settings.voice_gateway_http_url = body.http_url
    if body.ws_url:
        settings.voice_gateway_ws_url = body.ws_url
    if body.agent_id and body.agent_id.strip():
        settings.voice_gateway_agent_id = body.agent_id.strip()
    if body.api_key:
        settings.voice_gateway_agent_key = body.api_key
    await restart_voice_agent()
    return {"updated": True, "status": await gateway_status()}


@app.post("/api/voice/provision-key")
async def provision_voice_key(
    _admin: AuthenticatedUser = Depends(require_admin),
) -> dict[str, Any]:
    try:
        _ensure_secure_gateway_url(settings.voice_gateway_http_url, allow_ws=False)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(
                f"{settings.voice_gateway_http_url.rstrip('/')}/api/admin/keys",
                headers={"X-Admin-Key": settings.voice_gateway_admin_key},
                json={"agent_id": settings.voice_gateway_agent_id},
            )
        if response.is_error:
            raise HTTPException(response.status_code, response.text[:400])
        result = response.json()
        settings.voice_gateway_agent_key = result["api_key"]
        await restart_voice_agent()
        return {"agent_id": result.get("agent_id"), "key_id": result.get("key_id"), "connected": agent.connected}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Voice Gateway key provisioning failed: {exc}") from exc


@app.post("/api/voice/sessions")
async def create_voice_session(
    body: CreateVoiceSession,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    session = await _owned_session(body.interview_id, user)
    try:
        _ensure_secure_gateway_url(settings.voice_gateway_http_url, allow_ws=False)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        response = await gateway_proxy(
            "POST",
            "/api/sessions",
            json_body={
                "agent_id": settings.voice_gateway_agent_id,
                "client_id": f"web-{body.interview_id}",
                "agent_config": {"interview_id": body.interview_id, "profile_id": session.profile_id},
            },
            token=settings.voice_gateway_agent_key,
        )
        if response.is_error:
            raise HTTPException(response.status_code, response.text[:400])
        result = response.json()
        await store.bind_gateway_session(body.interview_id, str(result.get("session_id", "")))
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Could not create gateway session: {exc}") from exc


@app.post("/api/voice/offer")
async def voice_offer(
    body: VoiceOffer,
    user: AuthenticatedUser = Depends(get_current_user),
) -> Any:
    if body.session_id:
        bound = await store.aget_by_gateway_session(body.session_id)
        if bound and not _can_access(bound.user_id, user):
            raise HTTPException(404, "Interview session not found")
    payload = body.model_dump(exclude_none=True)
    token = str(payload.pop("session_token", ""))
    try:
        response = await gateway_proxy("POST", "/api/offer", json_body=payload, token=token)
        if response.is_error:
            raise HTTPException(response.status_code, response.text[:400])
        return response.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Voice Gateway offer failed: {exc}") from exc


@app.delete("/api/voice/sessions/{gateway_session_id}")
async def delete_voice_session(
    gateway_session_id: str,
    session_token: str = Query(..., min_length=1),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    bound = await store.aget_by_gateway_session(gateway_session_id)
    if bound and not _can_access(bound.user_id, user):
        raise HTTPException(404, "Interview session not found")
    try:
        response = await gateway_proxy("DELETE", f"/api/sessions/{gateway_session_id}", token=session_token)
        if response.is_error:
            raise HTTPException(response.status_code, response.text[:400])
        return response.json() if response.content else {"ended": True}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Could not end gateway session: {exc}") from exc


@app.get("/api/voice/settings")
async def voice_settings() -> dict[str, str]:
    return {"http_url": settings.voice_gateway_http_url, "ws_url": settings.voice_gateway_ws_url,
            "agent_id": settings.voice_gateway_agent_id}

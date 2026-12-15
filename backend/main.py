from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import settings
from backend.models import CandidateProfile, InterviewSession, RoleLevel
from backend.services.interview_orchestrator import build_default_rounds, build_opening_question, stream_interviewer_response
from backend.services.report_generator import generate_assessment_report
from backend.services.resume_analyzer import ResumeValidationError, analyze_resume_and_jd, extract_text_from_upload
from backend.store import store
from backend.voice_gateway_client.client import agent, gateway_proxy, gateway_status


@asynccontextmanager
async def lifespan(application: FastAPI):
    await store.init()
    task = asyncio.create_task(agent.run_forever()) if settings.voice_gateway_enabled else None
    application.state.voice_task = task
    yield
    agent.stop()
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Interview Studio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


async def restart_voice_agent() -> None:
    if not settings.voice_gateway_enabled:
        return
    await agent.reconnect()
    task = getattr(app.state, "voice_task", None)
    if task is None or task.done():
        app.state.voice_task = asyncio.create_task(agent.run_forever())


class AnalyzeText(BaseModel):
    resume_text: str = Field(min_length=20)
    target_role: str = "Software Engineer"
    role_level: RoleLevel = "mid"
    job_description: str = ""


class CreateSession(BaseModel):
    profile_id: str
    questions_per_round: int = Field(default=4, ge=1, le=8)


class CandidateAnswer(BaseModel):
    text: str = Field(min_length=1, max_length=12000)


class VoiceConfig(BaseModel):
    http_url: str | None = None
    ws_url: str | None = None
    agent_id: str | None = None
    api_key: str | None = None


def _session(session_id: str) -> InterviewSession:
    session = store.get_session(session_id)
    if not session:
        raise HTTPException(404, "Interview session not found")
    return session


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/profiles")
async def list_profiles() -> list[dict[str, Any]]:
    return [p.model_dump(mode="json") for p in store.list_profiles()]


@app.post("/api/profiles/analyze")
async def analyze_text(body: AnalyzeText) -> dict[str, Any]:
    try:
        profile = await analyze_resume_and_jd(
            body.resume_text, body.target_role, body.job_description, role_level=body.role_level
        )
    except ResumeValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    await store.save_profile(profile)
    return profile.model_dump(mode="json")


@app.post("/api/profiles/upload")
async def upload_resume(
    file: UploadFile = File(...),
    target_role: str = Form("Software Engineer"),
    role_level: RoleLevel = Form("mid"),
    job_description: str = Form(""),
) -> dict[str, Any]:
    filename = file.filename or "resume.txt"
    if not filename.lower().endswith((".pdf", ".docx", ".txt", ".md")):
        raise HTTPException(415, "Upload a PDF, DOCX, TXT, or Markdown resume")
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "Resume must be 10 MB or smaller")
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
    await store.save_profile(profile)
    return profile.model_dump(mode="json")


@app.get("/api/profiles/{profile_id}")
async def get_profile(profile_id: str) -> dict[str, Any]:
    profile = store.get_profile(profile_id)
    if not profile:
        raise HTTPException(404, "Candidate profile not found")
    return profile.model_dump(mode="json")


@app.post("/api/interviews")
async def create_interview(body: CreateSession) -> dict[str, Any]:
    profile = store.get_profile(body.profile_id)
    if not profile:
        raise HTTPException(404, "Analyze a resume before starting an interview")
    session = InterviewSession(
        id=f"int-{uuid.uuid4().hex[:10]}", profile_id=profile.id, profile=profile,
        rounds=build_default_rounds(profile, body.questions_per_round),
    )
    opening = build_opening_question(session)
    session.turns.append(opening)
    await store.save_session(session)
    await store.bus.publish(session.id, {"type": "interviewer.final", "text": opening.text, "turn": opening.model_dump(mode="json")})
    return session.model_dump(mode="json")


@app.get("/api/interviews")
async def list_interviews() -> list[dict[str, Any]]:
    return [s.model_dump(mode="json", exclude={"profile"}) for s in store.list_sessions()]


@app.get("/api/interviews/{interview_id}")
async def get_interview(interview_id: str) -> dict[str, Any]:
    return _session(interview_id).model_dump(mode="json")


@app.post("/api/interviews/{interview_id}/turn")
async def candidate_turn(interview_id: str, body: CandidateAnswer) -> dict[str, Any]:
    session = _session(interview_id)
    if session.status == "completed":
        raise HTTPException(409, "This interview is complete")
    before = len(session.turns)
    async for _ in stream_interviewer_response(session, body.text.strip()):
        pass
    await store.save_session(session)
    new_turns = session.turns[before:]
    if session.status == "completed":
        await generate_assessment_report(session)
        await store.save_session(session)
    payload = {"type": "turn.completed", "turns": [t.model_dump(mode="json") for t in new_turns],
               "session": session.model_dump(mode="json")}
    await store.bus.publish(interview_id, payload)
    return payload


@app.post("/api/interviews/{interview_id}/report")
async def get_report(interview_id: str) -> dict[str, Any]:
    session = _session(interview_id)
    if not session.turns:
        raise HTTPException(409, "Complete at least one interview turn first")
    report = await generate_assessment_report(session)
    await store.save_session(session)
    return report.model_dump(mode="json")


@app.websocket("/api/interviews/{interview_id}/events")
async def interview_events(websocket: WebSocket, interview_id: str) -> None:
    if not store.get_session(interview_id):
        await websocket.close(code=4404)
        return
    await websocket.accept()
    await store.bus.subscribe(interview_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        await store.bus.unsubscribe(interview_id, websocket)


@app.get("/api/voice/status")
async def voice_status() -> dict[str, Any]:
    return await gateway_status()


@app.post("/api/voice/config")
async def voice_config(body: VoiceConfig) -> dict[str, Any]:
    if body.http_url:
        settings.voice_gateway_http_url = body.http_url.rstrip("/")
    if body.ws_url:
        settings.voice_gateway_ws_url = body.ws_url
    if body.agent_id:
        settings.voice_gateway_agent_id = body.agent_id
    if body.api_key:
        settings.voice_gateway_agent_key = body.api_key
    await restart_voice_agent()
    return {"updated": True, "status": await gateway_status()}


@app.post("/api/voice/provision-key")
async def provision_voice_key() -> dict[str, Any]:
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
async def create_voice_session(body: dict[str, Any]) -> dict[str, Any]:
    interview_id = str(body.get("interview_id", ""))
    session = _session(interview_id)
    try:
        response = await gateway_proxy("POST", "/api/sessions", json_body={
            "agent_id": settings.voice_gateway_agent_id,
            "client_id": f"web-{interview_id}",
            "agent_config": {"interview_id": interview_id, "profile_id": session.profile_id},
        })
        if response.is_error:
            raise HTTPException(response.status_code, response.text[:400])
        result = response.json()
        await store.bind_gateway_session(interview_id, str(result.get("session_id", "")))
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Could not create gateway session: {exc}") from exc


@app.post("/api/voice/offer")
async def voice_offer(body: dict[str, Any]) -> Any:
    token = str(body.pop("session_token", ""))
    if not token:
        raise HTTPException(400, "session_token is required")
    response = await gateway_proxy("POST", "/api/offer", json_body=body, token=token)
    if response.is_error:
        raise HTTPException(response.status_code, response.text[:400])
    return response.json()


@app.delete("/api/voice/sessions/{gateway_session_id}")
async def delete_voice_session(gateway_session_id: str, session_token: str) -> dict[str, Any]:
    response = await gateway_proxy("DELETE", f"/api/sessions/{gateway_session_id}", token=session_token)
    if response.is_error:
        raise HTTPException(response.status_code, response.text[:400])
    return response.json() if response.content else {"ended": True}


@app.get("/api/voice/settings")
async def voice_settings() -> dict[str, str]:
    return {"http_url": settings.voice_gateway_http_url, "ws_url": settings.voice_gateway_ws_url,
            "agent_id": settings.voice_gateway_agent_id}

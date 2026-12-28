from __future__ import annotations

import asyncio
import io
import json
import sqlite3

import pytest
from docx import Document
from fastapi.testclient import TestClient

from backend.config import Settings, settings
from backend.main import app
from backend.models import CandidateProfile
from backend.services.llm_client import llm_service
from backend.services.resume_analyzer import (
    _clean_project_title,
    _extract_name_and_years,
    analyze_resume_and_jd,
    extract_text_from_upload,
)
from backend.store import InterviewStore, store
from backend.voice_gateway_client.client import VoiceGatewayAgent, _parse_frame


def test_cors_origins_list_parsing() -> None:
    cfg = Settings(cors_origins="https://app.example.com, https://admin.example.com , ")
    assert cfg.cors_origins_list == ["https://app.example.com", "https://admin.example.com"]


@pytest.mark.asyncio
async def test_store_wal_mode_and_corrupted_row_resilience(tmp_path) -> None:
    db_file = tmp_path / "resilient.db"
    local_store = InterviewStore(db_path=str(db_file))
    await local_store.init()

    # Verify WAL mode is active on disk-backed SQLite DB
    conn = sqlite3.connect(db_file)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        # Insert one valid profile and one corrupted JSON row
        valid = CandidateProfile(id="prof-good", candidate_name="Jane Doe", target_role="Backend Engineer")
        conn.execute(
            "INSERT INTO profiles (id, payload, created_at) VALUES (?, ?, ?)",
            (valid.id, valid.model_dump_json(), valid.created_at),
        )
        conn.execute(
            "INSERT INTO profiles (id, payload, created_at) VALUES (?, ?, ?)",
            ("prof-bad", "{not-valid-json", "2026-01-01T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO interviews (id, gateway_session_id, payload, updated_at) VALUES (?, ?, ?, ?)",
            ("int-bad", None, "{corrupted", "2026-01-01T00:00:00Z"),
        )
        conn.commit()
    finally:
        conn.close()

    reloaded = InterviewStore(db_path=str(db_file))
    await reloaded.init()
    assert reloaded.get_profile("prof-good") is not None
    assert reloaded.get_profile("prof-bad") is None
    assert reloaded.get_session("int-bad") is None

    ok, err = await reloaded.check_db_health()
    assert ok is True
    assert err is None


def test_extract_docx_tables_and_markdown_edge_cases() -> None:
    doc = Document()
    doc.add_paragraph("Priya Sharma")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Skills"
    table.cell(0, 1).text = "Python, FastAPI, PostgreSQL, Docker"
    table.cell(1, 0).text = "Experience"
    table.cell(1, 1).text = "Backend Engineer | Acme Corp | 2022 - 2025"

    buf = io.BytesIO()
    doc.save(buf)
    extracted = extract_text_from_upload("resume.docx", buf.getvalue())
    assert "Priya Sharma" in extracted
    assert "FastAPI" in extracted
    assert "Acme Corp" in extracted

    # UTF-8 BOM & Latin-1 fallback
    bom_text = extract_text_from_upload("resume.md", "\ufeff# Alex\nPython & FastAPI".encode("utf-8"))
    assert bom_text.startswith("# Alex")
    latin1_text = extract_text_from_upload("resume.txt", "José García - Python & Docker".encode("latin-1"))
    assert "José" in latin1_text

    # Corrupted PDF raises ValueError cleanly
    with pytest.raises(ValueError, match="PDF"):
        extract_text_from_upload("broken.pdf", b"not a real pdf")

    # Markdown links & emphasis stripped from project titles
    assert _clean_project_title("**[Realtime Engine](https://github.com/u/repo)** (Demo) 2025") == "Realtime Engine"

    # Years of experience parsing variants
    _, yrs = _extract_name_and_years("Alex Kim\nSenior Engineer with 6.5+ yrs building distributed systems")
    assert yrs == 6.5

    # YAML frontmatter stripped & no duplicate role level in headline
    md_with_frontmatter = (
        "---\nname: interview-studio-resume\n---\n"
        "Jordan Patel\n"
        "Skills: Python, FastAPI, Redis\n"
    )
    normalized = extract_text_from_upload("resume.md", md_with_frontmatter.encode("utf-8"))
    assert "interview-studio-resume" not in normalized
    name, _ = _extract_name_and_years(normalized)
    assert name == "Jordan Patel"


@pytest.mark.asyncio
async def test_resume_analyzer_no_duplicate_role_level_prefix(monkeypatch) -> None:
    monkeypatch.setattr(type(llm_service), "is_configured", property(lambda self: False))
    prof = await analyze_resume_and_jd(
        "Jordan Patel\n5 years of experience in Python, FastAPI, Redis.",
        target_role="Staff Engineer",
        job_description="",
        role_level="staff",
    )
    assert not prof.headline.lower().startswith("staff staff")
    assert "Staff Staff" not in prof.summary


@pytest.mark.asyncio
async def test_voice_gateway_frame_safety_and_shutdown() -> None:
    assert _parse_frame("not json") is None
    assert _parse_frame("[1, 2, 3]") is None
    assert _parse_frame(b"\xff\xfe") is None
    assert _parse_frame('{"type": "heartbeat.ping", "nonce": "abc"}') == {
        "type": "heartbeat.ping",
        "nonce": "abc",
    }

    sent: list[dict] = []

    class _FakeWS:
        def __init__(self) -> None:
            self.closed = False

        async def send(self, payload: str) -> None:
            sent.append(json.loads(payload))

        async def close(self) -> None:
            self.closed = True

    gw = VoiceGatewayAgent()
    fake_ws = _FakeWS()
    gw._connection = fake_ws

    # heartbeat.ping -> heartbeat.pong
    await gw._handle({"type": "heartbeat.ping", "nonce": "n-42"})
    assert len(sent) == 1
    assert sent[0]["type"] == "heartbeat.pong"
    assert sent[0]["nonce"] == "n-42"

    # session.started missing session_id must not raise
    await gw._handle({"type": "session.started"})

    # shutdown cancels active tasks and closes websocket cleanly
    sleeper = asyncio.create_task(asyncio.sleep(60))
    gw._active_tasks["gw-1"] = ("turn-1", sleeper)
    await gw.shutdown()
    assert fake_ws.closed is True
    assert sleeper.cancelled() is True
    assert gw.connected is False


def test_api_health_validation_and_lifecycle(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "voice_gateway_enabled", False)
    monkeypatch.setattr(type(llm_service), "is_configured", property(lambda self: False))
    store.db_path = str(tmp_path / "api_test.db")
    store._profiles.clear()
    store._sessions.clear()
    store._gateway_map.clear()

    with TestClient(app) as client:
        # Health & readiness with request ID propagation
        resp = client.get("/api/health", headers={"X-Request-ID": "req-test-123"})
        assert resp.status_code == 200
        assert resp.headers["X-Request-ID"] == "req-test-123"
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database"]["ok"] is True
        assert body["llm"]["configured"] is False
        assert body["voice"]["enabled"] is False

        ready = client.get("/api/ready")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True

        # Validation: whitespace-only resume rejected
        bad_resume = client.post(
            "/api/profiles/analyze",
            json={"resume_text": "                        ", "target_role": "Backend Engineer"},
        )
        assert bad_resume.status_code == 422

        # Validation: invalid VoiceConfig URLs rejected
        bad_cfg = client.post("/api/voice/config", json={"http_url": "ftp://invalid", "ws_url": "http://not-ws"})
        assert bad_cfg.status_code == 422

        # Validation: unsupported upload type rejected
        bad_upload = client.post(
            "/api/profiles/upload",
            files={"file": ("resume.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad_upload.status_code == 415

        # Full flow: analyze -> create interview -> turn -> report -> websocket ping/pong
        resume = (
            "Taylor Reed\n"
            "5 years of experience in Python, FastAPI, PostgreSQL, Redis, Docker.\n\n"
            "Projects\n"
            "Distributed Task Queue\n"
            "- Built an async job runner in Python and Redis processing 10k jobs/sec.\n"
        )
        prof_resp = client.post(
            "/api/profiles/analyze",
            json={"resume_text": resume, "target_role": "Backend Engineer", "role_level": "senior"},
        )
        assert prof_resp.status_code == 200
        profile_id = prof_resp.json()["id"]

        int_resp = client.post("/api/interviews", json={"profile_id": profile_id, "questions_per_round": 2})
        assert int_resp.status_code == 200
        interview_id = int_resp.json()["id"]

        # Whitespace-only answer rejected
        blank_turn = client.post(f"/api/interviews/{interview_id}/turn", json={"text": "    "})
        assert blank_turn.status_code == 422

        # Valid answer accepted
        turn_resp = client.post(
            f"/api/interviews/{interview_id}/turn",
            json={
                "text": "I designed the Distributed Task Queue using Redis streams and idempotency keys to cut retry latency by 40%."
            },
        )
        assert turn_resp.status_code == 200
        assert len(turn_resp.json()["turns"]) >= 2

        # Report generation
        rep_resp = client.post(f"/api/interviews/{interview_id}/report")
        assert rep_resp.status_code == 200
        assert "overall_score" in rep_resp.json()

        # WebSocket keepalive ping/pong
        with client.websocket_connect(f"/api/interviews/{interview_id}/events") as ws:
            ws.send_text("ping")
            assert ws.receive_json() == {"type": "pong"}

        # Completed session caches report unless force=true
        session_obj = store.get_session(interview_id)
        assert session_obj is not None
        session_obj.status = "completed"
        cached_id = session_obj.report.report_id
        rep_cached = client.post(f"/api/interviews/{interview_id}/report")
        assert rep_cached.status_code == 200
        assert rep_cached.json()["report_id"] == cached_id

        rep_forced = client.post(f"/api/interviews/{interview_id}/report?force=true")
        assert rep_forced.status_code == 200
        assert rep_forced.json()["report_id"] != cached_id

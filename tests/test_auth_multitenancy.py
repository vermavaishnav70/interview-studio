from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.auth import verify_supabase_token
from backend.config import settings
from backend.main import app
from backend.services.llm_client import llm_service
from backend.store import store

TEST_JWT_SECRET = "test-super-secret-jwt-key-with-at-least-32-bytes"
SAMPLE_RESUME = (
    "Alex Rivera\n"
    "6 years of experience building distributed backend services in Python, FastAPI, PostgreSQL, and Redis.\n\n"
    "Projects\n"
    "Realtime Inference Gateway\n"
    "- Built a low-latency streaming gateway handling 15k requests/sec.\n"
)


def _make_hs256_token(
    sub: str = "user-a",
    email: str = "a@example.com",
    role: str = "authenticated",
    app_metadata: dict[str, Any] | None = None,
    aud: str = "authenticated",
    exp_offset: int = 3600,
    secret: str = TEST_JWT_SECRET,
) -> str:
    payload: dict[str, Any] = {
        "sub": sub,
        "email": email,
        "role": role,
        "aud": aud,
        "iat": int(time.time()),
        "exp": int(time.time()) + exp_offset,
    }
    if app_metadata is not None:
        payload["app_metadata"] = app_metadata
    return jwt.encode(payload, secret, algorithm="HS256")


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "voice_gateway_enabled", False)
    monkeypatch.setattr(settings, "database_url", "")
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "supabase_jwt_secret", TEST_JWT_SECRET)
    monkeypatch.setattr(settings, "supabase_jwt_audience", "authenticated")
    monkeypatch.setattr(settings, "supabase_url", "")
    monkeypatch.setattr(settings, "admin_user_ids", "")
    monkeypatch.setattr(settings, "voice_gateway_agent_key", settings.voice_gateway_agent_key)
    monkeypatch.setattr(type(llm_service), "is_configured", property(lambda self: False))
    store.db_path = str(tmp_path / "auth_test.db")
    store._profiles.clear()
    store._sessions.clear()
    store._gateway_map.clear()
    store._profile_owners.clear()
    store._session_owners.clear()
    return tmp_path


def test_dev_bypass_when_auth_disabled(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "auth_enabled", False)

    with TestClient(app) as client:
        me = client.get("/api/auth/me")
        assert me.status_code == 200
        assert me.json() == {
            "user_id": "dev-local",
            "email": "dev@local",
            "role": "admin",
            "is_admin": True,
            "auth_enabled": False,
        }

        prof = client.post(
            "/api/profiles/analyze",
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        )
        assert prof.status_code == 200
        assert prof.json()["user_id"] == "dev-local"

        cfg = client.post("/api/voice/config", json={"agent_id": "interview"})
        assert cfg.status_code == 200
        assert cfg.json()["updated"] is True


def test_auth_enabled_rejects_missing_expired_and_invalid_tokens(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "auth_enabled", True)

    expired_token = _make_hs256_token(sub="user-a", exp_offset=-60)
    wrong_secret_token = _make_hs256_token(sub="user-a", secret="wrong-secret-key-that-does-not-match-32b")
    wrong_aud_token = _make_hs256_token(sub="user-a", aud="other-audience")
    no_sub_token = jwt.encode(
        {"email": "nosub@example.com", "aud": "authenticated", "exp": int(time.time()) + 300},
        TEST_JWT_SECRET,
        algorithm="HS256",
    )
    no_exp_token = jwt.encode(
        {"sub": "user-a", "email": "a@example.com", "aud": "authenticated"},
        TEST_JWT_SECRET,
        algorithm="HS256",
    )

    with TestClient(app) as client:
        # Public probes stay accessible
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/ready").status_code == 200

        # Missing token -> 401 across protected endpoints
        assert client.get("/api/auth/me").status_code == 401
        assert client.get("/api/profiles").status_code == 401
        assert client.get("/api/interviews").status_code == 401
        assert client.post("/api/voice/sessions", json={"interview_id": "int-1"}).status_code == 401
        assert client.post(
            "/api/voice/offer",
            json={"session_token": "tok", "sdp": "v=0", "type": "offer"},
        ).status_code == 401
        assert client.post("/api/voice/config", json={"agent_id": "interview"}).status_code == 401
        assert client.post("/api/voice/provision-key").status_code == 401

        # Expired, wrong secret, wrong audience, malformed, missing sub -> 401
        for bad_token in (
            expired_token,
            wrong_secret_token,
            wrong_aud_token,
            no_sub_token,
            no_exp_token,
            "not-a-jwt",
        ):
            resp = client.get("/api/auth/me", headers=_auth_header(bad_token))
            assert resp.status_code == 401

        # WebSocket rejects missing and invalid tokens with close code 4401
        with pytest.raises(WebSocketDisconnect) as exc_missing:
            with client.websocket_connect("/api/interviews/int-any/events"):
                pass
        assert exc_missing.value.code == 4401

        with pytest.raises(WebSocketDisconnect) as exc_invalid:
            with client.websocket_connect(f"/api/interviews/int-any/events?token={expired_token}"):
                pass
        assert exc_invalid.value.code == 4401


def test_multitenancy_isolation_profiles_interviews_and_websocket(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "auth_enabled", True)

    token_a = _make_hs256_token(sub="user-a", email="a@example.com")
    token_b = _make_hs256_token(sub="user-b", email="b@example.com")
    token_admin = _make_hs256_token(
        sub="user-admin",
        email="admin@example.com",
        app_metadata={"role": "admin"},
    )

    with TestClient(app) as client:
        me_a = client.get("/api/auth/me", headers=_auth_header(token_a))
        assert me_a.status_code == 200
        assert me_a.json() == {
            "user_id": "user-a",
            "email": "a@example.com",
            "role": "authenticated",
            "is_admin": False,
            "auth_enabled": True,
        }

        # User A creates a profile and interview
        prof_resp = client.post(
            "/api/profiles/analyze",
            headers=_auth_header(token_a),
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        )
        assert prof_resp.status_code == 200
        profile_id = prof_resp.json()["id"]
        assert prof_resp.json()["user_id"] == "user-a"

        int_resp = client.post(
            "/api/interviews",
            headers=_auth_header(token_a),
            json={"profile_id": profile_id, "questions_per_round": 2},
        )
        assert int_resp.status_code == 200
        interview_id = int_resp.json()["id"]
        assert int_resp.json()["user_id"] == "user-a"

        # User A sees own resources
        assert len(client.get("/api/profiles", headers=_auth_header(token_a)).json()) == 1
        assert len(client.get("/api/interviews", headers=_auth_header(token_a)).json()) == 1
        assert client.get(f"/api/profiles/{profile_id}", headers=_auth_header(token_a)).status_code == 200
        assert client.get(f"/api/interviews/{interview_id}", headers=_auth_header(token_a)).status_code == 200

        # User A can connect to own WebSocket via query param and Authorization header
        with client.websocket_connect(f"/api/interviews/{interview_id}/events?token={token_a}") as ws:
            ws.send_text("ping")
            assert ws.receive_json() == {"type": "pong"}

        with client.websocket_connect(
            f"/api/interviews/{interview_id}/events",
            headers=_auth_header(token_a),
        ) as ws:
            ws.send_text("ping")
            assert ws.receive_json() == {"type": "pong"}

        # User B cannot list or access User A's profile, interview, voice session, or WS
        assert client.get("/api/profiles", headers=_auth_header(token_b)).json() == []
        assert client.get("/api/interviews", headers=_auth_header(token_b)).json() == []
        assert client.get(f"/api/profiles/{profile_id}", headers=_auth_header(token_b)).status_code == 404
        assert (
            client.post(
                "/api/interviews",
                headers=_auth_header(token_b),
                json={"profile_id": profile_id},
            ).status_code
            == 404
        )
        assert client.get(f"/api/interviews/{interview_id}", headers=_auth_header(token_b)).status_code == 404
        assert (
            client.post(
                f"/api/interviews/{interview_id}/turn",
                headers=_auth_header(token_b),
                json={"text": "Attempting cross-tenant turn"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/interviews/{interview_id}/report",
                headers=_auth_header(token_b),
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/voice/sessions",
                headers=_auth_header(token_b),
                json={"interview_id": interview_id},
            ).status_code
            == 404
        )

        with pytest.raises(WebSocketDisconnect) as exc_ws_b:
            with client.websocket_connect(f"/api/interviews/{interview_id}/events?token={token_b}"):
                pass
        assert exc_ws_b.value.code == 4404

        # Admin can inspect User A's profile and interview
        assert client.get(f"/api/profiles/{profile_id}", headers=_auth_header(token_admin)).status_code == 200
        assert client.get(f"/api/interviews/{interview_id}", headers=_auth_header(token_admin)).status_code == 200
        assert len(client.get("/api/profiles", headers=_auth_header(token_admin)).json()) == 1


def test_admin_rbac_voice_config_and_provision_key(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "admin_user_ids", "listed-admin")

    user_token = _make_hs256_token(sub="regular-user", email="user@example.com")
    meta_admin_token = _make_hs256_token(
        sub="meta-admin",
        email="meta@example.com",
        app_metadata={"role": "admin"},
    )
    env_admin_token = _make_hs256_token(sub="listed-admin", email="listed@example.com")

    class _FakeResponse:
        is_error = False
        status_code = 200
        text = ""

        def json(self) -> dict[str, str]:
            return {"agent_id": "interview", "key_id": "k-1", "api_key": "new-key-123"}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return _FakeResponse()

    monkeypatch.setattr("backend.main.httpx.AsyncClient", _FakeAsyncClient)

    with TestClient(app) as client:
        # Non-admin gets 403
        assert (
            client.post(
                "/api/voice/config",
                headers=_auth_header(user_token),
                json={"agent_id": "interview"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/voice/provision-key",
                headers=_auth_header(user_token),
            ).status_code
            == 403
        )

        # Admin via app_metadata.role == "admin" succeeds
        cfg_meta = client.post(
            "/api/voice/config",
            headers=_auth_header(meta_admin_token),
            json={"agent_id": "interview"},
        )
        assert cfg_meta.status_code == 200
        assert cfg_meta.json()["updated"] is True

        prov_meta = client.post(
            "/api/voice/provision-key",
            headers=_auth_header(meta_admin_token),
        )
        assert prov_meta.status_code == 200
        assert prov_meta.json()["key_id"] == "k-1"

        # Admin via ADMIN_USER_IDS env list succeeds
        me_env_admin = client.get("/api/auth/me", headers=_auth_header(env_admin_token))
        assert me_env_admin.status_code == 200
        assert me_env_admin.json()["is_admin"] is True

        cfg_env = client.post(
            "/api/voice/config",
            headers=_auth_header(env_admin_token),
            json={"agent_id": "interview"},
        )
        assert cfg_env.status_code == 200
        assert cfg_env.json()["updated"] is True


def test_verify_supabase_token_jwks_rs256(monkeypatch) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()

    monkeypatch.setattr(settings, "supabase_jwt_secret", "")
    monkeypatch.setattr(settings, "supabase_url", "https://example.supabase.co")
    monkeypatch.setattr(settings, "supabase_jwt_audience", "authenticated")
    monkeypatch.setattr(settings, "admin_user_ids", "")

    class _FakeJWKClient:
        def get_signing_key_from_jwt(self, token: str):
            return SimpleNamespace(key=public_key)

    monkeypatch.setattr("backend.auth._get_jwks_client", lambda url: _FakeJWKClient())

    rs_token = jwt.encode(
        {
            "sub": "jwks-user-1",
            "email": "jwks@example.com",
            "role": "authenticated",
            "aud": "authenticated",
            "app_metadata": {"role": "admin"},
            "exp": int(time.time()) + 300,
        },
        private_key,
        algorithm="RS256",
    )

    user = verify_supabase_token(rs_token)
    assert user.user_id == "jwks-user-1"
    assert user.email == "jwks@example.com"
    assert user.is_admin is True


@pytest.mark.asyncio
async def test_voice_gateway_resolve_session_multitenancy_and_db_fallback(
    isolated_env, monkeypatch
) -> None:
    from backend.models import CandidateProfile, InterviewSession
    from backend.services.interview_orchestrator import build_default_rounds
    from backend.voice_gateway_client.client import VoiceGatewayAgent

    await store.init()
    profile_a = CandidateProfile(
        id="prof-tenant-a",
        user_id="user-a",
        candidate_name="Alice Tenant",
        target_role="Backend Engineer",
    )
    await store.save_profile(profile_a, user_id="user-a")

    gw_agent = VoiceGatewayAgent()

    # 1. With auth_enabled=True and no interview_id/profile_id, do NOT leak user-a's profile
    monkeypatch.setattr(settings, "auth_enabled", True)
    resolved = await gw_agent._resolve_session({"session_id": "gw-no-leak", "agent_config": {}})
    assert resolved is None

    # 2. Even with auth_enabled=False, an explicit nonexistent profile_id/interview_id must not fall back
    monkeypatch.setattr(settings, "auth_enabled", False)
    assert (
        await gw_agent._resolve_session(
            {"session_id": "gw-missing-prof", "agent_config": {"profile_id": "prof-missing"}}
        )
        is None
    )
    assert (
        await gw_agent._resolve_session(
            {"session_id": "gw-missing-int", "agent_config": {"interview_id": "int-missing"}}
        )
        is None
    )

    # 3. With auth_enabled=True and explicit profile_id, DB-backed lookup works after cache eviction
    monkeypatch.setattr(settings, "auth_enabled", True)
    store._profiles.clear()
    store._profile_owners.clear()
    session_from_profile = await gw_agent._resolve_session(
        {"session_id": "gw-prof-a", "agent_config": {"profile_id": profile_a.id}}
    )
    assert session_from_profile is not None
    assert session_from_profile.profile_id == profile_a.id
    assert session_from_profile.user_id == "user-a"

    # 4. Gateway session lookup works from DB after cache eviction
    store._sessions.clear()
    store._session_owners.clear()
    store._gateway_map.clear()
    reloaded_by_gw = await gw_agent._resolve_session(
        {"session_id": "gw-prof-a", "agent_config": {}}
    )
    assert reloaded_by_gw is not None
    assert reloaded_by_gw.id == session_from_profile.id
    assert reloaded_by_gw.user_id == "user-a"

    # 5. Interview session lookup by interview_id works from DB after cache eviction
    existing_session = InterviewSession(
        id="int-db-lookup-a",
        user_id="user-a",
        profile_id=profile_a.id,
        profile=profile_a,
        rounds=build_default_rounds(profile_a),
    )
    await store.save_session(existing_session, user_id="user-a")
    store._sessions.clear()
    store._session_owners.clear()
    reloaded_by_id = await gw_agent._resolve_session(
        {"session_id": "gw-int-a", "agent_config": {"interview_id": existing_session.id}}
    )
    assert reloaded_by_id is not None
    assert reloaded_by_id.id == existing_session.id
    assert reloaded_by_id.user_id == "user-a"

    # 6. Legacy single-tenant fallback still works when auth_enabled=False and no IDs provided
    monkeypatch.setattr(settings, "auth_enabled", False)
    fallback_session = await gw_agent._resolve_session(
        {"session_id": "gw-legacy-fallback", "agent_config": {}}
    )
    assert fallback_session is not None
    assert fallback_session.profile_id == profile_a.id
    assert fallback_session.user_id == profile_a.user_id

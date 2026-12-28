from __future__ import annotations

import time
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.config import settings
from backend.main import app
from backend.rate_limit import SlidingWindowRateLimiter, check_rate_limit, rate_limiter, ws_limiter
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


def _make_hs256_token(sub: str, email: str = "u@example.com") -> str:
    return jwt.encode(
        {
            "sub": sub,
            "email": email,
            "role": "authenticated",
            "aud": "authenticated",
            "iat": int(time.time()),
            "exp": int(time.time()) + 3600,
        },
        TEST_JWT_SECRET,
        algorithm="HS256",
    )


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "voice_gateway_enabled", False)
    monkeypatch.setattr(settings, "database_url", "")
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "auth_enabled", False)
    monkeypatch.setattr(settings, "enforce_https", False)
    monkeypatch.setattr(settings, "environment", "development")
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_llm_requests", 30)
    monkeypatch.setattr(settings, "rate_limit_window_seconds", 60)
    monkeypatch.setattr(settings, "ws_max_connections_per_user", 5)
    monkeypatch.setattr(settings, "ws_max_connections_global", 500)
    monkeypatch.setattr(settings, "supabase_jwt_secret", TEST_JWT_SECRET)
    monkeypatch.setattr(settings, "supabase_jwt_audience", "authenticated")
    monkeypatch.setattr(settings, "supabase_url", "")
    monkeypatch.setattr(type(llm_service), "is_configured", property(lambda self: False))

    store.db_path = str(tmp_path / "rate_limit_test.db")
    store._profiles.clear()
    store._sessions.clear()
    store._gateway_map.clear()
    store._profile_owners.clear()
    store._session_owners.clear()
    rate_limiter.reset()
    ws_limiter.reset()
    yield tmp_path
    rate_limiter.reset()
    ws_limiter.reset()


@pytest.mark.asyncio
async def test_sliding_window_rate_limiter_memory_and_expiry(isolated_env) -> None:
    limiter = SlidingWindowRateLimiter()
    allowed1, rem1, retry1 = await limiter.check_rate_limit("k1", limit=2, window_seconds=10)
    assert (allowed1, rem1, retry1) == (True, 1, 0)

    allowed2, rem2, retry2 = await limiter.check_rate_limit("k1", limit=2, window_seconds=10)
    assert (allowed2, rem2, retry2) == (True, 0, 0)

    allowed3, rem3, retry3 = await limiter.check_rate_limit("k1", limit=2, window_seconds=10)
    assert allowed3 is False
    assert rem3 == 0
    assert 1 <= retry3 <= 10

    # After timestamps age past window, requests are allowed again
    allowed4, rem4, retry4 = limiter._check_memory("k1", limit=2, window_seconds=10, now=time.time() + 11)
    assert (allowed4, rem4, retry4) == (True, 1, 0)

    # Module-level helper delegates to shared limiter
    ok, rem, retry = await check_rate_limit("module-key", limit=1, window_seconds=30)
    assert (ok, rem, retry) == (True, 0, 0)
    ok2, rem2, retry2 = await check_rate_limit("module-key", limit=1, window_seconds=30)
    assert ok2 is False
    assert rem2 == 0
    assert retry2 >= 1


@pytest.mark.asyncio
async def test_sliding_window_redis_sorted_set_and_fallback(isolated_env, monkeypatch) -> None:
    class FakePipeline:
        def __init__(self, zsets: dict[str, dict[str, float]], fail: bool = False) -> None:
            self._zsets = zsets
            self._fail = fail
            self._ops: list[tuple[str, tuple[Any, ...]]] = []

        def zremrangebyscore(self, key: str, _min: Any, max_score: float):
            self._ops.append(("zremrangebyscore", (key, max_score)))
            return self

        def zcard(self, key: str):
            self._ops.append(("zcard", (key,)))
            return self

        def zrange(self, key: str, start: int, end: int, withscores: bool = False):
            self._ops.append(("zrange", (key, start, end, withscores)))
            return self

        def zadd(self, key: str, mapping: dict[str, float]):
            self._ops.append(("zadd", (key, mapping)))
            return self

        def expire(self, key: str, ttl: int):
            self._ops.append(("expire", (key, ttl)))
            return self

        async def execute(self) -> list[Any]:
            if self._fail:
                raise ConnectionError("redis down")
            results: list[Any] = []
            for op, args in self._ops:
                if op == "zremrangebyscore":
                    key, max_score = args
                    z = self._zsets.setdefault(key, {})
                    removed = [m for m, s in z.items() if s <= max_score]
                    for m in removed:
                        del z[m]
                    results.append(len(removed))
                elif op == "zcard":
                    (key,) = args
                    results.append(len(self._zsets.get(key, {})))
                elif op == "zrange":
                    key, start, end, withscores = args
                    items = sorted(self._zsets.get(key, {}).items(), key=lambda kv: kv[1])
                    sliced = items[start : end + 1]
                    results.append(sliced if withscores else [m for m, _ in sliced])
                elif op == "zadd":
                    key, mapping = args
                    z = self._zsets.setdefault(key, {})
                    z.update(mapping)
                    results.append(len(mapping))
                elif op == "expire":
                    results.append(True)
            return results

    class FakeRedis:
        def __init__(self, fail: bool = False) -> None:
            self.zsets: dict[str, dict[str, float]] = {}
            self.fail = fail

        def pipeline(self, transaction: bool = True) -> FakePipeline:
            return FakePipeline(self.zsets, fail=self.fail)

    fake_redis = FakeRedis()
    limiter = SlidingWindowRateLimiter()
    monkeypatch.setattr(settings, "redis_url", "redis://localhost:6379/0")
    monkeypatch.setattr(limiter, "_get_redis_client", lambda: fake_redis)

    ok1, rem1, retry1 = await limiter.check_rate_limit("user:1", limit=2, window_seconds=60)
    ok2, rem2, retry2 = await limiter.check_rate_limit("user:1", limit=2, window_seconds=60)
    ok3, rem3, retry3 = await limiter.check_rate_limit("user:1", limit=2, window_seconds=60)

    assert (ok1, rem1, retry1) == (True, 1, 0)
    assert (ok2, rem2, retry2) == (True, 0, 0)
    assert ok3 is False and rem3 == 0 and retry3 >= 1

    # Simulate Redis outage -> falls back seamlessly to in-memory deque
    fake_redis.fail = True
    ok_fb, rem_fb, retry_fb = await limiter.check_rate_limit("user:fallback", limit=1, window_seconds=60)
    ok_fb2, rem_fb2, retry_fb2 = await limiter.check_rate_limit("user:fallback", limit=1, window_seconds=60)
    assert (ok_fb, rem_fb, retry_fb) == (True, 0, 0)
    assert ok_fb2 is False and rem_fb2 == 0 and retry_fb2 >= 1


def test_http_llm_endpoints_enforce_rate_limit(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_llm_requests", 2)
    monkeypatch.setattr(settings, "rate_limit_window_seconds", 60)

    with TestClient(app) as client:
        r1 = client.post(
            "/api/profiles/analyze",
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        )
        assert r1.status_code == 200
        profile_id = r1.json()["id"]

        # Create interview (non-LLM endpoint, not rate limited)
        iv = client.post("/api/interviews", json={"profile_id": profile_id, "questions_per_round": 2})
        assert iv.status_code == 200
        interview_id = iv.json()["id"]

        # 2nd LLM request (turn) succeeds
        r2 = client.post(
            f"/api/interviews/{interview_id}/turn",
            json={"text": "I built the streaming gateway with FastAPI and Redis pub/sub."},
        )
        assert r2.status_code == 200

        # 3rd LLM request (report) exceeds limit of 2 -> 429 with headers
        r3 = client.post(f"/api/interviews/{interview_id}/report")
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1
        assert r3.headers["X-RateLimit-Limit"] == "2"
        assert r3.headers["X-RateLimit-Remaining"] == "0"

        # Upload endpoint is also rate-limited
        r4 = client.post(
            "/api/profiles/upload",
            files={"file": ("resume.txt", SAMPLE_RESUME.encode("utf-8"), "text/plain")},
            data={"target_role": "Backend Engineer"},
        )
        assert r4.status_code == 429
        assert "Retry-After" in r4.headers

        # Disabling rate limit bypasses enforcement
        monkeypatch.setattr(settings, "rate_limit_enabled", False)
        r5 = client.post(f"/api/interviews/{interview_id}/report")
        assert r5.status_code == 200


def test_rate_limit_isolated_per_authenticated_user(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_llm_requests", 1)
    monkeypatch.setattr(settings, "rate_limit_window_seconds", 60)

    token_a = _make_hs256_token("user-a", "a@example.com")
    token_b = _make_hs256_token("user-b", "b@example.com")

    with TestClient(app) as client:
        assert client.post(
            "/api/profiles/analyze",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        ).status_code == 200

        # user-a is now rate-limited
        assert client.post(
            "/api/profiles/analyze",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        ).status_code == 429

        # user-b still has full quota
        assert client.post(
            "/api/profiles/analyze",
            headers={"Authorization": f"Bearer {token_b}"},
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        ).status_code == 200


def test_websocket_per_user_and_global_connection_caps(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "ws_max_connections_per_user", 2)
    monkeypatch.setattr(settings, "ws_max_connections_global", 10)

    with TestClient(app) as client:
        prof = client.post(
            "/api/profiles/analyze",
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        )
        assert prof.status_code == 200
        iv = client.post("/api/interviews", json={"profile_id": prof.json()["id"]})
        assert iv.status_code == 200
        interview_id = iv.json()["id"]

        with client.websocket_connect(f"/api/interviews/{interview_id}/events") as ws1:
            ws1.send_text("ping")
            assert ws1.receive_json() == {"type": "pong"}

            with client.websocket_connect(f"/api/interviews/{interview_id}/events") as ws2:
                ws2.send_text("ping")
                assert ws2.receive_json() == {"type": "pong"}
                assert ws_limiter.active_count("dev-local") == 2

                # 3rd connection exceeds per-user cap of 2 -> closed with 4429
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    with client.websocket_connect(f"/api/interviews/{interview_id}/events"):
                        pass
                assert exc_info.value.code == 4429

            # After ws2 disconnects, slot is released
            assert ws_limiter.active_count("dev-local") == 1
            with client.websocket_connect(f"/api/interviews/{interview_id}/events") as ws3:
                ws3.send_text("ping")
                assert ws3.receive_json() == {"type": "pong"}

        assert ws_limiter.active_count() == 0


def test_websocket_global_cap_across_users(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "ws_max_connections_per_user", 5)
    monkeypatch.setattr(settings, "ws_max_connections_global", 2)

    token_a = _make_hs256_token("user-a", "a@example.com")
    token_b = _make_hs256_token("user-b", "b@example.com")

    with TestClient(app) as client:
        prof_a = client.post(
            "/api/profiles/analyze",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        ).json()
        iv_a = client.post(
            "/api/interviews",
            headers={"Authorization": f"Bearer {token_a}"},
            json={"profile_id": prof_a["id"]},
        ).json()["id"]

        prof_b = client.post(
            "/api/profiles/analyze",
            headers={"Authorization": f"Bearer {token_b}"},
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        ).json()
        iv_b = client.post(
            "/api/interviews",
            headers={"Authorization": f"Bearer {token_b}"},
            json={"profile_id": prof_b["id"]},
        ).json()["id"]

        with client.websocket_connect(f"/api/interviews/{iv_a}/events?token={token_a}") as wsa:
            wsa.send_text("ping")
            assert wsa.receive_json() == {"type": "pong"}

            with client.websocket_connect(f"/api/interviews/{iv_b}/events?token={token_b}") as wsb:
                wsb.send_text("ping")
                assert wsb.receive_json() == {"type": "pong"}
                assert ws_limiter.active_count() == 2

                # Global cap (2) reached even though user-b is below per-user cap (5)
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    with client.websocket_connect(f"/api/interviews/{iv_b}/events?token={token_b}"):
                        pass
                assert exc_info.value.code == 4429

        assert ws_limiter.active_count() == 0


def test_https_and_wss_enforcement(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "enforce_https", True)

    with TestClient(app) as client:
        # HTTP request to non-exempt endpoint redirects 307 to https://
        redir = client.get("/api/profiles", follow_redirects=False)
        assert redir.status_code == 307
        assert redir.headers["location"].startswith("https://")
        assert redir.headers["location"].endswith("/api/profiles")

        # Health & readiness probes are exempt from redirect
        assert client.get("/api/health", follow_redirects=False).status_code == 200
        assert client.get("/api/ready", follow_redirects=False).status_code == 200

        # Request with X-Forwarded-Proto: https succeeds and sets HSTS header
        https_resp = client.get(
            "/api/profiles",
            headers={"X-Forwarded-Proto": "https"},
            follow_redirects=False,
        )
        assert https_resp.status_code == 200
        assert (
            https_resp.headers["Strict-Transport-Security"]
            == "max-age=31536000; includeSubDomains"
        )

        # Create profile & interview over HTTPS
        prof = client.post(
            "/api/profiles/analyze",
            headers={"X-Forwarded-Proto": "https"},
            json={"resume_text": SAMPLE_RESUME, "target_role": "Backend Engineer"},
        )
        assert prof.status_code == 200
        iv = client.post(
            "/api/interviews",
            headers={"X-Forwarded-Proto": "https"},
            json={"profile_id": prof.json()["id"]},
        )
        assert iv.status_code == 200
        interview_id = iv.json()["id"]

        # Non-TLS WebSocket is rejected with close code 4403
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(f"/api/interviews/{interview_id}/events"):
                pass
        assert exc_info.value.code == 4403

        # TLS WebSocket (X-Forwarded-Proto: https) is allowed
        with client.websocket_connect(
            f"/api/interviews/{interview_id}/events",
            headers={"X-Forwarded-Proto": "https"},
        ) as ws:
            ws.send_text("ping")
            assert ws.receive_json() == {"type": "pong"}


def test_lifespan_calls_validate_production_settings(isolated_env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(settings, "database_url", "")

    with pytest.raises(ValueError, match="DATABASE_URL"):
        with TestClient(app):
            pass

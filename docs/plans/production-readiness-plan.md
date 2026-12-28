# Production Readiness Implementation Plan

## Goal
Upgrade Interview Studio from a single-node local prototype to a production-ready, multi-tenant platform with Supabase Auth & Admin RBAC, Async SQLAlchemy + PostgreSQL + Alembic + Redis Pub/Sub, sliding-window Rate Limiting + WebSocket caps + HTTPS/WSS enforcement, OpenTelemetry tracing/metrics + JSON logging, and Docker + GitHub Actions CI.

## Global Constraints
1. **Zero regressions**: All 65 existing backend tests (`pytest -v`) and frontend build (`cd frontend && ./node_modules/.bin/tsc -b && ./node_modules/.bin/vite build`) MUST continue passing after every task.
2. **Local dev & test ergonomics**: When `AUTH_ENABLED=false` (default), `DATABASE_URL=""`, `REDIS_URL=""`, and `OTEL_ENABLED=false`, the app and test suite MUST run with zero external infrastructure (SQLite `aiosqlite`, in-memory pub/sub & rate limiter, local dev user `dev-local`, noop telemetry).
3. **Production safety**: When `ENVIRONMENT=production`, default dev keys (`dev-interview-key`, `dev-admin-key-change-me`), missing auth secrets (when `AUTH_ENABLED=true`), or SQLite fallback MUST fail fast at startup.
4. **No secrets in repo**: Never commit real API keys, JWT secrets, or DB passwords; document all env vars in `.env.example`.
5. **Clean test output**: New tests must pass cleanly without unhandled warnings or network calls.

---

### Task 1: Dependencies, Production Config & Secrets Hygiene

**Files to modify / create:**
- `pyproject.toml`
- `backend/config.py`
- `.env.example`
- `tests/test_config_prod.py`

**Requirements:**
1. Add required runtime dependencies to `pyproject.toml`: `sqlalchemy[asyncio]>=2.0.36`, `asyncpg>=0.30.0`, `greenlet>=3.1.0`, `alembic>=1.14.0`, `redis>=5.2.0`, `PyJWT[crypto]>=2.9.0`, `opentelemetry-api>=1.28.0`, `opentelemetry-sdk>=1.28.0`, `opentelemetry-exporter-otlp-proto-http>=1.28.0`, `opentelemetry-instrumentation-fastapi>=0.49b0`. Install them into `.venv` so subsequent tasks can import and test them.
2. Extend `Settings` in `backend/config.py` with:
   - `environment: Literal["development", "staging", "production"] = "development"`
   - `auth_enabled: bool = False`
   - `supabase_url: str = ""`
   - `supabase_anon_key: str = ""`
   - `supabase_jwt_secret: str = ""`
   - `supabase_jwt_audience: str = "authenticated"`
   - `admin_user_ids: str = ""` (plus `@property def admin_user_id_set(self) -> set[str]`)
   - `database_url: str = ""` (plus `@property def effective_database_url(self) -> str` returning normalized `postgresql+asyncpg://...` if `database_url` starts with `postgres://` or `postgresql://`, or `sqlite+aiosqlite:///{self.database_path}` when empty)
   - `redis_url: str = ""`
   - `cache_max_entries: int = 500`
   - `cache_ttl_seconds: int = 900`
   - `rate_limit_enabled: bool = True`
   - `rate_limit_llm_requests: int = 30`
   - `rate_limit_window_seconds: int = 60`
   - `ws_max_connections_per_user: int = 5`
   - `ws_max_connections_global: int = 500`
   - `otel_enabled: bool = False`
   - `otel_service_name: str = "interview-studio-api"`
   - `otel_exporter_otlp_endpoint: str = ""`
   - `log_format: Literal["text", "json"] = "text"`
   - `enforce_https: bool = False`
   - `validate_production_settings(self) -> None`: in `environment == "production"`, raise `ValueError` if:
     - `voice_gateway_enabled` and `voice_gateway_agent_key == "dev-interview-key"` or `voice_gateway_admin_key == "dev-admin-key-change-me"`
     - `auth_enabled` is `True` and neither `supabase_jwt_secret.strip()` nor `supabase_url.strip()` is set
     - not `database_url.strip()` or `effective_database_url.startswith("sqlite")`
     - `"*"` in `cors_origins_list`
3. Update `.env.example` with documented sections for Environment, Supabase Auth, PostgreSQL, Redis, Rate Limiting, OpenTelemetry, and HTTPS.
4. Write `tests/test_config_prod.py` verifying `effective_database_url` normalization (`postgres://`, `postgresql://`, empty -> sqlite), `admin_user_id_set`, and every `validate_production_settings()` failure & pass case.

---

### Task 2: Async SQLAlchemy, PostgreSQL, Alembic, Bounded Cache & Redis Pub/Sub

**Files to modify / create:**
- `backend/db.py` (new)
- `alembic.ini` (new)
- `alembic/env.py` (new)
- `alembic/script.py.mako` (new)
- `alembic/versions/0001_initial_schema.py` (new)
- `backend/store.py`
- `tests/test_store_and_pubsub.py` (new)

**Requirements:**
1. Create `backend/db.py` using SQLAlchemy 2.0 `AsyncEngine` / `async_sessionmaker`:
   - ORM models inheriting `DeclarativeBase`:
     - `ProfileRow` (`__tablename__ = "profiles"`): `id` (String PK), `user_id` (String, index=True, nullable=False, default `"dev-local"`), `payload` (Text), `created_at` (String, nullable=False).
     - `InterviewRow` (`__tablename__ = "interviews"`): `id` (String PK), `user_id` (String, index=True, nullable=False, default `"dev-local"`), `gateway_session_id` (String, index=True, nullable=True), `payload` (Text), `updated_at` (String, nullable=False).
   - Helper `create_db_engine(url: str)` configuring SQLite `WAL` + `busy_timeout` + `synchronous=NORMAL` via `connect` event listener when using SQLite, and `pool_pre_ping=True` when using PostgreSQL.
2. Create Alembic migration setup (`alembic.ini`, `alembic/env.py`, `alembic/script.py.mako`, `alembic/versions/0001_initial_schema.py`) creating `profiles` and `interviews` tables with `user_id` and `gateway_session_id` indexes, reading URL from `settings.effective_database_url`.
3. Refactor `backend/store.py`:
   - Add a `BoundedTTLCache[K, V]` class (`OrderedDict`-based LRU + TTL eviction) and use it for `_profiles`, `_sessions`, `_gateway_map`, and `_session_locks` (bounded by `settings.cache_max_entries` and `settings.cache_ttl_seconds`) so memory never grows unboundedly.
   - Replace raw `aiosqlite` calls with Async SQLAlchemy (`backend/db.py`). Handle existing legacy SQLite DBs gracefully (if `profiles`/`interviews` table already exists without `user_id` column, add `user_id TEXT NOT NULL DEFAULT 'dev-local'` during `init()` so existing `interview_platform.db` upgrades cleanly).
   - Support `user_id` filtering in `list_profiles(user_id: str | None = None)` and `list_sessions(user_id: str | None = None)`, plus async DB-backed fetchers `aget_profile(profile_id)` and `aget_session(interview_id)` that fall back to DB on cache miss (for multi-instance Postgres deployments) while preserving existing sync `get_profile`/`get_session`/`get_by_gateway_session` methods for backwards compatibility.
   - Upgrade `SessionEventBus` to support Redis Pub/Sub (`redis.asyncio`) when `settings.redis_url` is set: `start()` subscribes to `interview:events:*` pattern channel and forwards messages to local subscribers; `publish()` publishes to Redis (and falls back to local delivery if Redis is unavailable/unset); `close_all()` cleanly cancels the Redis listener and closes the Redis client.
4. Write `tests/test_store_and_pubsub.py` testing:
   - Async SQLAlchemy CRUD + legacy SQLite schema migration + `user_id` scoping
   - Bounded cache LRU eviction & DB fallback via `aget_profile` / `aget_session`
   - `SessionEventBus` in-memory delivery and Redis Pub/Sub publish/receive with a fake async Redis client.

---

### Task 3: Supabase Auth (JWT/JWKS), Multi-Tenancy & Admin RBAC

**Files to modify / create:**
- `backend/auth.py` (new)
- `backend/models.py`
- `backend/main.py`
- `frontend/package.json` (add `@supabase/supabase-js`)
- `frontend/src/lib/supabase.ts` (new)
- `frontend/src/App.tsx`
- `frontend/src/styles.css`
- `tests/test_auth_multitenancy.py` (new)

**Requirements:**
1. Add `user_id: str = "dev-local"` to `CandidateProfile` and `InterviewSession` in `backend/models.py`.
2. Create `backend/auth.py`:
   - `AuthenticatedUser` dataclass/BaseModel: `user_id: str`, `email: str = ""`, `role: str = "authenticated"`, `is_admin: bool = False`.
   - `verify_supabase_token(token: str) -> AuthenticatedUser`:
     - Inspect unverified JWT header `alg`:
       - If `HS256` and `settings.supabase_jwt_secret`: verify with `jwt.decode(..., settings.supabase_jwt_secret, algorithms=["HS256"], audience=settings.supabase_jwt_audience)`.
       - Otherwise if `settings.supabase_url`: verify via `jwt.PyJWKClient(f"{settings.supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json")` (cached) with `algorithms=["RS256", "ES256"]`.
     - Extract `sub` as `user_id`, `email`, `role`, and compute `is_admin = (app_metadata.get("role") == "admin") or (user_id in settings.admin_user_id_set)`.
     - Raise `HTTPException(401, ...)` on expired/invalid/missing token.
   - Dependencies: `get_current_user`, `require_admin` (403 if not `is_admin`), `authenticate_websocket(websocket)` (reads `token` query param or `Authorization` header).
   - When `settings.auth_enabled` is `False`, return `AuthenticatedUser(user_id="dev-local", email="dev@local", role="admin", is_admin=True)`.
3. Wire auth & multi-tenancy into `backend/main.py`:
   - Add `GET /api/auth/me` returning current user info + `auth_enabled` flag.
   - Protect `/api/profiles*`, `/api/interviews*`, and `/api/voice/sessions*` + `/api/voice/offer` with `Depends(get_current_user)`.
   - Stamp `user_id = user.user_id` when creating profiles and interviews; enforce ownership checks (404 if profile/session belongs to another user and caller is not admin) on all profile/interview GET/POST/WS/voice-session routes.
   - Protect `/api/voice/config` and `/api/voice/provision-key` with `Depends(require_admin)`.
   - Authenticate `/api/interviews/{interview_id}/events` WebSocket via `authenticate_websocket` (close `4401` on invalid token, `4404` on missing/unauthorized interview).
4. Frontend Supabase Auth UI (`frontend/src/lib/supabase.ts`, `frontend/src/App.tsx`, `frontend/src/styles.css`):
   - Install `@supabase/supabase-js` in `frontend/`.
   - Create `frontend/src/lib/supabase.ts` exporting `supabase` client when `VITE_SUPABASE_URL` & `VITE_SUPABASE_ANON_KEY` are set (null otherwise), plus `isSupabaseConfigured`.
   - In `App.tsx`: when `isSupabaseConfigured` is true and no session is active, render a clean Sign In / Sign Up / Continue with Google card matching the existing design system; once signed in, attach `Authorization: Bearer <token>` to all `api()` calls, pass `?token=<token>` on WebSocket URL, and show a Sign Out button in the rail. When `isSupabaseConfigured` is false, keep the existing zero-friction local flow unchanged.
5. Write `tests/test_auth_multitenancy.py` testing:
   - `auth_enabled=False` dev bypass works
   - `auth_enabled=True` rejects missing/expired/invalid JWT with 401
   - Valid HS256 JWT creates/reads own profiles & interviews, gets 404 when accessing another user's profile/interview/WS
   - Non-admin gets 403 on `/api/voice/config` and `/api/voice/provision-key`; admin (`app_metadata.role == "admin"` or `ADMIN_USER_IDS`) gets 200 (or reaches handler).

---

### Task 4: Rate Limiting, WebSocket Connection Caps & HTTPS/WSS Enforcement

**Files to modify / create:**
- `backend/rate_limit.py` (new)
- `backend/main.py`
- `tests/test_rate_limit_and_security.py` (new)

**Requirements:**
1. Create `backend/rate_limit.py`:
   - `SlidingWindowRateLimiter`: supports Redis (`redis.asyncio` sorted set window) when `settings.redis_url` is set, with async-safe in-memory `deque` fallback when unset or Redis errors.
   - `check_rate_limit(key: str, limit: int, window_seconds: int) -> tuple[bool, int, int]` returning `(allowed, remaining, retry_after_seconds)`.
   - FastAPI dependency `enforce_llm_rate_limit`: keys by `user:{user.user_id}` when authenticated (or `ip:{client_ip}`), enforces `settings.rate_limit_llm_requests` per `settings.rate_limit_window_seconds`, skips when `settings.rate_limit_enabled` is `False`, raises `HTTPException(429, detail=..., headers={"Retry-After": ..., "X-RateLimit-Limit": ..., "X-RateLimit-Remaining": "0"})` when exceeded.
   - `WebSocketConnectionLimiter`: tracks active connections per `user_id` and globally; `acquire(user_id) -> bool` enforces `ws_max_connections_per_user` and `ws_max_connections_global`, `release(user_id)` decrements in `finally`.
2. Wire into `backend/main.py`:
   - Apply `Depends(enforce_llm_rate_limit)` to `POST /api/profiles/analyze`, `POST /api/profiles/upload`, `POST /api/interviews/{interview_id}/turn`, and `POST /api/interviews/{interview_id}/report`.
   - Enforce `ws_limiter` in `/api/interviews/{interview_id}/events` (close with code `4429` when limit reached; always `release` in `finally`).
   - Add HTTPS/WSS enforcement middleware: when `settings.enforce_https` or `settings.environment == "production"`, inspect `X-Forwarded-Proto` / `request.url.scheme` (exempting `/api/health` and `/api/ready` for load-balancer probes): redirect HTTP to HTTPS (307) and set `Strict-Transport-Security: max-age=31536000; includeSubDomains` on HTTPS responses; reject non-TLS WebSockets with close code `4403`.
   - Call `settings.validate_production_settings()` at startup in `lifespan`.
3. Write `tests/test_rate_limit_and_security.py` testing:
   - Rate limit allows up to N requests then returns 429 with `Retry-After`
   - WebSocket per-user & global cap closes excess connections with `4429` and releases on disconnect
   - HTTPS enforcement redirects HTTP (307), allows `/api/health` and `/api/ready`, and sets HSTS on HTTPS requests.

---

### Task 5: OpenTelemetry Tracing, Metrics & Structured JSON Logging

**Files to modify / create:**
- `backend/telemetry.py` (new)
- `backend/main.py`
- `backend/services/llm_client.py`
- `backend/voice_gateway_client/client.py`
- `tests/test_telemetry.py` (new)

**Requirements:**
1. Create `backend/telemetry.py`:
   - `JsonLogFormatter(logging.Formatter)`: outputs single-line JSON with `timestamp`, `level`, `logger`, `message`, plus `request_id` (from `contextvars.ContextVar`), `trace_id`/`span_id` (when inside an active OTel span), and exception info if present.
   - `configure_logging(log_level: str, log_format: str)` configuring root logger cleanly without duplicate handlers.
   - `setup_telemetry(app: FastAPI, settings)` initializing `TracerProvider` + `MeterProvider` (exporting via `OTLPSpanExporter` / `OTLPMetricExporter` when `settings.otel_enabled` and `settings.otel_exporter_otlp_endpoint` are set, otherwise lightweight noop/local providers) and calling `FastAPIInstrumentor.instrument_app(app)` when `settings.otel_enabled` is `True`.
   - Metric recording functions (safe no-ops if OTel isn't initialized):
     - `record_llm_call(model: str, operation: str, duration_ms: float, status: str, prompt_tokens: int = 0, completion_tokens: int = 0)`
     - `record_llm_failover(from_model: str, to_model: str, reason: str)`
     - `record_voice_error(code: str)`
     - `set_request_id(request_id: str)` / `get_request_id()` contextvar helpers.
2. Wire into:
   - `backend/main.py`: call `configure_logging` and `setup_telemetry`, set `request_id` contextvar in request middleware.
   - `backend/services/llm_client.py`: wrap `complete_json` and `stream_sentences` candidate calls with OTel spans + `record_llm_call` (extracting token usage from `resp.usage` when present) and `record_llm_failover` on failover.
   - `backend/voice_gateway_client/client.py`: call `record_voice_error` on turn/connection errors.
3. Write `tests/test_telemetry.py` testing:
   - `JsonLogFormatter` produces valid JSON with `request_id` and `trace_id`
   - `record_llm_call`, `record_llm_failover`, `record_voice_error` execute cleanly and record metrics with an in-memory OTel `InMemoryMetricReader`.

---

### Task 6: Dockerization, Nginx Frontend, Docker Compose & GitHub Actions CI

**Files to modify / create:**
- `Dockerfile.backend` (new)
- `frontend/Dockerfile` (new)
- `frontend/nginx.conf` (new)
- `docker-compose.yml` (new)
- `.dockerignore` (new)
- `.github/workflows/ci.yml` (new)
- `README.md`

**Requirements:**
1. `Dockerfile.backend`: multi-stage Python 3.12-slim build, installs project dependencies cleanly, runs as non-root user `appuser`, runs `alembic upgrade head && uvicorn backend.main:app --host 0.0.0.0 --port 8000`, includes `HEALTHCHECK` against `http://127.0.0.1:8000/api/ready`.
2. `frontend/Dockerfile` & `frontend/nginx.conf`: multi-stage Node 22-alpine build (`npm ci && npm run build`) -> `nginx:1.27-alpine` serving `/usr/share/nginx/html`, SPA `try_files`, reverse-proxying `/api/` (including WebSocket `Upgrade`/`Connection` headers) to `http://backend:8000`, plus security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).
3. `docker-compose.yml`: defines `postgres` (`postgres:16-alpine` with healthcheck), `redis` (`redis:7-alpine` with healthcheck), `backend` (depends_on healthy postgres & redis, env vars from `.env` with no hardcoded prod secrets), and `frontend` (port `8080:80`).
4. `.dockerignore`: excludes `.git`, `.venv`, `frontend/node_modules`, `*.db*`, `.env`, `.superpowers`, `.pytest_cache`, `__pycache__`.
5. `.github/workflows/ci.yml`: triggers on `push` (`main`) and `pull_request`; two jobs:
   - `backend`: Python 3.12, installs deps, runs `pytest -v`, runs Alembic upgrade check against a temporary SQLite DB.
   - `frontend`: Node 22, `npm ci`, `npm run build` (`tsc -b && vite build`).
6. Update `README.md` with a concise **Production Deployment** section covering Supabase Auth, PostgreSQL + Alembic, Redis Pub/Sub & Rate Limiting, OpenTelemetry, Docker Compose, and CI.

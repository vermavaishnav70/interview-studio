# Interview Studio

Resume-aware mock interviews with adaptive HR, technical, and behavioral rounds, live voice through Voice Gateway, and a coaching report based on the interview transcript.

## Run the API

Python 3.11–3.13 is required by `pyproject.toml`.

```bash
uv sync
uv run uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The API works without an LLM key using local resume extraction and interview prompts. To enable LLM-assisted profile analysis, question generation, and report commentary, add these optional settings to `.env`:

```dotenv
OPENAI_API_KEY=your-key
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

The default database is `interview_platform.db` in the project directory. Set `DATABASE_PATH` to change it.

## Voice Gateway

The voice bridge is enabled by default and connects to `ws://127.0.0.1:7860/ws/agent` with agent ID `interview` and key `dev-interview-key`. These defaults match the development example in `CONNECTING_AGENTS.md`. Start the gateway with that agent key configured, then start this API. Configure the HTTP URL, WebSocket URL, agent ID, agent key, and optional admin key with `VOICE_GATEWAY_HTTP_URL`, `VOICE_GATEWAY_WS_URL`, `VOICE_GATEWAY_AGENT_ID`, `VOICE_GATEWAY_AGENT_KEY`, and `VOICE_GATEWAY_ADMIN_KEY`.

The app exposes a status endpoint at `/api/voice/status`, a Voice Gateway session and WebRTC signaling proxy, and the UI event stream at `/api/interviews/{interview_id}/events`. Browser microphone use requires localhost or HTTPS.

## Main API flow

1. `POST /api/profiles/upload` with multipart fields `file`, `target_role`, and `job_description`, or use `POST /api/profiles/analyze` with `resume_text`.
2. `POST /api/interviews` with the returned `profile_id`.
3. Submit text responses through `POST /api/interviews/{id}/turn`, or start a gateway WebRTC session through `/api/voice/sessions` and `/api/voice/offer`.
4. Read the final coaching report at `GET /api/interviews/{id}` or regenerate it with `POST /api/interviews/{id}/report`.

Interactive API docs are available at `/docs` while the backend is running.

## Run the client

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The client talks to the API at `http://127.0.0.1:8000`; set `VITE_API_URL` before starting Vite to use a different API address.

## UI components and Tailwind

The client uses React, TypeScript, and Vite. shadcn-style components live in `frontend/src/components/ui`; both TypeScript and Vite resolve the `@/` alias to `frontend/src`. `frontend/components.json` records these paths. Tailwind is not installed in this starter; the app's current screens use `src/styles.css`.

To enable Tailwind v4 and let the shadcn CLI add more components:

```bash
cd frontend
npm install -D tailwindcss @tailwindcss/vite
npx shadcn@latest init
```

Then add `import tailwindcss from "@tailwindcss/vite"` to `vite.config.ts` and include `tailwindcss()` in its `plugins` array. Add `@import "tailwindcss";` after the font import at the top of `src/styles.css`. Keep the configured `@/components/ui` alias: shadcn's generated component imports rely on it.

## Production Deployment

See [`.env.example`](.env.example) for the full configuration surface. When `ENVIRONMENT=production`, startup validates that `DATABASE_URL` is non-SQLite, `CORS_ORIGINS` has no `*` wildcard, Voice Gateway dev keys are replaced (if `VOICE_GATEWAY_ENABLED=true`), and `SUPABASE_JWT_SECRET` or `SUPABASE_URL` is set (if `AUTH_ENABLED=true`).

### 1. Supabase Auth & Admin RBAC
- Backend: set `AUTH_ENABLED=true`, `SUPABASE_URL`, `SUPABASE_JWT_SECRET` (or rely on JWKS via `SUPABASE_URL`), `SUPABASE_JWT_AUDIENCE=authenticated`, and comma-separated `ADMIN_USER_IDS`.
- Frontend: pass `VITE_SUPABASE_URL` and `VITE_SUPABASE_ANON_KEY` at build time so the client attaches Supabase JWTs to REST and WebSocket calls.

### 2. PostgreSQL & Alembic Migrations
- Set `DATABASE_URL` to a PostgreSQL URL (`postgresql+asyncpg://...`, `postgresql://...`, or `postgres://...`).
- Apply schema migrations before starting workers:
  ```bash
  alembic upgrade head
  ```
- Readiness and liveness probes are exposed at `/api/ready` (returns `503` if DB connectivity fails) and `/api/health`.

### 3. Redis Pub/Sub, Rate Limiting & Transport Security
- Set `REDIS_URL=redis://...` for multi-worker interview event pub/sub and distributed sliding-window rate limiting (`RATE_LIMIT_ENABLED`, `RATE_LIMIT_LLM_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS`).
- WebSocket concurrency caps are configured via `WS_MAX_CONNECTIONS_PER_USER` and `WS_MAX_CONNECTIONS_GLOBAL`.
- Set `ENFORCE_HTTPS=true` (automatic when `ENVIRONMENT=production`) behind a TLS-terminating proxy forwarding `X-Forwarded-Proto: https`.

### 4. OpenTelemetry & Structured Logging
- Set `OTEL_ENABLED=true`, `OTEL_SERVICE_NAME`, and `OTEL_EXPORTER_OTLP_ENDPOINT` (OTLP/HTTP collector) to emit traces and request/LLM metrics.
- Set `LOG_FORMAT=json` for structured JSON logs correlated with `request_id` and trace/span IDs.

### 5. Docker Compose
```bash
cp .env.example .env
# Edit .env with your LLM keys, Postgres password, and staging/production secrets
docker compose up --build
```
- `postgres` (`postgres:16-alpine`) and `redis` (`redis:7-alpine`) start with health checks before `backend` (`Dockerfile.backend`), which runs `alembic upgrade head` and `uvicorn` as non-root `appuser`.
- `frontend` (`frontend/Dockerfile` + `frontend/nginx.conf`) builds with `VITE_API_URL=""` by default and serves the SPA on `http://127.0.0.1:8080` (both `backend` and `frontend` bind to `127.0.0.1` by default), reverse-proxying `/api/` (REST and WebSockets) to `backend:8000` with security headers.
- Compose does **not** bundle a Voice Gateway service. For **text-only** container deployments, set `VOICE_GATEWAY_ENABLED=false` in `.env`. To connect containers to a Voice Gateway running on the host or another service, set `VOICE_GATEWAY_HTTP_URL` and `VOICE_GATEWAY_WS_URL` to a container-reachable address (for example `http://host.docker.internal:7860` and `ws://host.docker.internal:7860/ws/agent` on macOS/Windows, or a shared Docker network hostname) and ensure the gateway binds to an interface reachable from the container (not `127.0.0.1` only). Remote non-loopback gateways must use `https://` and `wss://`.

### 6. Continuous Integration
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on pushes to `main` and on pull requests:
  - **backend**: Python 3.12, `pytest -v`, and `alembic -x url=sqlite+aiosqlite:///... upgrade head`.
  - **frontend**: Node 22, `npm ci`, and `npm run build` (`tsc -b && vite build`).

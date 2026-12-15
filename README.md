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

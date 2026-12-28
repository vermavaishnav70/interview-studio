---
name: interview-studio-resume
description: Use for Interview Studio resume matching, Mindtickle SWE Intern / Applied AI / Backend / Full-Stack AI role evidence, FastAPI, PostgreSQL, Redis, Supabase Auth, OpenTelemetry, LLM guardrails, and AI-native debugging.
---

# Interview Studio — Resume Knowledge

**Provides:** Compact, detailed, ultra-short, and Mindtickle-tailored resume bullets, production architecture evidence, hybrid LLM evaluation, failure-mode debugging stories, multi-tenancy, observability, and automated test coverage.

**Relevant roles:** Software Engineer Intern (Mindtickle / Product SWE), Applied AI Engineer, Voice AI Engineer, Backend Engineer, Full-Stack AI Engineer.

# Resume Project Entry — Interview Studio

**Interview Studio — Production Real-Time Voice-First AI Technical Mock Interview Platform**  
`Python` · `FastAPI` · `Async SQLAlchemy 2.0` · `PostgreSQL` · `Alembic` · `Redis (Pub/Sub & Rate Limiting)` · `Supabase Auth (JWT/JWKS)` · `OpenTelemetry` · `Axiom` · `WebSockets` · `WebRTC` · `React 19` · `TypeScript` · `Vite` · `Docker` · `Nginx` · `Railway` · `Vercel` · `GitHub Actions` · `Pytest`  
**GitHub:** https://github.com/vermavaishnav70/interview-studio

---

## Option A: Compact 1-Page Resume (3 Bullets — ATS Ready)

- **Architected a production, multi-tenant voice-first AI technical interview platform** in Python (FastAPI) and React 19/TypeScript, integrating Supabase Auth (HS256/JWKS JWT verification + Admin RBAC), Async SQLAlchemy/PostgreSQL with Alembic migrations, bounded LRU/TTL caching, and Redis Pub/Sub for horizontal WebSocket scaling alongside a decoupled WebRTC Voice Gateway bridge.
- **Built a deterministic Layer-2 Turn Guard (`< 0.1 ms`) and hybrid LLM + rubric evaluation engine** that blocks prompt injections, VAD cutoffs, and score-override attempts before generation, catches factually wrong/buzzword-stuffed technical claims (`<= 2/5`), and generates targeted follow-up probes and personalized coaching scorecards.
- **Engineered low-latency sentence-streaming LLM failover and production observability** across OpenAI, Gemini (`reasoning_effort="none"`), and Groq with circuit-breaker cooldowns, Redis sliding-window rate limiting (`429`) & WebSocket caps (`4429`), OpenTelemetry tracing/metrics (Axiom OTLP) + JSON logs, Docker/Nginx/GitHub Actions CI, and **110 automated `pytest` tests**.

---

## Option B: Mindtickle SWE Intern / AI-Native Product SWE (4 Bullets)

- **End-to-End AI Coaching & Evaluation Platform (Python, FastAPI, React 19, TypeScript):** Built a customer-facing voice/text technical interview simulator that analyzes candidate resumes against job descriptions, runs adaptive Staff-level follow-ups over live WebRTC/WebSockets, benchmarks answers on a `0–5` rubric, and generates structured coaching reports.
- **SQL + NoSQL Scaling & Multi-Tenant Security (PostgreSQL, Alembic, Redis, Supabase Auth):** Migrated single-node SQLite to Async SQLAlchemy 2.0 + PostgreSQL with Alembic migrations and bounded LRU/TTL caches; added Redis for horizontal WebSocket Pub/Sub fan-out and sliding-window rate limiting (`429`), plus Supabase JWT/JWKS authentication, `user_id` tenant isolation (`404`/`4404`), and Admin RBAC.
- **First-Principles LLM Failure-Mode Debugging & Guardrails:** Diagnosed and fixed live thinking-model token starvation (Gemini 3 / `gpt-oss-20b` truncating replies to 2–3 words under tight `max_tokens`) via `reasoning_effort="none"` + 400 retry fallback; built a `< 0.1 ms` pre-LLM Turn Guard blocking prompt injections/VAD fragments and replaced keyword heuristics that mis-scored false technical claims with hybrid LLM accuracy evaluation.
- **Observability, Testing & Production Delivery (OpenTelemetry, Axiom, Docker, CI):** Instrumented outermost FastAPI OpenTelemetry tracing/metrics (`llm.calls`, `llm.duration_ms`, `llm.tokens`, `llm.failovers`, `voice.errors`) with structured JSON logs (`request_id`/`trace_id`), containerized with multi-stage Docker/Nginx/Railway/Vercel configs, and enforced **110 passing `pytest` tests** + TypeScript builds in GitHub Actions CI.

---

## Option C: Detailed Version (Backend / AI Systems Engineer Roles — 5 Bullets)

- **Decoupled Real-Time Voice & Multi-Tenant Architecture:** Built a FastAPI backend connecting outbound to a WebRTC/STT/TTS Voice Gateway (`/ws/agent`) with per-session locking, barge-in cancellation (`user.interrupted` with `heard_text` trimming), and checkpoint recovery; secured all REST/WebSocket/voice routes with Supabase JWT/JWKS authentication (offloaded off the event loop), `user_id` tenant isolation (`404`/`4404`), and Admin RBAC.
- **Horizontal Scaling & Persistence:** Migrated single-node SQLite to Async SQLAlchemy 2.0 + PostgreSQL with Alembic migrations (keeping SQLite fallback for zero-infra dev/CI), bounded LRU/TTL in-memory caches with DB-backed fallbacks, and Redis Pub/Sub (`interview:events:*`) so live WebSocket events fan out across multiple backend replicas.
- **Pre-LLM Turn Guardrails & Hybrid Technical Evaluation:** Combined a sub-millisecond deterministic intent classifier (`turn_guard.py`) blocking prompt-injection/score-override attempts and VAD fragments with a hybrid LLM + heuristic evaluator that checks technical accuracy, clamps false claims, extracts targeted `probe_angle` follow-ups, and caps incomplete 1-turn scorecards.
- **Voice Latency & Multi-Provider LLM Failover:** Built an async sentence-boundary streaming client (`clean_for_tts`, abbreviation/decimal-safe splitting, `<think>` stripping) with fail-fast failover across OpenAI, Gemini (`reasoning_effort="none"`), and Groq, per-model cooldown circuit breakers (`15s`–`300s`), and automatic 400 retry fallback.
- **Production Hardening, Observability & CI/CD:** Added Redis/in-memory sliding-window rate limiting (`429` + `Retry-After`) on LLM routes, per-user/global WebSocket caps (`4429`), production HTTPS/WSS + HSTS enforcement, outermost FastAPI OpenTelemetry tracing/metrics exported to Axiom OTLP + structured JSON logs (`request_id`/`trace_id`/`span_id`), multi-stage Docker/Nginx/Railway/Vercel configs, and GitHub Actions CI running **110 passing `pytest` tests** + TypeScript/Vite builds.

---

## Option D: Ultra-Short (2 Bullets — Projects Section)

- **Interview Studio** *(Python, FastAPI, PostgreSQL, Redis, Supabase Auth, OpenTelemetry, WebSockets, WebRTC, React, TypeScript, Docker)* — Built a multi-tenant, voice-first AI technical interview & coaching platform with Supabase JWT/JWKS auth, Async SQLAlchemy + Alembic, Redis Pub/Sub WebSocket fan-out, barge-in (`heard_text`) handling, and a sub-millisecond Turn Guard blocking prompt injection and VAD cutoffs.
- Implemented hybrid LLM + rubric evaluation (catching factually wrong claims and driving targeted technical follow-ups), multi-provider sentence streaming (OpenAI/Gemini/Groq + circuit-breaker cooldowns), Redis rate limiting, OpenTelemetry/Axiom observability, Docker/CI, and **110 automated `pytest` tests**.

---

## Work in Progress (Interview Talking Context — Do Not Overclaim as Live Until Cutover Completes)
- **Cloud Cutover**: Railway project (`interview-studio` with live Postgres + Redis + backend domain), Vercel frontend project (`frontend/`), and Axiom OTel datasets (`interview-studio-traces`, `interview-studio-metrics`) are provisioned and wired; final cutover awaits merging PR #1, connecting Railway GitHub App access, and adding API secrets.
- **Next Hardening Backlog**: Atomic Lua script for Redis sliding-window rate limiter, Redis-backed cluster WebSocket limiter, and DB-backed paginated list endpoints for multi-replica deployments.

---

## ATS Keywords Included
`Python`, `FastAPI`, `AsyncIO`, `Pydantic`, `SQLAlchemy`, `PostgreSQL`, `Alembic`, `Redis`, `NoSQL`, `Pub/Sub`, `Supabase Auth`, `JWT`, `JWKS`, `RBAC`, `Multi-Tenancy`, `Rate Limiting`, `OpenTelemetry`, `Axiom`, `Structured Logging`, `WebSockets`, `WebRTC`, `REST APIs`, `React`, `TypeScript`, `Vite`, `LLM APIs`, `LLM Streaming`, `Prompt Injection Guardrails`, `Multi-Provider Failover`, `Circuit Breaker`, `Voice AI`, `Docker`, `Nginx`, `Railway`, `Vercel`, `GitHub Actions`, `Pytest`

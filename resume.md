---
name: interview-studio-resume
description: Use for Interview Studio resume matching, voice-agent architecture, FastAPI, WebSockets, PostgreSQL, Redis, Supabase Auth, OpenTelemetry, LLM guardrails, streaming, and full-stack AI role evidence.
---

# Interview Studio — Resume Knowledge

**Provides:** Compact and detailed resume bullets, production architecture evidence, hybrid LLM evaluation, failover behavior, turn guardrails, multi-tenancy, observability, and automated test coverage.

**Relevant roles:** Applied AI Engineer, Voice AI Engineer, Backend Engineer, Full-Stack AI Engineer.

# Resume Project Entry — Interview Studio

**Interview Studio — Production Real-Time Voice-First AI Technical Mock Interview Platform**  
`Python` · `FastAPI` · `Async SQLAlchemy 2.0` · `PostgreSQL` · `Alembic` · `Redis Pub/Sub` · `Supabase Auth (JWT/JWKS)` · `OpenTelemetry` · `WebSockets` · `WebRTC` · `React 19` · `TypeScript` · `Vite` · `Docker` · `Nginx` · `GitHub Actions` · `Pytest`  
**GitHub:** https://github.com/vermavaishnav70/interview-studio

---

## Option A: Compact 1-Page Resume (3 Bullets — ATS Ready)

- **Architected a production, multi-tenant voice-first AI technical interview platform** in FastAPI and React 19/TypeScript, integrating Supabase Auth (HS256/JWKS JWT verification + Admin RBAC), Async SQLAlchemy/PostgreSQL with Alembic migrations, bounded LRU/TTL caching, and Redis Pub/Sub for horizontal WebSocket scaling alongside a decoupled WebRTC Voice Gateway bridge.
- **Built a deterministic Layer-2 Turn Guard (`< 0.1 ms`) and hybrid LLM + rubric evaluation engine** that intercepts prompt injections, VAD cutoffs, and concept clarifications before generation, penalizes factually wrong/buzzword-stuffed technical claims (`<= 2/5`), and drives targeted Staff-level follow-up probes with evidence-grounded coaching reports.
- **Engineered low-latency sentence-streaming LLM failover and production observability** across OpenAI, Gemini (`reasoning_effort="none"`), and Groq with circuit-breaker cooldowns, Redis sliding-window rate limiting (`429`) & WebSocket caps (`4429`), OpenTelemetry tracing/metrics + JSON logging, Docker/Nginx/CI pipelines, and **109 automated `pytest` tests**.

---

## Option B: Detailed Version (Backend / AI Systems Engineer Roles — 5 Bullets)

- **Decoupled Real-Time Voice & Multi-Tenant Architecture:** Built a FastAPI backend connecting outbound to a WebRTC/STT/TTS Voice Gateway (`/ws/agent`) with per-session locking, barge-in cancellation (`user.interrupted` with `heard_text` trimming), and checkpoint recovery; secured all REST/WebSocket/voice routes with Supabase JWT/JWKS authentication (offloaded off the event loop), `user_id` tenant isolation (`404`/`4404`), and Admin RBAC.
- **Horizontal Scaling & Persistence:** Migrated single-node SQLite to Async SQLAlchemy 2.0 + PostgreSQL with Alembic migrations (keeping SQLite fallback for zero-infra dev/CI), bounded LRU/TTL in-memory caches with DB-backed fallbacks, and Redis Pub/Sub (`interview:events:*`) so live WebSocket events fan out across multiple backend replicas.
- **Pre-LLM Turn Guardrails & Hybrid Technical Evaluation:** Combined a sub-millisecond deterministic intent classifier (`turn_guard.py`) blocking prompt-injection/score-override attempts and VAD fragments with a hybrid LLM + heuristic evaluator that checks technical accuracy, clamps false claims, extracts targeted `probe_angle` follow-ups, and caps incomplete 1-turn scorecards.
- **Voice Latency & Multi-Provider LLM Failover:** Built an async sentence-boundary streaming client (`clean_for_tts`, abbreviation/decimal-safe splitting, `<think>` stripping) with fail-fast failover across OpenAI, Gemini (`reasoning_effort="none"`), and Groq, per-model cooldown circuit breakers (`15s`–`300s`), and automatic 400 retry fallback.
- **Production Hardening, Observability & CI/CD:** Added Redis/in-memory sliding-window rate limiting (`429` + `Retry-After`) on LLM routes, per-user/global WebSocket caps (`4429`), production HTTPS/WSS + HSTS enforcement, outermost FastAPI OpenTelemetry tracing/metrics (LLM latency, token usage, failover counts) + structured JSON logs (`request_id`/`trace_id`/`span_id`), multi-stage Docker/Nginx/Compose configs, and GitHub Actions CI running **109 passing `pytest` tests** + TypeScript/Vite builds.

---

## Option C: Ultra-Short (2 Bullets — Projects Section)

- **Interview Studio** *(FastAPI, PostgreSQL, Redis, Supabase Auth, OpenTelemetry, WebSockets, WebRTC, React, TypeScript, Docker)* — Built a multi-tenant, voice-first AI technical interview platform with Supabase JWT/JWKS auth, Async SQLAlchemy + Alembic, Redis Pub/Sub WebSocket fan-out, barge-in (`heard_text`) handling, and a sub-millisecond Turn Guard blocking prompt injection and VAD cutoffs.
- Implemented hybrid LLM + rubric evaluation (catching factually wrong claims and driving targeted technical follow-ups), multi-provider sentence streaming (OpenAI/Gemini/Groq + circuit-breaker cooldowns), Redis rate limiting, OpenTelemetry observability, Docker/CI, and **109 automated `pytest` tests**.

---

## ATS Keywords Included
`Python`, `FastAPI`, `AsyncIO`, `Pydantic`, `SQLAlchemy`, `PostgreSQL`, `Alembic`, `Redis`, `Pub/Sub`, `Supabase Auth`, `JWT`, `JWKS`, `RBAC`, `Multi-Tenancy`, `Rate Limiting`, `OpenTelemetry`, `Structured Logging`, `WebSockets`, `WebRTC`, `REST APIs`, `React`, `TypeScript`, `Vite`, `LLM Streaming`, `Prompt Injection Guardrails`, `Multi-Provider Failover`, `Circuit Breaker`, `Voice AI`, `Docker`, `Nginx`, `GitHub Actions`, `Pytest`, `Railway`

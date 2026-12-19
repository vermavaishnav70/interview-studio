---
name: interview-studio-resume
description: Use for Interview Studio resume matching, voice-agent architecture, FastAPI, WebSockets, LLM guardrails, streaming, and full-stack AI role evidence.
---

# Interview Studio — Resume Knowledge

**Provides:** Compact and detailed resume bullets, architecture evidence, failover behavior, turn guardrails, rubric scoring, and automated test coverage.

**Relevant roles:** Applied AI Engineer, Voice AI Engineer, Backend Engineer, Full-Stack AI Engineer.

# Resume Project Entry — Interview Studio

**Interview Studio — Real-Time Voice-First AI Technical Mock Interview Platform**  
`Python` · `FastAPI` · `Pydantic v2` · `WebSockets` · `WebRTC` · `SQLite (aiosqlite)` · `React 19` · `TypeScript` · `Vite` · `Pytest`  
**GitHub:** https://github.com/vermavaishnav70/interview-studio

---

## Option A: Compact 1-Page Resume (3 Bullets — ATS Ready)

- **Architected a decoupled, voice-first AI technical interview platform** in FastAPI and React/TypeScript, connecting to a Railway-deployed Voice Gateway over a multiplexed outbound WebSocket (`v1` JSON) protocol with barge-in interruption trimming (`heard_text`), per-turn idempotency, and resumable session checkpoints.
- **Built a deterministic Layer-2 Turn Guard (`< 0.1 ms` in-process) and evidence-driven state machine** ahead of the LLM to intercept prompt-injection/score-override attempts, cut-off VAD fragments, meta-questions, and `"I don't know"` hint/skip flows, emitting `session.ended` for clean WebRTC teardown.
- **Engineered a low-latency sentence-streaming LLM client** with multi-provider failover (OpenAI → Gemini → Groq), per-model error cooldown circuit breakers (`404`/`429`/`5xx`), strict `0–5` rubric & `"Not Enough Evidence"` scorecards, and **44 automated `pytest` tests** across guardrails, resume parsing, and failover paths.

---

## Option B: Detailed Version (Backend / AI Systems Engineer Roles — 5 Bullets)

- **Decoupled Real-Time Voice Architecture:** Built a FastAPI backend that dials outbound to a separate WebRTC/STT/TTS Voice Gateway (`/ws/agent`) so audio processing scales independently; handled concurrent session multiplexing, monotonic sequence tracking, heartbeat liveness, barge-in cancellation (`user.interrupted` with `heard_text` trimming), and checkpoint-based reconnect recovery.
- **Pre-LLM Turn Guardrails & State Machine:** Implemented a deterministic intent classifier (`turn_guard.py`, `~0.04 ms` in-process / `~4.3 ms` HTTP) running on every `transcript.final` before scoring or LLM generation—blocking score-override prompt injections (auto-ending after 2 warnings), preventing score inflation on cut-off fragments and meta-questions, and offering progressive hints/skips on `"I don't know"`.
- **Voice Latency & Multi-Provider Failover:** Built an async sentence-boundary streaming pipeline (`clean_for_tts` + `[.!?]` flushing) with `max_retries=0` fail-fast failover across OpenAI, Gemini, and Groq plus per-model cooldowns (`15s`–`300s`) and deterministic local fallback; verified `reasoning_effort="none"` cuts Gemini TTFT by ~65% (`4.15s → 1.45s`).
- **Strict Resume Parsing & Evidence-Based Evaluation:** Built a PDF/DOCX/Markdown resume analyzer with loud missing-field validation (`HTTP 422`), project title sanitization, and `role_level` (`intern`–`staff`) calibration; replaced generous default baselines with a strict `0–5` rubric evaluator and `"Not Enough Evidence"` scorecard reporting.
- **Full-Stack Delivery & Verification:** Built a dark-mode React 19 + TypeScript + Vite UI with live WebRTC voice, real-time transcript captions via WebSocket event bus, text fallback, and post-interview coaching reports, backed by **44 passing `pytest` unit/integration tests**.

---

## Option C: Ultra-Short (2 Bullets — Projects Section)

- **Interview Studio** *(FastAPI, WebSockets, WebRTC, React, TypeScript, SQLite)* — Built a resume-aware AI technical mock interview platform with a decoupled Voice Gateway WebSocket bridge, barge-in (`heard_text`) handling, and a sub-millisecond deterministic Turn Guard blocking prompt injection, VAD cutoffs, and score inflation.
- Implemented sentence-boundary LLM streaming with multi-provider failover (OpenAI/Gemini/Groq + circuit-breaker cooldowns), strict `0–5` evidence-driven rubric scorecards (`"Not Enough Evidence"` on empty sessions), and **44 automated `pytest` tests**.

---

## ATS Keywords Included
`Python`, `FastAPI`, `AsyncIO`, `Pydantic`, `WebSockets`, `WebRTC`, `REST APIs`, `SQLite`, `aiosqlite`, `React`, `TypeScript`, `Vite`, `LLM Streaming`, `Prompt Injection Guardrails`, `Multi-Provider Failover`, `Circuit Breaker`, `Voice AI`, `Pytest`, `Railway`

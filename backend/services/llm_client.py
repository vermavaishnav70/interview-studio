from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any
from openai import AsyncOpenAI

from backend.config import settings

logger = logging.getLogger(__name__)
_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
_IDE_ALIAS_TOKENS = ("hydrogen", "neon", "carbon", "argon")
_GEMINI_FALLBACK_MODEL = "gemini-3-flash-preview"


SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def clean_for_tts(text: str) -> str:
    """
    Strip markdown formatting, code fences, bullet markers, and URLs so
    Voice Gateway TTS reads clean, natural spoken sentences verbatim.
    """
    if not text:
        return ""
    cleaned = re.sub(r"```[\s\S]*?```", " ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*\d+\.\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\|", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_into_sentences(text: str) -> list[str]:
    cleaned = clean_for_tts(text)
    if not cleaned:
        return []
    parts = [p.strip() for p in SENTENCE_BOUNDARY_RE.split(cleaned) if p.strip()]
    sentences: list[str] = []
    for part in parts:
        if part[-1] not in ".!?":
            part = f"{part}."
        sentences.append(part)
    return sentences


class LLMService:
    def __init__(self) -> None:
        self._clients: dict[tuple[str, str], AsyncOpenAI] = {}
        self._cooldown_until: dict[tuple[str, str], float] = {}

    def reset_cooldowns(self) -> None:
        self._cooldown_until.clear()

    def _resolve_candidates(self) -> list[tuple[str, str, str]]:
        """
        Return ordered (api_key, base_url, model) candidates across configured
        providers (OpenAI -> Gemini -> Groq) with deduplication.
        """
        candidates: list[tuple[str, str, str]] = []
        seen: set[tuple[str, str]] = set()

        def _add(key: str, base: str, model: str) -> None:
            if not key or not base or not model:
                return
            norm_base = base.rstrip("/")
            if (norm_base, model) not in seen:
                seen.add((norm_base, model))
                candidates.append((key, base, model))

        openai_key = settings.openai_api_key.strip()
        if openai_key:
            base = settings.openai_base_url.strip() or "https://api.openai.com/v1"
            model = settings.llm_model.strip() or "gpt-4o-mini"
            # Auto-route Groq gsk_ keys placed in OPENAI_API_KEY
            if openai_key.startswith("gsk_") and base.rstrip("/") == "https://api.openai.com/v1":
                base = settings.groq_base_url.strip() or _GROQ_OPENAI_BASE_URL
                if model == "gpt-4o-mini":
                    model = settings.groq_model.strip() or "openai/gpt-oss-20b"
            _add(openai_key, base, model)

        gemini_key = settings.gemini_api_key.strip() or settings.google_api_key.strip()
        if gemini_key:
            base = settings.openai_base_url.strip()
            if not base or base.rstrip("/") == "https://api.openai.com/v1":
                base = _GEMINI_OPENAI_BASE_URL
            raw_model = settings.gemini_model.strip() or "gemini-3.1-flash-lite-preview"
            primary_gemini = (
                "gemini-3.1-flash-lite-preview"
                if any(tok in raw_model.lower() for tok in _IDE_ALIAS_TOKENS)
                else raw_model
            )
            _add(gemini_key, base, primary_gemini)
            _add(gemini_key, base, _GEMINI_FALLBACK_MODEL)

        groq_key = settings.groq_api_key.strip()
        if groq_key:
            groq_base = settings.groq_base_url.strip() or _GROQ_OPENAI_BASE_URL
            groq_primary = settings.groq_model.strip() or "openai/gpt-oss-20b"
            groq_secondary = settings.groq_fallback_model.strip() or "qwen/qwen3.8-27b"
            _add(groq_key, groq_base, groq_primary)
            _add(groq_key, groq_base, groq_secondary)

        return candidates

    def _active_candidates(self) -> list[tuple[str, str, str]]:
        all_candidates = self._resolve_candidates()
        if not all_candidates:
            return []
        now = time.monotonic()
        ready = [
            (key, base, model)
            for key, base, model in all_candidates
            if self._cooldown_until.get((base.rstrip("/"), model), 0.0) <= now
        ]
        # If every candidate is currently cooling down, still try them in order.
        return ready if ready else all_candidates

    @property
    def effective_model(self) -> str:
        active = self._active_candidates()
        return active[0][2] if active else ""

    @property
    def is_configured(self) -> bool:
        return bool(self._resolve_candidates())

    def _client_for(self, api_key: str, base_url: str) -> AsyncOpenAI:
        cache_key = (api_key, base_url)
        client = self._clients.get(cache_key)
        if client is None:
            client = AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=10.0,
                max_retries=0,
            )
            self._clients[cache_key] = client
        return client

    def _record_failure_cooldown(self, base_url: str, model: str, exc: Exception) -> bool:
        """Mark transient/unavailable model cooldown and return True if fallback should proceed."""
        msg = str(exc).lower()
        status = getattr(exc, "status_code", None)
        etype = type(exc).__name__.lower()
        key = (base_url.rstrip("/"), model)

        if status == 404 or "not_found" in msg or "is not found" in msg:
            self._cooldown_until[key] = time.monotonic() + 300.0
            return True
        if (
            status == 429
            or "rate_limit" in msg
            or "ratelimit" in etype
            or "resource_exhausted" in msg
            or "quota" in msg
        ):
            self._cooldown_until[key] = time.monotonic() + 30.0
            return True
        if (
            (isinstance(status, int) and status >= 500)
            or status in (401, 403)
            or "timeout" in etype
            or "connection" in etype
        ):
            self._cooldown_until[key] = time.monotonic() + 15.0
            return True
        return False

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> dict[str, Any] | None:
        candidates = self._active_candidates()
        if not candidates:
            return None

        # Groq requires the word "json" in messages when response_format=json_object is used.
        effective_system = system_prompt
        if "json" not in system_prompt.lower() and "json" not in user_prompt.lower():
            effective_system = f"{system_prompt}\nRespond strictly with a valid JSON object."

        for idx, (api_key, base_url, candidate_model) in enumerate(candidates):
            client = self._client_for(api_key, base_url)
            try:
                resp = await client.chat.completions.create(
                    model=candidate_model,
                    messages=[
                        {"role": "system", "content": effective_system},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                content = resp.choices[0].message.content or "{}"
                return json.loads(content)
            except Exception as exc:
                should_fallback = self._record_failure_cooldown(base_url, candidate_model, exc)
                if idx + 1 < len(candidates) and should_fallback:
                    logger.warning(
                        "LLM model %s unavailable (%s); falling back to %s",
                        candidate_model,
                        type(exc).__name__,
                        candidates[idx + 1][2],
                    )
                    continue
                logger.warning(
                    "LLM complete_json failed on %s: %s", candidate_model, type(exc).__name__
                )
                return None
        return None

    async def stream_sentences(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.5,
    ) -> AsyncIterator[str]:
        """
        Streams LLM tokens and yields complete, markdown-free sentences as soon as
        punctuation boundaries arrive (minimizing Voice Gateway time-to-first-audio),
        with automatic failover across Gemini and Groq candidates.
        """
        candidates = self._active_candidates()
        if not candidates:
            return

        for idx, (api_key, base_url, candidate_model) in enumerate(candidates):
            client = self._client_for(api_key, base_url)
            buffer = ""
            yielded_any = False
            try:
                stream = await client.chat.completions.create(
                    model=candidate_model,
                    messages=[{"role": "system", "content": system_prompt}, *messages],
                    temperature=temperature,
                    stream=True,
                )
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if not delta:
                        continue
                    buffer += delta
                    while True:
                        match = re.search(r"([.!?])(\s+|\n+)", buffer)
                        if not match:
                            break
                        end_idx = match.start(2)
                        raw_sentence = buffer[:end_idx]
                        buffer = buffer[match.end(2) :]
                        sentence = clean_for_tts(raw_sentence)
                        if sentence:
                            if sentence[-1] not in ".!?":
                                sentence += "."
                            yielded_any = True
                            yield sentence

                tail = clean_for_tts(buffer)
                if tail:
                    if tail[-1] not in ".!?":
                        tail += "."
                    yielded_any = True
                    yield tail
                return
            except Exception as exc:
                should_fallback = self._record_failure_cooldown(base_url, candidate_model, exc)
                if not yielded_any and idx + 1 < len(candidates) and should_fallback:
                    logger.warning(
                        "LLM stream model %s unavailable (%s); falling back to %s",
                        candidate_model,
                        type(exc).__name__,
                        candidates[idx + 1][2],
                    )
                    continue
                raise


llm_service = LLMService()

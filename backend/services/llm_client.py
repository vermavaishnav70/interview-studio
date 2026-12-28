from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any
from openai import AsyncOpenAI
from opentelemetry.trace import StatusCode

from backend.config import settings
from backend.telemetry import get_tracer, record_llm_call, record_llm_failover

logger = logging.getLogger(__name__)
_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
_IDE_ALIAS_TOKENS = ("hydrogen", "neon", "carbon", "argon")
_GEMINI_FALLBACK_MODEL = "gemini-3-flash-preview"


_ABBREVIATIONS = {
    "e.g.", "i.e.", "etc.", "vs.", "mr.", "mrs.", "ms.", "dr.", "prof.",
    "sr.", "jr.", "st.", "no.", "fig.", "approx.", "inc.", "ltd.", "co.",
    "u.s.", "u.k.", "p.m.", "a.m.", "v.", "al.", "cf.", "est.", "min.", "max.",
}
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.I)
_POTENTIAL_BOUNDARY_RE = re.compile(r"([.!?]+)(\s+|\n+)|\n+")


def _strip_think_tags(text: str) -> str:
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub(" ", text)
    # Also strip any unclosed trailing <think> block
    cleaned = re.sub(r"<think>[\s\S]*$", " ", cleaned, flags=re.I)
    return cleaned


def clean_for_tts(text: str) -> str:
    """
    Strip reasoning tags, markdown formatting, code fences, bullet markers,
    and URLs so Voice Gateway TTS reads clean, natural spoken sentences verbatim.
    """
    if not text:
        return ""
    cleaned = _strip_think_tags(text)
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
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


def _is_non_boundary_period(text: str, punct_end: int) -> bool:
    """Return True if the period at text[:punct_end] is an abbreviation, initial, or list number."""
    prefix = text[:punct_end]
    # Ellipsis "..." followed by lowercase continuation shouldn't split prematurely
    if prefix.endswith(".."):
        return False
    # Extract the trailing token ending with '.'
    token_match = re.search(r"([A-Za-z0-9._-]+)\.$", prefix)
    if not token_match:
        return False
    token_with_dot = (token_match.group(1) + ".").lower()
    if token_with_dot in _ABBREVIATIONS:
        return True
    # Single-letter initial like "A." or "J." or numbered list marker like "1."
    raw_token = token_match.group(1)
    if len(raw_token) == 1 and (raw_token.isalpha() or raw_token.isdigit()):
        return True
    # Multi-dot abbreviation like "e.g." or "u.s." where last segment is 1 char
    if "." in raw_token and len(raw_token.rsplit(".", 1)[-1]) == 1:
        return True
    return False


def _find_sentence_boundary(text: str) -> tuple[int, int] | None:
    """
    Find the first real sentence boundary in `text`, skipping common abbreviations
    (e.g., i.e., vs., Dr.), initials, decimals (1.5x), and dotted tech names (Node.js).
    Returns (sentence_end_idx, next_chunk_start_idx) or None.
    """
    for match in _POTENTIAL_BOUNDARY_RE.finditer(text):
        punct = match.group(1)
        if punct is None:
            # Bare newline boundary
            if text[: match.start()].strip():
                return match.start(), match.end()
            continue
        punct_end = match.end(1)
        next_start = match.end(2)
        if punct == "." and _is_non_boundary_period(text, punct_end):
            continue
        # Don't split on ellipsis if followed by a lowercase word
        if punct.startswith("..") and next_start < len(text) and text[next_start].islower():
            continue
        if text[:punct_end].strip():
            return punct_end, next_start
    return None


def split_into_sentences(text: str) -> list[str]:
    cleaned = clean_for_tts(text)
    if not cleaned:
        return []
    sentences: list[str] = []
    remaining = cleaned
    while remaining:
        boundary = _find_sentence_boundary(remaining)
        if boundary is None:
            part = remaining.strip()
            if part:
                if part[-1] not in ".!?":
                    part = f"{part}."
                sentences.append(part)
            break
        end_idx, next_start = boundary
        part = remaining[:end_idx].strip()
        remaining = remaining[next_start:].lstrip()
        if part:
            if part[-1] not in ".!?":
                part = f"{part}."
            sentences.append(part)
    return sentences


def _parse_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating <think> tags, markdown code fences, or surrounding prose."""
    raw = _strip_think_tags(content or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(raw[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise json.JSONDecodeError("Expected JSON object", raw, 0)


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
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        candidates = self._active_candidates()
        if not candidates:
            return None

        # Groq requires the word "json" in messages when response_format=json_object is used.
        effective_system = system_prompt
        if "json" not in system_prompt.lower() and "json" not in user_prompt.lower():
            effective_system = f"{system_prompt}\nRespond strictly with a valid JSON object."

        tracer = get_tracer(__name__)
        for idx, (api_key, base_url, candidate_model) in enumerate(candidates):
            client = self._client_for(api_key, base_url)
            is_gemini = "generativelanguage.googleapis.com" in base_url.lower()
            req_kwargs: dict[str, Any] = {
                "model": candidate_model,
                "messages": [
                    {"role": "system", "content": effective_system},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "response_format": {"type": "json_object"},
            }
            if is_gemini:
                req_kwargs["reasoning_effort"] = "none"
            if max_tokens is not None:
                req_kwargs["max_tokens"] = max_tokens
            if timeout is not None:
                req_kwargs["timeout"] = timeout
            t0 = time.perf_counter()
            with tracer.start_as_current_span(
                "llm.complete_json",
                attributes={"llm.model": candidate_model, "llm.operation": "complete_json"},
            ) as span:
                try:
                    try:
                        resp = await client.chat.completions.create(**req_kwargs)
                    except Exception as first_exc:
                        status = getattr(first_exc, "status_code", None)
                        msg = str(first_exc).lower()
                        retried = False
                        if status == 400 and ("response_format" in msg or "json" in msg) and "response_format" in req_kwargs:
                            req_kwargs.pop("response_format", None)
                            retried = True
                        if status == 400 and "reasoning" in msg and "reasoning_effort" in req_kwargs:
                            req_kwargs.pop("reasoning_effort", None)
                            retried = True
                        if retried:
                            resp = await client.chat.completions.create(**req_kwargs)
                        else:
                            raise
                    content = resp.choices[0].message.content or "{}"
                    parsed = _parse_json_object(content)
                    duration_ms = (time.perf_counter() - t0) * 1000.0
                    usage = getattr(resp, "usage", None)
                    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                    span.set_attribute("llm.status", "ok")
                    if prompt_tokens:
                        span.set_attribute("llm.prompt_tokens", prompt_tokens)
                    if completion_tokens:
                        span.set_attribute("llm.completion_tokens", completion_tokens)
                    record_llm_call(
                        candidate_model,
                        "complete_json",
                        duration_ms,
                        "ok",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                    return parsed
                except Exception as exc:
                    duration_ms = (time.perf_counter() - t0) * 1000.0
                    span.set_attribute("llm.status", "error")
                    span.set_attribute("error.type", type(exc).__name__)
                    span.set_status(StatusCode.ERROR, str(exc)[:180])
                    span.record_exception(exc)
                    record_llm_call(candidate_model, "complete_json", duration_ms, "error")
                    should_fallback = self._record_failure_cooldown(base_url, candidate_model, exc)
                    if isinstance(exc, json.JSONDecodeError):
                        should_fallback = True
                    err_detail = str(exc)[:180]
                    if idx + 1 < len(candidates) and should_fallback:
                        next_model = candidates[idx + 1][2]
                        record_llm_failover(candidate_model, next_model, type(exc).__name__)
                        logger.warning(
                            "LLM model %s unavailable (%s: %s); falling back to %s",
                            candidate_model,
                            type(exc).__name__,
                            err_detail,
                            next_model,
                        )
                        continue
                    logger.warning(
                        "LLM complete_json failed on %s: %s: %s",
                        candidate_model,
                        type(exc).__name__,
                        err_detail,
                    )
                    return None
        return None

    async def stream_sentences(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.5,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[str]:
        """
        Streams LLM tokens and yields complete, markdown-free sentences as soon as
        real punctuation boundaries arrive (minimizing Voice Gateway time-to-first-audio),
        suppressing any <think>...</think> reasoning blocks and skipping abbreviations,
        with automatic failover across configured providers.
        """
        candidates = self._active_candidates()
        if not candidates:
            return

        tracer = get_tracer(__name__)
        for idx, (api_key, base_url, candidate_model) in enumerate(candidates):
            client = self._client_for(api_key, base_url)
            is_gemini = "generativelanguage.googleapis.com" in base_url.lower()
            buffer = ""
            visible_prefix = ""
            in_think = False
            in_code_fence = False
            yielded_any = False
            prompt_tokens = 0
            completion_tokens = 0
            req_kwargs: dict[str, Any] = {
                "model": candidate_model,
                "messages": [{"role": "system", "content": system_prompt}, *messages],
                "temperature": temperature,
                "stream": True,
                "stream_options": {"include_usage": True},
                "timeout": timeout if timeout is not None else 10.0,
            }
            if is_gemini:
                req_kwargs["reasoning_effort"] = "none"
            if max_tokens is not None:
                req_kwargs["max_tokens"] = max_tokens
            t0 = time.perf_counter()
            span = tracer.start_span(
                "llm.stream_sentences",
                attributes={"llm.model": candidate_model, "llm.operation": "stream_sentences"},
            )
            span_ended = False
            try:
                try:
                    stream = await client.chat.completions.create(**req_kwargs)
                except Exception as first_exc:
                    status = getattr(first_exc, "status_code", None)
                    msg = str(first_exc).lower()
                    retried = False
                    if status == 400 and "reasoning" in msg and "reasoning_effort" in req_kwargs:
                        req_kwargs.pop("reasoning_effort", None)
                        retried = True
                    if status == 400 and "stream_options" in msg and "stream_options" in req_kwargs:
                        req_kwargs.pop("stream_options", None)
                        retried = True
                    if retried:
                        stream = await client.chat.completions.create(**req_kwargs)
                    else:
                        raise
                async for chunk in stream:
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if not delta:
                        continue
                    buffer += delta

                    # Suppress <think>...</think> and ```...``` code-fence blocks before sentence splitting,
                    # retaining any unfinished visible prefix so inline blocks don't invent sentence boundaries.
                    while True:
                        if in_think:
                            end_tag = re.search(r"</think>", buffer, flags=re.I)
                            if not end_tag:
                                buffer = buffer[-16:]
                                break
                            buffer = visible_prefix + buffer[end_tag.end() :]
                            visible_prefix = ""
                            in_think = False
                            continue
                        if in_code_fence:
                            fence_end = buffer.find("```")
                            if fence_end == -1:
                                buffer = buffer[-2:]
                                break
                            buffer = visible_prefix + buffer[fence_end + 3 :]
                            visible_prefix = ""
                            in_code_fence = False
                            continue

                        start_tag = re.search(r"<think>", buffer, flags=re.I)
                        fence_start = buffer.find("```")
                        think_pos = start_tag.start() if start_tag else -1
                        if think_pos != -1 and (fence_start == -1 or think_pos < fence_start):
                            visible_prefix += buffer[:think_pos]
                            buffer = buffer[start_tag.end() :]
                            in_think = True
                            while True:
                                bnd = _find_sentence_boundary(visible_prefix)
                                if bnd is None:
                                    break
                                e_idx, n_start = bnd
                                s = clean_for_tts(visible_prefix[:e_idx])
                                visible_prefix = visible_prefix[n_start:]
                                if s:
                                    if s[-1] not in ".!?":
                                        s += "."
                                    yielded_any = True
                                    yield s
                            continue
                        if fence_start != -1:
                            visible_prefix += buffer[:fence_start]
                            buffer = buffer[fence_start + 3 :]
                            in_code_fence = True
                            while True:
                                bnd = _find_sentence_boundary(visible_prefix)
                                if bnd is None:
                                    break
                                e_idx, n_start = bnd
                                s = clean_for_tts(visible_prefix[:e_idx])
                                visible_prefix = visible_prefix[n_start:]
                                if s:
                                    if s[-1] not in ".!?":
                                        s += "."
                                    yielded_any = True
                                    yield s
                            continue
                        break

                    if in_think or in_code_fence:
                        continue

                    # Avoid flushing while a partial "<think" tag or "```" fence might be arriving at the tail
                    if ("<" in buffer[-8:] and ">" not in buffer[-8:]) or buffer.endswith(("`", "``")):
                        continue

                    while True:
                        boundary = _find_sentence_boundary(buffer)
                        if boundary is None:
                            break
                        end_idx, next_start = boundary
                        raw_sentence = buffer[:end_idx]
                        buffer = buffer[next_start:]
                        sentence = clean_for_tts(raw_sentence)
                        if sentence:
                            if sentence[-1] not in ".!?":
                                sentence += "."
                            yielded_any = True
                            yield sentence

                tail_source = visible_prefix if (in_think or in_code_fence) else (visible_prefix + buffer)
                tail = clean_for_tts(tail_source)
                if tail:
                    if tail[-1] not in ".!?":
                        tail += "."
                    yielded_any = True
                    yield tail
                duration_ms = (time.perf_counter() - t0) * 1000.0
                span.set_attribute("llm.status", "ok")
                if prompt_tokens:
                    span.set_attribute("llm.prompt_tokens", prompt_tokens)
                if completion_tokens:
                    span.set_attribute("llm.completion_tokens", completion_tokens)
                record_llm_call(
                    candidate_model,
                    "stream_sentences",
                    duration_ms,
                    "ok",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                return
            except Exception as exc:
                duration_ms = (time.perf_counter() - t0) * 1000.0
                span.set_attribute("llm.status", "error")
                span.set_attribute("error.type", type(exc).__name__)
                span.set_status(StatusCode.ERROR, str(exc)[:180])
                span.record_exception(exc)
                record_llm_call(candidate_model, "stream_sentences", duration_ms, "error")
                should_fallback = self._record_failure_cooldown(base_url, candidate_model, exc)
                if not yielded_any and idx + 1 < len(candidates) and should_fallback:
                    next_model = candidates[idx + 1][2]
                    record_llm_failover(candidate_model, next_model, type(exc).__name__)
                    logger.warning(
                        "LLM stream model %s unavailable (%s: %s); falling back to %s",
                        candidate_model,
                        type(exc).__name__,
                        str(exc)[:180],
                        next_model,
                    )
                    span.end()
                    span_ended = True
                    continue
                logger.warning(
                    "LLM stream failed on %s: %s: %s",
                    candidate_model,
                    type(exc).__name__,
                    str(exc)[:180],
                )
                raise
            finally:
                if not span_ended:
                    span.end()


llm_service = LLMService()

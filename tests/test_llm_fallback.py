from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from backend.config import settings
from backend.services.llm_client import LLMService


class _FakeRateLimitError(Exception):
    def __init__(self, message: str = "Rate limit exceeded") -> None:
        super().__init__(message)
        self.status_code = 429


def _json_resp(payload: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
    )


async def _stream_chunks(parts: list[str]):
    for part in parts:
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=part))]
        )


@pytest.mark.asyncio
async def test_complete_json_falls_back_from_gemini_to_groq_with_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "fake-gemini-key")
    monkeypatch.setattr(settings, "gemini_model", "gemini-3.5-flash")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_fake_groq_key")
    monkeypatch.setattr(settings, "groq_model", "llama-3.3-70b-versatile")
    monkeypatch.setattr(settings, "groq_fallback_model", "llama-3.1-8b-instant")

    svc = LLMService()
    calls: list[tuple[str, str, str]] = []

    class _FakeCompletions:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url

        async def create(self, **kwargs: Any) -> Any:
            model = kwargs["model"]
            sys_msg = kwargs["messages"][0]["content"]
            calls.append((self.base_url, model, sys_msg))
            if "googleapis" in self.base_url:
                raise _FakeRateLimitError("429 RESOURCE_EXHAUSTED")
            return _json_resp('{"decision": "probe", "score": 8}')

    def _fake_client_for(api_key: str, base_url: str) -> Any:
        return SimpleNamespace(
            chat=SimpleNamespace(completions=_FakeCompletions(base_url))
        )

    monkeypatch.setattr(svc, "_client_for", _fake_client_for)

    # First call: tries gemini-3.5-flash (429) -> gemini-2.5-flash (429) -> groq llama-3.3-70b-versatile (ok)
    result1 = await svc.complete_json("Evaluate the answer.", "Candidate used Redis.")
    assert result1 == {"decision": "probe", "score": 8}
    assert [c[1] for c in calls] == [
        "gemini-3.5-flash",
        "gemini-3-flash-preview",
        "llama-3.3-70b-versatile",
    ]
    # Verify Groq JSON-mode requirement ("json" word present in messages)
    assert "json" in calls[-1][2].lower()

    # Second call within 30s cooldown: skips rate-limited Gemini models immediately (0 wasted calls)
    calls.clear()
    result2 = await svc.complete_json("Evaluate again.", "Candidate explained backpressure.")
    assert result2 == {"decision": "probe", "score": 8}
    assert [c[1] for c in calls] == ["llama-3.3-70b-versatile"]
    assert svc.effective_model == "llama-3.3-70b-versatile"


@pytest.mark.asyncio
async def test_stream_sentences_falls_back_across_gemini_and_groq_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "fake-gemini-key")
    monkeypatch.setattr(settings, "gemini_model", "gemini-3.5-flash")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_fake_groq_key")
    monkeypatch.setattr(settings, "groq_model", "llama-3.3-70b-versatile")
    monkeypatch.setattr(settings, "groq_fallback_model", "llama-3.1-8b-instant")

    svc = LLMService()
    tried_models: list[str] = []

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            model = kwargs["model"]
            tried_models.append(model)
            if model != "llama-3.1-8b-instant":
                raise _FakeRateLimitError("429 rate_limit_exceeded")
            return _stream_chunks(
                ["Great point on **backpressure**! ", "How did you bound queue memory?"]
            )

    monkeypatch.setattr(
        svc,
        "_client_for",
        lambda _k, _b: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )

    sentences = [
        s
        async for s in svc.stream_sentences(
            "You are Marcus.", [{"role": "user", "content": "We used asyncio.Queue."}]
        )
    ]
    assert tried_models == [
        "gemini-3.5-flash",
        "gemini-3-flash-preview",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    ]
    assert sentences == [
        "Great point on backpressure!",
        "How did you bound queue memory?",
    ]


def test_gsk_key_in_openai_api_key_autoroutes_to_groq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "gsk_test123")
    monkeypatch.setattr(settings, "openai_base_url", "https://api.openai.com/v1")
    monkeypatch.setattr(settings, "llm_model", "gpt-4o-mini")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "")

    svc = LLMService()
    candidates = svc._resolve_candidates()
    assert candidates == [
        ("gsk_test123", "https://api.groq.com/openai/v1", "openai/gpt-oss-20b")
    ]


@pytest.mark.asyncio
async def test_complete_json_parses_fenced_json_and_falls_back_on_malformed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "fake-gemini-key")
    monkeypatch.setattr(settings, "gemini_model", "gemini-3.1-flash-lite-preview")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_fake_groq_key")
    monkeypatch.setattr(settings, "groq_model", "openai/gpt-oss-20b")
    monkeypatch.setattr(settings, "groq_fallback_model", "qwen/qwen3.8-27b")

    svc = LLMService()
    tried: list[str] = []

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            model = kwargs["model"]
            tried.append(model)
            if model == "gemini-3.1-flash-lite-preview":
                return _json_resp("not valid json at all")
            return _json_resp('```json\n{"ok": true}\n```')

    monkeypatch.setattr(
        svc,
        "_client_for",
        lambda _k, _b: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )

    result = await svc.complete_json("Return JSON.", "Test")
    assert result == {"ok": True}
    assert tried == ["gemini-3.1-flash-lite-preview", "gemini-3-flash-preview"]


def test_split_into_sentences_preserves_abbreviations_decimals_and_dotted_tech() -> None:
    from backend.services.llm_client import split_into_sentences

    text = (
        "In Node.js apps we use e.g. Redis vs. Memcached to cut p95 latency by 1.5x. "
        "How does asyncio.Queue handle backpressure?"
    )
    sentences = split_into_sentences(text)
    assert sentences == [
        "In Node.js apps we use e.g. Redis vs. Memcached to cut p95 latency by 1.5x.",
        "How does asyncio.Queue handle backpressure?",
    ]


@pytest.mark.asyncio
async def test_stream_sentences_strips_think_blocks_and_skips_abbreviations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_fake_groq_key")
    monkeypatch.setattr(settings, "groq_model", "qwen/qwen3.8-27b")

    svc = LLMService()

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            return _stream_chunks(
                [
                    "<thi",
                    "nk>Internal chain of thought about Redis.</think>",
                    "Using e.g. Redis in Node.js cut p95 by 1.5x. ",
                    "What happens if Redis fails over?",
                ]
            )

    monkeypatch.setattr(
        svc,
        "_client_for",
        lambda _k, _b: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )

    sentences = [
        s
        async for s in svc.stream_sentences(
            "You are Marcus.", [{"role": "user", "content": "We used Redis."}]
        )
    ]
    assert sentences == [
        "Using e.g. Redis in Node.js cut p95 by 1.5x.",
        "What happens if Redis fails over?",
    ]


@pytest.mark.asyncio
async def test_complete_json_strips_think_tags_and_retries_without_response_format_on_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_fake_groq_key")
    monkeypatch.setattr(settings, "groq_model", "qwen/qwen3.8-27b")

    svc = LLMService()
    seen_response_formats: list[Any] = []

    class _BadFormatError(Exception):
        def __init__(self) -> None:
            super().__init__("400 response_format json_object not supported")
            self.status_code = 400

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            seen_response_formats.append(kwargs.get("response_format"))
            if "response_format" in kwargs:
                raise _BadFormatError()
            return _json_resp('<think>reasoning...</think>{"technical": 4, "ok": true}')

    monkeypatch.setattr(
        svc,
        "_client_for",
        lambda _k, _b: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )

    result = await svc.complete_json("Grade this.", "Answer text")
    assert result == {"technical": 4, "ok": True}
    assert seen_response_formats == [{"type": "json_object"}, None]


@pytest.mark.asyncio
async def test_stream_sentences_logs_warning_on_final_candidate_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_fake_groq_key")
    monkeypatch.setattr(settings, "groq_model", "openai/gpt-oss-20b")
    monkeypatch.setattr(settings, "groq_fallback_model", "openai/gpt-oss-20b")

    svc = LLMService()

    class _AlwaysFailCompletions:
        async def create(self, **kwargs: Any) -> Any:
            raise _FakeRateLimitError("429 exhausted")

    monkeypatch.setattr(
        svc,
        "_client_for",
        lambda _k, _b: SimpleNamespace(chat=SimpleNamespace(completions=_AlwaysFailCompletions())),
    )

    with caplog.at_level("WARNING", logger="backend.services.llm_client"):
        with pytest.raises(_FakeRateLimitError):
            async for _ in svc.stream_sentences(
                "You are Marcus.", [{"role": "user", "content": "Hello"}]
            ):
                pass
    assert any("LLM stream failed on openai/gpt-oss-20b" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_gemini_sets_reasoning_effort_none_and_retries_if_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "fake-gemini-key")
    monkeypatch.setattr(settings, "gemini_model", "gemini-3.1-flash-lite-preview")
    monkeypatch.setattr(settings, "groq_api_key", "")

    svc = LLMService()
    seen_kwargs: list[dict[str, Any]] = []

    class _RejectReasoningOnce:
        async def create(self, **kwargs: Any) -> Any:
            seen_kwargs.append(dict(kwargs))
            if "reasoning_effort" in kwargs:
                err = Exception("400 reasoning_effort not supported on this model")
                err.status_code = 400  # type: ignore[attr-defined]
                raise err
            return _stream_chunks(["Clean reply without truncation."])

    monkeypatch.setattr(
        svc,
        "_client_for",
        lambda _k, _b: SimpleNamespace(chat=SimpleNamespace(completions=_RejectReasoningOnce())),
    )

    sentences = [
        s
        async for s in svc.stream_sentences(
            "You are Marcus.", [{"role": "user", "content": "We used Redis."}]
        )
    ]
    assert sentences == ["Clean reply without truncation."]
    assert seen_kwargs[0].get("reasoning_effort") == "none"
    assert "reasoning_effort" not in seen_kwargs[1]
    assert "max_tokens" not in seen_kwargs[0]


@pytest.mark.asyncio
async def test_stream_sentences_inline_think_preserves_prefix_without_splitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_fake_groq_key")
    monkeypatch.setattr(settings, "groq_model", "qwen/qwen3.8-27b")

    svc = LLMService()

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            return _stream_chunks(["Use <think>x</think>Redis."])

    monkeypatch.setattr(
        svc,
        "_client_for",
        lambda _k, _b: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )

    sentences = [
        s async for s in svc.stream_sentences("You are Marcus.", [{"role": "user", "content": "Hi"}])
    ]
    assert sentences == ["Use Redis."]


@pytest.mark.asyncio
async def test_stream_sentences_filters_code_fence_split_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_fake_groq_key")
    monkeypatch.setattr(settings, "groq_model", "qwen/qwen3.8-27b")

    svc = LLMService()

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            return _stream_chunks(
                [
                    "``",
                    "`python\nprint('hello')\n",
                    "x = 1\n``",
                    "`\nHow does your cache handle eviction?",
                ]
            )

    monkeypatch.setattr(
        svc,
        "_client_for",
        lambda _k, _b: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )

    sentences = [
        s async for s in svc.stream_sentences("You are Marcus.", [{"role": "user", "content": "Hi"}])
    ]
    assert sentences == ["How does your cache handle eviction?"]


@pytest.mark.asyncio
async def test_stream_sentences_records_usage_from_final_empty_choices_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import backend.services.llm_client as llm_mod

    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_fake_groq_key")
    monkeypatch.setattr(settings, "groq_model", "qwen/qwen3.8-27b")

    svc = LLMService()
    recorded: list[dict[str, Any]] = []
    seen_kwargs: list[dict[str, Any]] = []

    monkeypatch.setattr(
        llm_mod,
        "record_llm_call",
        lambda model, op, dur, status, prompt_tokens=0, completion_tokens=0: recorded.append(
            {"model": model, "op": op, "status": status, "prompt": prompt_tokens, "completion": completion_tokens}
        ),
    )

    async def _stream_with_usage() -> Any:
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello world."))],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=42, completion_tokens=17),
        )

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            seen_kwargs.append(dict(kwargs))
            return _stream_with_usage()

    monkeypatch.setattr(
        svc,
        "_client_for",
        lambda _k, _b: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )

    sentences = [
        s async for s in svc.stream_sentences("You are Marcus.", [{"role": "user", "content": "Hi"}])
    ]
    assert sentences == ["Hello world."]
    assert seen_kwargs[0].get("stream_options") == {"include_usage": True}
    assert recorded and recorded[0]["prompt"] == 42 and recorded[0]["completion"] == 17



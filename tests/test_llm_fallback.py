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

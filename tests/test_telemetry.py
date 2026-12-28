from __future__ import annotations

import json
import logging
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider

from backend import telemetry
from backend.services.llm_client import LLMService


def _collect_metric_points(reader: InMemoryMetricReader) -> dict[str, list[tuple[dict[str, object], float]]]:
    """Extract {metric_name: [(attributes_dict, value_or_count), ...]} from an InMemoryMetricReader."""
    data = reader.get_metrics_data()
    results: dict[str, list[tuple[dict[str, object], float]]] = {}
    if data is None:
        return results
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                points: list[tuple[dict[str, object], float]] = []
                for pt in metric.data.data_points:
                    attrs = dict(pt.attributes or {})
                    value = getattr(pt, "value", None)
                    if value is None:
                        value = getattr(pt, "sum", 0.0)
                    points.append((attrs, float(value)))
                results[metric.name] = points
    return results


def test_json_log_formatter_includes_request_id_trace_id_and_exception():
    formatter = telemetry.JsonLogFormatter()
    tracer_provider = TracerProvider()
    tracer = tracer_provider.get_tracer("test-telemetry")

    token = telemetry.set_request_id("req-abc123")
    try:
        with tracer.start_as_current_span("test-span") as span:
            span_ctx = span.get_span_context()
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                exc_info = sys.exc_info()

            record = logging.LogRecord(
                name="backend.test",
                level=logging.ERROR,
                pathname=__file__,
                lineno=42,
                msg="something failed: %s",
                args=("details",),
                exc_info=exc_info,
            )
            rendered = formatter.format(record)
    finally:
        telemetry.reset_request_id(token)

    # Must be single-line valid JSON
    assert "\n" not in rendered
    parsed = json.loads(rendered)
    assert parsed["level"] == "ERROR"
    assert parsed["logger"] == "backend.test"
    assert parsed["message"] == "something failed: details"
    assert parsed["request_id"] == "req-abc123"
    assert parsed["trace_id"] == f"{span_ctx.trace_id:032x}"
    assert parsed["span_id"] == f"{span_ctx.span_id:016x}"
    assert "RuntimeError: boom" in parsed["exception"]
    assert "timestamp" in parsed

    # After reset, request_id and trace_id are omitted outside span
    plain_record = logging.LogRecord(
        name="backend.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=60,
        msg="hello",
        args=(),
        exc_info=None,
    )
    plain = json.loads(formatter.format(plain_record))
    assert plain["message"] == "hello"
    assert "request_id" not in plain
    assert "trace_id" not in plain
    assert "exception" not in plain


def test_configure_logging_no_duplicate_handlers():
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    try:
        telemetry.configure_logging("DEBUG", "json")
        telemetry.configure_logging("INFO", "json")
        studio_handlers = [h for h in root.handlers if getattr(h, "_interview_studio_handler", False)]
        assert len(studio_handlers) == 1
        assert isinstance(studio_handlers[0].formatter, telemetry.JsonLogFormatter)
        assert root.level == logging.INFO

        telemetry.configure_logging("WARNING", "text")
        studio_handlers = [h for h in root.handlers if getattr(h, "_interview_studio_handler", False)]
        assert len(studio_handlers) == 1
        assert not isinstance(studio_handlers[0].formatter, telemetry.JsonLogFormatter)
        assert root.level == logging.WARNING
    finally:
        root.handlers[:] = original_handlers
        root.setLevel(original_level)


def test_metric_recording_with_in_memory_metric_reader():
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    telemetry.configure_instruments(provider)
    try:
        telemetry.record_llm_call(
            model="gpt-4o-mini",
            operation="complete_json",
            duration_ms=125.5,
            status="ok",
            prompt_tokens=120,
            completion_tokens=45,
        )
        telemetry.record_llm_failover(
            from_model="gpt-4o-mini",
            to_model="gemini-3.1-flash-lite-preview",
            reason="RateLimitError",
        )
        telemetry.record_voice_error("agent_turn_error")

        collected = _collect_metric_points(reader)
        assert ("llm.calls" in collected)
        assert collected["llm.calls"] == [
            ({"model": "gpt-4o-mini", "operation": "complete_json", "status": "ok"}, 1.0)
        ]

        assert "llm.duration_ms" in collected
        assert collected["llm.duration_ms"] == [
            ({"model": "gpt-4o-mini", "operation": "complete_json", "status": "ok"}, 125.5)
        ]

        assert "llm.tokens" in collected
        token_map = {
            (attrs["model"], attrs["operation"], attrs["token_type"]): val
            for attrs, val in collected["llm.tokens"]
        }
        assert token_map[("gpt-4o-mini", "complete_json", "prompt")] == 120.0
        assert token_map[("gpt-4o-mini", "complete_json", "completion")] == 45.0

        assert collected["llm.failovers"] == [
            (
                {
                    "from_model": "gpt-4o-mini",
                    "to_model": "gemini-3.1-flash-lite-preview",
                    "reason": "RateLimitError",
                },
                1.0,
            )
        ]
        assert collected["voice.errors"] == [({"code": "agent_turn_error"}, 1.0)]
    finally:
        provider.shutdown()
        telemetry.configure_instruments()


def test_setup_telemetry_noop_when_disabled():
    test_app = FastAPI()
    fake_settings = SimpleNamespace(
        otel_enabled=False,
        otel_service_name="test-svc",
        otel_exporter_otlp_endpoint="http://127.0.0.1:4318",
    )
    telemetry.setup_telemetry(test_app, fake_settings)
    assert id(test_app) not in telemetry._instrumented_apps


@pytest.mark.asyncio
async def test_llm_service_records_metrics_and_failover(monkeypatch):
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    telemetry.configure_instruments(provider)

    svc = LLMService()
    monkeypatch.setattr(
        svc,
        "_active_candidates",
        lambda: [
            ("k1", "https://primary.example/v1", "primary-model"),
            ("k2", "https://fallback.example/v1", "fallback-model"),
        ],
    )

    class _RateLimitErr(Exception):
        status_code = 429

    primary_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(side_effect=_RateLimitErr("rate_limit")))
        )
    )
    fallback_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=30, completion_tokens=10),
    )
    fallback_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=fallback_resp))
        )
    )

    def _fake_client_for(api_key: str, base_url: str):
        return primary_client if api_key == "k1" else fallback_client

    monkeypatch.setattr(svc, "_client_for", _fake_client_for)

    try:
        result = await svc.complete_json("sys", "user json")
        assert result == {"ok": True}

        collected = _collect_metric_points(reader)
        calls = {(a["model"], a["operation"], a["status"]): v for a, v in collected["llm.calls"]}
        assert calls[("primary-model", "complete_json", "error")] == 1.0
        assert calls[("fallback-model", "complete_json", "ok")] == 1.0

        assert collected["llm.failovers"] == [
            (
                {
                    "from_model": "primary-model",
                    "to_model": "fallback-model",
                    "reason": "_RateLimitErr",
                },
                1.0,
            )
        ]
        token_map = {(a["model"], a["token_type"]): v for a, v in collected["llm.tokens"]}
        assert token_map[("fallback-model", "prompt")] == 30.0
        assert token_map[("fallback-model", "completion")] == 10.0
    finally:
        provider.shutdown()
        telemetry.configure_instruments()


def test_parse_otlp_headers_for_axiom_and_grafana():
    raw = "Authorization=Bearer xaat-abc123==, X-Axiom-Dataset=interview-studio, invalid_entry, "
    parsed = telemetry.parse_otlp_headers(raw)
    assert parsed == {
        "Authorization": "Bearer xaat-abc123==",
        "X-Axiom-Dataset": "interview-studio",
    }
    assert telemetry.parse_otlp_headers("") == {}


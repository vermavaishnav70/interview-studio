from __future__ import annotations

import json
import logging
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI
from opentelemetry import metrics, trace
from opentelemetry.metrics import Counter, Histogram, MeterProvider
from opentelemetry.sdk.metrics import MeterProvider as SDKMeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

_request_id_var: ContextVar[str] = ContextVar("request_id", default="")

_instrumented_apps: set[int] = set()
_active_meter_provider: MeterProvider | None = None
_llm_calls_counter: Counter | None = None
_llm_duration_histogram: Histogram | None = None
_llm_tokens_counter: Counter | None = None
_llm_failovers_counter: Counter | None = None
_voice_errors_counter: Counter | None = None


def set_request_id(request_id: str) -> Token[str]:
    """Bind the current request_id into async-safe contextvars."""
    return _request_id_var.set(request_id)


def reset_request_id(token: Token[str]) -> None:
    """Restore the previous request_id contextvar value."""
    _request_id_var.reset(token)


def get_request_id() -> str:
    """Return the active request_id for the current execution context."""
    return _request_id_var.get()


class JsonLogFormatter(logging.Formatter):
    """Single-line structured JSON log formatter with request_id and OTel trace context."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        request_id = get_request_id()
        if request_id:
            payload["request_id"] = request_id

        span = trace.get_current_span()
        if span is not None:
            ctx = span.get_span_context()
            if ctx is not None and ctx.is_valid:
                payload["trace_id"] = f"{ctx.trace_id:032x}"
                payload["span_id"] = f"{ctx.span_id:016x}"

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(log_level: str, log_format: str) -> None:
    """Configure root logger cleanly without duplicating handlers."""
    raw_level = getattr(logging, (log_level or "INFO").upper(), logging.INFO)
    level = raw_level if isinstance(raw_level, int) else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)

    for existing in list(root.handlers):
        if getattr(existing, "_interview_studio_handler", False) or type(existing) is logging.StreamHandler:
            root.removeHandler(existing)

    handler = logging.StreamHandler()
    setattr(handler, "_interview_studio_handler", True)
    if (log_format or "text").strip().lower() == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s")
        )
    root.addHandler(handler)


def configure_instruments(meter_provider: MeterProvider | None = None) -> None:
    """Bind OTel metric instruments to the given (or global) MeterProvider."""
    global _active_meter_provider
    global _llm_calls_counter
    global _llm_duration_histogram
    global _llm_tokens_counter
    global _llm_failovers_counter
    global _voice_errors_counter

    provider = meter_provider if meter_provider is not None else metrics.get_meter_provider()
    meter = provider.get_meter("interview-studio")
    _active_meter_provider = provider
    _llm_calls_counter = meter.create_counter(
        name="llm.calls",
        description="Total number of LLM requests attempted",
    )
    _llm_duration_histogram = meter.create_histogram(
        name="llm.duration_ms",
        unit="ms",
        description="Duration of LLM calls in milliseconds",
    )
    _llm_tokens_counter = meter.create_counter(
        name="llm.tokens",
        description="Total LLM prompt and completion tokens consumed",
    )
    _llm_failovers_counter = meter.create_counter(
        name="llm.failovers",
        description="Total LLM model failover events",
    )
    _voice_errors_counter = meter.create_counter(
        name="voice.errors",
        description="Total Voice Gateway turn and connection errors",
    )


def _ensure_instruments() -> None:
    if _llm_calls_counter is None:
        configure_instruments()


def get_tracer(name: str = "interview-studio") -> trace.Tracer:
    """Return an OpenTelemetry tracer (safe no-op when OTel is disabled)."""
    return trace.get_tracer(name)


def parse_otlp_headers(raw_headers: str) -> dict[str, str]:
    """Parse comma-separated OTLP `key=value` headers (e.g. Axiom / Grafana Cloud)."""
    parsed: dict[str, str] = {}
    for pair in (raw_headers or "").split(","):
        item = pair.strip()
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key:
            parsed[key] = value
    return parsed


def setup_telemetry(app: FastAPI, settings: Any) -> None:
    """
    Initialize OpenTelemetry tracing, metrics, and FastAPI instrumentation.

    When `settings.otel_enabled` is False, this is a lightweight no-op that starts
    no background threads and leaves global providers untouched for fast offline tests.
    """
    if not getattr(settings, "otel_enabled", False):
        return

    service_name = getattr(settings, "otel_service_name", "interview-studio-api")
    endpoint = (getattr(settings, "otel_exporter_otlp_endpoint", "") or "").strip()
    headers = parse_otlp_headers(getattr(settings, "otel_exporter_otlp_headers", "") or "")
    metrics_headers_raw = (getattr(settings, "otel_exporter_otlp_metrics_headers", "") or "").strip()
    metrics_headers = (
        {**headers, **parse_otlp_headers(metrics_headers_raw)}
        if metrics_headers_raw
        else headers
    )
    resource = Resource.create({"service.name": service_name})

    tracer_provider = SDKTracerProvider(resource=resource)
    metric_readers: list[Any] = []

    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        base = endpoint.rstrip("/")
        for suffix in ("/v1/traces", "/v1/metrics"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        traces_endpoint = f"{base}/v1/traces"
        metrics_endpoint = f"{base}/v1/metrics"
        trace_exporter_kwargs: dict[str, Any] = {"headers": headers} if headers else {}
        metric_exporter_kwargs: dict[str, Any] = (
            {"headers": metrics_headers} if metrics_headers else {}
        )

        tracer_provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=traces_endpoint, **trace_exporter_kwargs))
        )
        metric_readers.append(
            PeriodicExportingMetricReader(
                OTLPMetricExporter(endpoint=metrics_endpoint, **metric_exporter_kwargs)
            )
        )

    meter_provider = SDKMeterProvider(resource=resource, metric_readers=metric_readers)
    trace.set_tracer_provider(tracer_provider)
    metrics.set_meter_provider(meter_provider)
    configure_instruments(meter_provider)

    app_id = id(app)
    if app_id not in _instrumented_apps:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
        )
        _instrumented_apps.add(app_id)


def record_llm_call(
    model: str,
    operation: str,
    duration_ms: float,
    status: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> None:
    """Record an LLM call counter, duration histogram, and token counters."""
    try:
        _ensure_instruments()
        attrs = {"model": model, "operation": operation, "status": status}
        if _llm_calls_counter is not None:
            _llm_calls_counter.add(1, attributes=attrs)
        if _llm_duration_histogram is not None:
            _llm_duration_histogram.record(max(0.0, float(duration_ms)), attributes=attrs)
        if _llm_tokens_counter is not None:
            if prompt_tokens > 0:
                _llm_tokens_counter.add(
                    int(prompt_tokens),
                    attributes={"model": model, "operation": operation, "token_type": "prompt"},
                )
            if completion_tokens > 0:
                _llm_tokens_counter.add(
                    int(completion_tokens),
                    attributes={"model": model, "operation": operation, "token_type": "completion"},
                )
    except Exception:
        pass


def record_llm_failover(from_model: str, to_model: str, reason: str) -> None:
    """Record an LLM failover event."""
    try:
        _ensure_instruments()
        if _llm_failovers_counter is not None:
            _llm_failovers_counter.add(
                1,
                attributes={"from_model": from_model, "to_model": to_model, "reason": reason},
            )
    except Exception:
        pass


def record_voice_error(code: str) -> None:
    """Record a Voice Gateway turn or connection error."""
    try:
        _ensure_instruments()
        if _voice_errors_counter is not None:
            _voice_errors_counter.add(1, attributes={"code": code})
    except Exception:
        pass

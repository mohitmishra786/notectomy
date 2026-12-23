"""OpenTelemetry trace recorder using GenAI semantic conventions and provenance attributes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
import json
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Span, Status, StatusCode

GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_TOTAL_TOKENS = "gen_ai.usage.total_tokens"

ATTR_ALIASES: dict[str, str] = {
    "tenant_id": "tenant.id",
    "user_id": "user.id",
    "session_id": "session.id",
    "step_tau": "session.step_tau",
    "session_step_tau": "session.step_tau",
    "packet_ids": "provenance.packet_ids",
    "provenance_packet_ids": "provenance.packet_ids",
    "trust_label": "provenance.trust_label",
    "provenance_trust_label": "provenance.trust_label",
    "sink_name": "sink.name",
    "sink_decision": "sink.decision",
    "sink_latency_ms": "sink.latency_ms",
    "model": GEN_AI_REQUEST_MODEL,
    "gen_ai_request_model": GEN_AI_REQUEST_MODEL,
    "prompt_tokens": GEN_AI_INPUT_TOKENS,
    "completion_tokens": GEN_AI_OUTPUT_TOKENS,
    "total_tokens": GEN_AI_TOTAL_TOKENS,
}


def _unwrap_primitive(value: Any) -> Any:
    """Convert Enum values before checking standard primitive types."""
    if isinstance(value, Enum):
        return value.value
    return value


def sanitize_attribute_value(value: Any) -> str | bool | int | float | tuple[str, ...]:
    """Normalize an attribute value into an OpenTelemetry-compatible type."""
    val = _unwrap_primitive(value)
    if isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (list, tuple, set)):
        return tuple(str(_unwrap_primitive(item)) for item in val)
    if isinstance(val, dict):
        return json.dumps(val, sort_keys=True, default=str)
    return str(val)


def normalize_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    """Map Pythonic attribute aliases to dotted OTel keys and drop None values."""
    normalized: dict[str, Any] = {}
    for key, value in attrs.items():
        if value is None:
            continue
        otel_key = ATTR_ALIASES.get(key, key)
        normalized[otel_key] = sanitize_attribute_value(value)
    return normalized


def _span_to_record(span: ReadableSpan) -> dict[str, Any]:
    """Convert an OpenTelemetry ReadableSpan into a JSON-serializable dict."""
    raw_attrs = dict(span.attributes or {})
    attrs: dict[str, Any] = {
        k: list(v) if isinstance(v, tuple) else v for k, v in raw_attrs.items()
    }
    start_ns = span.start_time or 0
    end_ns = span.end_time or start_ns
    duration_ms = round((end_ns - start_ns) / 1_000_000.0, 6)
    return {
        "name": span.name,
        "trace_id": format(span.context.trace_id, "032x") if span.context else None,
        "span_id": format(span.context.span_id, "016x") if span.context else None,
        "parent_span_id": format(span.parent.span_id, "016x") if span.parent else None,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "duration_ms": duration_ms,
        "status": span.status.status_code.name,
        "attributes": attrs,
    }


class TraceRecorder:
    """In-memory OpenTelemetry trace recorder for deterministic and LLM spans."""

    def __init__(self, instrumentation_name: str = "agent_trace_research.otel") -> None:
        self._exporter = InMemorySpanExporter()
        self._provider = TracerProvider()
        self._provider.add_span_processor(SimpleSpanProcessor(self._exporter))
        self._tracer = self._provider.get_tracer(instrumentation_name)

    def set_span_attributes(self, span: Span, **attrs: Any) -> None:
        """Safely set normalized attributes on an active OpenTelemetry span."""
        for key, value in normalize_attributes(attrs).items():
            span.set_attribute(key, value)

    @contextmanager
    def start_span(
        self,
        operation_name: str,
        provider_name: str = "deterministic",
        **attrs: Any,
    ) -> Iterator[Span]:
        """Context manager starting a span with GenAI and provenance attributes."""
        base_attrs = {
            GEN_AI_OPERATION_NAME: operation_name,
            GEN_AI_PROVIDER_NAME: provider_name,
            **attrs,
        }
        with self._tracer.start_as_current_span(operation_name) as span:
            self.set_span_attributes(span, **base_attrs)
            try:
                yield span
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
            else:
                if span.status.status_code == StatusCode.UNSET:
                    span.set_status(Status(StatusCode.OK))

    def export_records(self) -> list[dict[str, Any]]:
        """Return finished spans formatted as JSON-serializable dictionaries."""
        return [_span_to_record(span) for span in self._exporter.get_finished_spans()]

    def clear(self) -> None:
        """Clear all finished spans from the in-memory exporter."""
        self._exporter.clear()

    def write_jsonl(self, path: str | Path) -> None:
        """Write all recorded span records as JSON Lines to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        records = self.export_records()
        with target.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, default=str) + "\n")

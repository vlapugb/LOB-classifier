"""Execution trace construction, sanitization, and thread-safe telemetry sinks."""

from lob_classifier.telemetry.sinks import (
    CompositeTelemetrySink,
    InMemoryTelemetrySink,
    JsonlTelemetrySink,
    NullTelemetrySink,
    TelemetrySink,
)
from lob_classifier.telemetry.trace import (
    TraceBuilder,
    decision_to_dict,
    result_to_dict,
    sanitize_value,
    trace_to_dict,
)

__all__ = [
    "CompositeTelemetrySink",
    "InMemoryTelemetrySink",
    "JsonlTelemetrySink",
    "NullTelemetrySink",
    "TelemetrySink",
    "TraceBuilder",
    "decision_to_dict",
    "result_to_dict",
    "sanitize_value",
    "trace_to_dict",
]

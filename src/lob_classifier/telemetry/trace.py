"""Structured execution trace builder and sanitized JSON serialization."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Self

import numpy as np

from lob_classifier.domain import (
    CalibratedHypothesisOutput,
    ClassificationResult,
    Decision,
    EarlyExitInfo,
    ExecutionMode,
    ExecutionTrace,
    FeatureEvent,
    HypothesisOutput,
    QualityReport,
)

_MAX_INLINE_1D_ARRAY_SIZE = 16


def sanitize_value(value: Any) -> Any:
    """Recursively convert values into strictly JSON-serializable primitives.

    Binary buffers and large or multi-dimensional NumPy arrays are replaced
    with compact redaction strings so raw pixel payloads never leak into logs.
    Non-finite floats (NaN, Inf, -Inf) are converted to ``None``.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return sanitize_value(value.value)
    if isinstance(value, np.generic):
        return sanitize_value(value.item())
    if isinstance(value, int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return f"<redacted bytes len={len(value)}>"
    if isinstance(value, np.ndarray):
        if value.ndim == 1 and value.size <= _MAX_INLINE_1D_ARRAY_SIZE:
            return [sanitize_value(item) for item in value.tolist()]
        return f"<redacted ndarray shape={value.shape} dtype={value.dtype}>"
    if isinstance(value, dict):
        return {str(key): sanitize_value(val) for key, val in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [sanitize_value(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field_info.name: sanitize_value(getattr(value, field_info.name))
            for field_info in dataclasses.fields(value)
            if not field_info.name.startswith("_")
        }
    return str(value)


class TraceBuilder:
    """Incrementally constructs an ``ExecutionTrace`` during pipeline execution."""

    def __init__(
        self,
        sample_id: str | None,
        pipeline_version: str,
        config_hash: str,
        mode: ExecutionMode,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._sample_id = sample_id
        self._pipeline_version = pipeline_version
        self._config_hash = config_hash
        self._mode = mode
        self._content_hash = ""
        self._phash = ""
        self._quality_report: QualityReport | None = None
        self._feature_events: list[FeatureEvent] = []
        self._hypothesis_outputs: list[HypothesisOutput] = []
        self._calibrated_outputs: list[CalibratedHypothesisOutput] = []
        self._early_exit = EarlyExitInfo(triggered=False)
        self._stage_latencies_ms: dict[str, float] = {}
        self._metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}

    def set_hashes(self, content_hash: str, phash: str) -> Self:
        """Record exact content and perceptual hashes for the input image."""
        self._content_hash = content_hash
        self._phash = phash
        return self

    def set_quality(self, report: QualityReport) -> Self:
        """Record the ingestion quality gate report."""
        self._quality_report = report
        return self

    def add_stage_latency(self, stage_name: str, latency_ms: float) -> Self:
        """Record elapsed time in milliseconds for a pipeline stage."""
        self._stage_latencies_ms[stage_name] = latency_ms
        return self

    def set_feature_events(self, events: Sequence[FeatureEvent]) -> Self:
        """Record feature lookup and computation telemetry events."""
        self._feature_events = list(events)
        return self

    def set_hypothesis_outputs(self, outputs: Sequence[HypothesisOutput]) -> Self:
        """Record raw uncalibrated outputs from executed hypotheses."""
        self._hypothesis_outputs = list(outputs)
        return self

    def set_calibrated_outputs(
        self, calibrated: Sequence[CalibratedHypothesisOutput]
    ) -> Self:
        """Record calibrated outputs used for arbitration."""
        self._calibrated_outputs = list(calibrated)
        return self

    def set_early_exit(self, info: EarlyExitInfo) -> Self:
        """Record whether cascade early exit was triggered."""
        self._early_exit = info
        return self

    def build(self, total_latency_ms: float) -> ExecutionTrace:
        """Finalize and return the assembled ``ExecutionTrace``."""
        return ExecutionTrace(
            sample_id=self._sample_id,
            pipeline_version=self._pipeline_version,
            config_hash=self._config_hash,
            mode=self._mode,
            content_hash=self._content_hash,
            phash=self._phash,
            quality_report=self._quality_report,
            feature_events=list(self._feature_events),
            hypothesis_outputs=list(self._hypothesis_outputs),
            calibrated_outputs=list(self._calibrated_outputs),
            early_exit=self._early_exit,
            stage_latencies_ms=dict(self._stage_latencies_ms),
            total_latency_ms=total_latency_ms,
            metadata=dict(self._metadata),
        )


def decision_to_dict(decision: Decision) -> dict[str, Any]:
    """Serialize a ``Decision`` into a sanitized JSON-compatible dictionary."""
    return {
        "label": sanitize_value(decision.label),
        "confidence": sanitize_value(decision.confidence),
        "probabilities": sanitize_value(decision.probabilities),
        "status": sanitize_value(decision.status),
        "reason": sanitize_value(decision.reason),
        "conflict": sanitize_value(decision.conflict),
        "active_hypotheses": sanitize_value(decision.active_hypotheses),
        "is_abstained": bool(decision.is_abstained),
    }


def trace_to_dict(trace: ExecutionTrace) -> dict[str, Any]:
    """Serialize an ``ExecutionTrace`` without raw binary or pixel payloads."""
    return {
        "sample_id": sanitize_value(trace.sample_id),
        "pipeline_version": sanitize_value(trace.pipeline_version),
        "config_hash": sanitize_value(trace.config_hash),
        "mode": sanitize_value(trace.mode),
        "content_hash": sanitize_value(trace.content_hash),
        "phash": sanitize_value(trace.phash),
        "quality_report": sanitize_value(trace.quality_report),
        "feature_events": sanitize_value(trace.feature_events),
        "hypothesis_outputs": sanitize_value(trace.hypothesis_outputs),
        "calibrated_outputs": sanitize_value(trace.calibrated_outputs),
        "early_exit": sanitize_value(trace.early_exit),
        "stage_latencies_ms": sanitize_value(trace.stage_latencies_ms),
        "total_latency_ms": sanitize_value(trace.total_latency_ms),
        "metadata": sanitize_value(trace.metadata),
    }


def result_to_dict(result: ClassificationResult) -> dict[str, Any]:
    """Serialize a ``ClassificationResult`` preserving decision and trace fields."""
    data = trace_to_dict(result.trace)
    data["decision"] = decision_to_dict(result.decision)
    return data

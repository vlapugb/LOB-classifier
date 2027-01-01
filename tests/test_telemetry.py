"""Unit tests for the telemetry module (trace serialization and sinks)."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lob_classifier.domain import (
    CalibratedHypothesisOutput,
    ClassificationResult,
    ConflictReport,
    Decision,
    DecisionStatus,
    EarlyExitInfo,
    ExecutionMode,
    ExecutionTrace,
    FeatureEvent,
    HypothesisOutput,
    HypothesisStatus,
    HypothesisTier,
    NormalizedImage,
    QualityReport,
    RawImagePayload,
)
from lob_classifier.telemetry import (
    CompositeTelemetrySink,
    InMemoryTelemetrySink,
    JsonlTelemetrySink,
    NullTelemetrySink,
    TelemetrySink,
    TraceBuilder,
    decision_to_dict,
    result_to_dict,
    sanitize_value,
    trace_to_dict,
)


def _make_sample_trace(
    sample_id: str | None = "s-001",
    signals: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> ExecutionTrace:
    builder = TraceBuilder(
        sample_id=sample_id,
        pipeline_version="0.1.0",
        config_hash="cfg-hash-abc",
        mode=ExecutionMode.CASCADE,
        metadata=metadata,
    )
    builder.set_hashes(content_hash="sha256-deadbeef", phash="0123456789abcdef")
    builder.set_quality(
        QualityReport(passed=True, reasons=(), metrics={"occupied_ratio": 0.21})
    )
    builder.set_feature_events(
        [
            FeatureEvent(
                name="lob_heatmap",
                version="1.0",
                cache_hit=False,
                latency_ms=1.25,
                error=None,
            )
        ]
    )
    raw_output = HypothesisOutput(
        name="order_book_imbalance",
        version="1.0",
        tier=HypothesisTier.TIER_1_HEURISTIC,
        status=HypothesisStatus.OK,
        raw_scores={"Up": 0.7, "Flat": 0.2, "Down": 0.1},
        confidence=0.7,
        latency_ms=0.42,
        signals=signals if signals is not None else {"obi_overall": 0.35},
        reason="positive imbalance",
        error=None,
    )
    builder.set_hypothesis_outputs([raw_output])
    builder.set_calibrated_outputs(
        [
            CalibratedHypothesisOutput(
                output=raw_output,
                probabilities={"Up": 0.7, "Flat": 0.2, "Down": 0.1},
                top_label="Up",
                top_confidence=0.7,
                weight=1.0,
            )
        ]
    )
    builder.set_early_exit(
        EarlyExitInfo(triggered=True, after_tier=1, reason="high confidence")
    )
    builder.add_stage_latency("ingestion", 0.8)
    builder.add_stage_latency("arbitration", 0.15)
    return builder.build(total_latency_ms=2.62)


def _make_sample_decision(
    status: DecisionStatus = DecisionStatus.DECIDED,
    conflict: ConflictReport | None = None,
) -> Decision:
    return Decision(
        label="Up" if status == DecisionStatus.DECIDED else "Unknown",
        confidence=0.72,
        probabilities={"Up": 0.72, "Flat": 0.18, "Down": 0.10},
        status=status,
        reason="weighted vote",
        conflict=conflict,
        active_hypotheses=2,
    )


class TestSanitizeValue:
    def test_primitives_preserved(self) -> None:
        assert sanitize_value(None) is None
        assert sanitize_value(True) is True
        assert type(sanitize_value(True)) is bool
        assert sanitize_value(42) == 42
        assert sanitize_value(3.25) == 3.25
        assert sanitize_value("hello") == "hello"

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_floats_become_none(self, bad: float) -> None:
        assert sanitize_value(bad) is None

    def test_enums_datetime_path(self) -> None:
        ts = datetime(2026, 5, 1, 12, 30, 0, tzinfo=UTC)
        assert sanitize_value(ExecutionMode.CASCADE) == "cascade"
        assert sanitize_value(HypothesisTier.TIER_2_EMBEDDING_ML) == 2
        assert sanitize_value(ts) == ts.isoformat()
        assert sanitize_value(Path("/tmp/example/file.png")) == "/tmp/example/file.png"

    def test_binary_buffers_redacted(self) -> None:
        raw_bytes = b"\x00\x01\x02\x03"
        raw_ba = bytearray(b"abcdef")
        raw_mv = memoryview(b"xyz")

        assert sanitize_value(raw_bytes) == "<redacted bytes len=4>"
        assert sanitize_value(raw_ba) == "<redacted bytes len=6>"
        assert sanitize_value(raw_mv) == "<redacted bytes len=3>"

    def test_ndarray_small_1d_converted_and_others_redacted(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        small_1d = np.array([1.0, float("nan"), 3.5], dtype=np.float32)
        sanitized_small = sanitize_value(small_1d)
        assert sanitized_small == [1.0, None, 3.5]

        boundary_1d = np.arange(16, dtype=np.int32)
        assert sanitize_value(boundary_1d) == list(range(16))

        large_1d = np.arange(17, dtype=np.int32)
        assert sanitize_value(large_1d) == "<redacted ndarray shape=(17,) dtype=int32>"

        matrix = np.zeros((2, 2), dtype=np.float32)
        assert sanitize_value(matrix) == "<redacted ndarray shape=(2, 2) dtype=float32>"

        assert (
            sanitize_value(sample_lob_rgb)
            == "<redacted ndarray shape=(128, 128, 3) dtype=uint8>"
        )

    def test_numpy_scalars(self) -> None:
        assert sanitize_value(np.int64(7)) == 7
        assert type(sanitize_value(np.int64(7))) is int
        assert sanitize_value(np.float32(1.5)) == 1.5
        assert sanitize_value(np.float64("inf")) is None
        assert sanitize_value(np.bool_(False)) is False
        assert type(sanitize_value(np.bool_(False))) is bool

    def test_nested_containers_and_non_string_keys(self) -> None:
        payload: dict[Any, Any] = {
            1: (b"hi", np.array([1, 2], dtype=np.int16)),
            "items": [1, {"nested": bytearray(b"123")}],
            "tags": {"alpha"},
        }
        result = sanitize_value(payload)
        assert result == {
            "1": ["<redacted bytes len=2>", [1, 2]],
            "items": [1, {"nested": "<redacted bytes len=3>"}],
            "tags": ["alpha"],
        }
        json.dumps(result, allow_nan=False)

    def test_dataclass_fields_sanitized_without_private_caches(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        img = NormalizedImage(
            rgb=sample_lob_rgb,
            original_size=(128, 128),
            cropped_size=(128, 128),
            roi_applied=False,
            content_hash="abc",
            phash="def",
            quality_report=QualityReport(passed=True),
        )
        # Populate memoized caches to verify they are excluded.
        _ = img.get_resized(64, 64)
        _ = img.get_tick_grid(2)

        out = sanitize_value(img)
        assert out["rgb"] == "<redacted ndarray shape=(128, 128, 3) dtype=uint8>"
        assert "_resized_cache" not in out
        assert "_tick_grid_cache" not in out

        raw_payload = RawImagePayload(image_bytes=b"\x89PNG\r\n")
        payload_out = sanitize_value(raw_payload)
        assert payload_out["image_bytes"] == "<redacted bytes len=6>"

        @dataclass
        class _CustomObj:
            value: float

        assert sanitize_value(_CustomObj(value=float("nan"))) == {"value": None}

    def test_fallback_uses_str(self) -> None:
        class _Unserializable:
            def __str__(self) -> str:
                return "custom-repr"

        assert sanitize_value(_Unserializable()) == "custom-repr"


class TestTraceBuilderAndSerialization:
    def test_trace_builder_copies_mutable_inputs(self) -> None:
        meta = {"symbol": "BTCUSDT"}
        events = [FeatureEvent(name="f1", version="1", cache_hit=True, latency_ms=0.1)]
        builder = TraceBuilder(
            sample_id="s-1",
            pipeline_version="0.2.0",
            config_hash="cfg123",
            mode=ExecutionMode.FULL_EVAL,
            metadata=meta,
        )
        builder.set_feature_events(events)
        builder.set_hashes("c-hash", "p-hash")
        builder.add_stage_latency("features", 1.5)

        meta["symbol"] = "ETHUSDT"
        events.clear()

        trace = builder.build(total_latency_ms=3.0)
        assert trace.metadata == {"symbol": "BTCUSDT"}
        assert len(trace.feature_events) == 1
        assert trace.content_hash == "c-hash"
        assert trace.phash == "p-hash"
        assert trace.stage_latencies_ms == {"features": 1.5}
        assert trace.total_latency_ms == 3.0

    def test_trace_to_dict_sanitizes_raw_binary_and_ndarray(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        trace = _make_sample_trace(
            signals={
                "obi_overall": 0.4,
                "raw_png": b"\x89PNG\r\n\x1a\n",
                "buffer": bytearray(b"\x01\x02\x03"),
                "pixels": sample_lob_rgb,
                "nested": {
                    "mem": memoryview(b"abcd"),
                    "nan_metric": math.nan,
                    "small_vec": np.array([0.1, 0.2, 0.3], dtype=np.float64),
                },
            },
            metadata={"extra_img": np.zeros((16, 16, 3), dtype=np.uint8)},
        )

        serialized = trace_to_dict(trace)
        encoded = json.dumps(serialized, allow_nan=False)
        decoded = json.loads(encoded)

        signals = decoded["hypothesis_outputs"][0]["signals"]
        assert signals["raw_png"] == "<redacted bytes len=8>"
        assert signals["buffer"] == "<redacted bytes len=3>"
        assert signals["pixels"] == "<redacted ndarray shape=(128, 128, 3) dtype=uint8>"
        assert signals["nested"]["mem"] == "<redacted bytes len=4>"
        assert signals["nested"]["nan_metric"] is None
        assert signals["nested"]["small_vec"] == pytest.approx([0.1, 0.2, 0.3])
        assert (
            decoded["metadata"]["extra_img"]
            == "<redacted ndarray shape=(16, 16, 3) dtype=uint8>"
        )

    def test_decision_to_dict_with_and_without_conflict(self) -> None:
        decided = _make_sample_decision(DecisionStatus.DECIDED, conflict=None)
        d1 = decision_to_dict(decided)
        assert d1["status"] == "decided"
        assert d1["is_abstained"] is False
        assert d1["conflict"] is None
        assert d1["active_hypotheses"] == 2
        json.dumps(d1, allow_nan=False)

        conflict = ConflictReport(
            has_conflict=True,
            disagreement_ratio=0.5,
            js_divergence=0.31,
            top1_top2_margin=0.04,
            conflicting_hypotheses=("h1", "h2"),
            details="split vote",
        )
        abstained = _make_sample_decision(DecisionStatus.ABSTAINED, conflict=conflict)
        d2 = decision_to_dict(abstained)
        assert d2["status"] == "abstained"
        assert d2["is_abstained"] is True
        assert d2["conflict"] == {
            "has_conflict": True,
            "disagreement_ratio": 0.5,
            "js_divergence": 0.31,
            "top1_top2_margin": 0.04,
            "conflicting_hypotheses": ["h1", "h2"],
            "details": "split vote",
        }
        json.dumps(d2, allow_nan=False)

    def test_result_to_dict_preserves_complete_metadata(self) -> None:
        trace = _make_sample_trace(metadata={"note": "сигнал OK"})
        decision = _make_sample_decision()
        result = ClassificationResult(decision=decision, trace=trace)

        data = result_to_dict(result)
        required_keys = {
            "sample_id",
            "config_hash",
            "content_hash",
            "decision",
            "feature_events",
            "hypothesis_outputs",
            "stage_latencies_ms",
            "total_latency_ms",
        }
        assert required_keys.issubset(data.keys())
        assert data["sample_id"] == "s-001"
        assert data["config_hash"] == "cfg-hash-abc"
        assert data["content_hash"] == "sha256-deadbeef"
        assert data["decision"]["label"] == "Up"
        assert len(data["feature_events"]) == 1
        assert len(data["hypothesis_outputs"]) == 1
        assert data["stage_latencies_ms"] == {"ingestion": 0.8, "arbitration": 0.15}
        assert data["total_latency_ms"] == 2.62
        assert data["metadata"] == {"note": "сигнал OK"}

        roundtrip = json.loads(json.dumps(data, ensure_ascii=False, allow_nan=False))
        assert roundtrip == data


class TestTelemetrySinks:
    def test_protocol_conformance(self, tmp_path: Path) -> None:
        mem = InMemoryTelemetrySink()
        null = NullTelemetrySink()
        jsonl = JsonlTelemetrySink(tmp_path / "trace.jsonl")
        comp = CompositeTelemetrySink([mem, jsonl])
        try:
            for sink in (mem, null, jsonl, comp):
                assert isinstance(sink, TelemetrySink)
        finally:
            comp.close()

    def test_null_sink_is_noop(self) -> None:
        sink = NullTelemetrySink()
        sink.emit(_make_sample_trace())
        sink.close()

    def test_in_memory_sink_returns_copy_and_clears(self) -> None:
        sink = InMemoryTelemetrySink()
        t1 = _make_sample_trace("a")
        t2 = _make_sample_trace("b")
        sink.emit(t1)
        sink.emit(t2)

        assert len(sink) == 2
        copied = sink.traces
        copied.clear()
        assert len(sink) == 2
        assert [t.sample_id for t in sink.traces] == ["a", "b"]

        sink.clear()
        assert len(sink) == 0
        sink.close()

    def test_jsonl_sink_writes_valid_lines_and_creates_parents(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "nested" / "dir" / "events.jsonl"
        t1 = _make_sample_trace("s-1", metadata={"tag": "тест"})
        t2 = _make_sample_trace("s-2", metadata={"tag": "ok"})

        with JsonlTelemetrySink(target) as sink:
            sink.emit(t1)
            sink.emit(t2)

        # Calling close again must be safe/idempotent.
        sink.close()

        lines = target.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0]) == trace_to_dict(t1)
        assert json.loads(lines[1]) == trace_to_dict(t2)
        assert "тест" in lines[0]

    def test_jsonl_sink_emit_after_close_raises(self, tmp_path: Path) -> None:
        sink = JsonlTelemetrySink(tmp_path / "closed.jsonl")
        sink.close()
        with pytest.raises(ValueError, match="closed"):
            sink.emit(_make_sample_trace("after-close"))

    def test_composite_sink_fans_out_emit_and_close(self, tmp_path: Path) -> None:
        target = tmp_path / "composite.jsonl"
        mem = InMemoryTelemetrySink()
        jsonl = JsonlTelemetrySink(target)
        comp = CompositeTelemetrySink([mem, jsonl])

        trace = _make_sample_trace("comp-1")
        comp.emit(trace)
        comp.close()

        assert len(mem) == 1
        assert mem.traces[0].sample_id == "comp-1"
        lines = target.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["sample_id"] == "comp-1"

    def test_composite_sink_closes_all_children_even_on_error(self) -> None:
        closed: list[str] = []

        class _FailingCloseSink:
            def emit(self, trace: ExecutionTrace) -> None:
                return None

            def close(self) -> None:
                closed.append("failing")
                raise RuntimeError("boom")

        class _RecordingCloseSink:
            def emit(self, trace: ExecutionTrace) -> None:
                return None

            def close(self) -> None:
                closed.append("recording")

        comp = CompositeTelemetrySink([_FailingCloseSink(), _RecordingCloseSink()])
        with pytest.raises(RuntimeError, match="boom"):
            comp.close()
        assert closed == ["failing", "recording"]

    def test_concurrent_emits_preserve_all_records(self, tmp_path: Path) -> None:
        num_threads = 8
        per_thread = 50
        expected = num_threads * per_thread

        target = tmp_path / "concurrent.jsonl"
        mem = InMemoryTelemetrySink()
        jsonl = JsonlTelemetrySink(target)
        comp = CompositeTelemetrySink([mem, jsonl])

        barrier = threading.Barrier(num_threads)

        def worker(tid: int) -> None:
            barrier.wait()
            for i in range(per_thread):
                comp.emit(_make_sample_trace(f"t{tid}-i{i}"))

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(num_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        comp.close()

        assert len(mem) == expected
        seen_mem = {t.sample_id for t in mem.traces}
        assert len(seen_mem) == expected

        lines = target.read_text(encoding="utf-8").splitlines()
        assert len(lines) == expected
        seen_jsonl = {json.loads(line)["sample_id"] for line in lines}
        assert seen_jsonl == seen_mem

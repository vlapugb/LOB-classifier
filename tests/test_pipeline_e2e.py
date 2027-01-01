"""End-to-end TDD tests for LOBClassifierPipeline and default YAML config."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lob_classifier import (
    BaseHypothesis,
    DecisionStatus,
    ExecutionMode,
    HypothesisOutput,
    HypothesisStatus,
    HypothesisTier,
    LabelSpace,
    LOBClassifierPipeline,
    PipelineConfig,
    RawImagePayload,
    SampleMetadata,
)
from lob_classifier.features import FeatureContext
from lob_classifier.hypotheses import abstain_output, ok_output
from lob_classifier.telemetry import InMemoryTelemetrySink, JsonlTelemetrySink, result_to_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "configs" / "default_pipeline.yaml"


def _make_blank_rgb() -> np.ndarray:
    return np.zeros((128, 128, 3), dtype=np.uint8)


class _DummyHypothesis(BaseHypothesis):
    """Test-only hypothesis for verifying populated pipeline execution."""

    version = "1.0.0"

    def __init__(
        self,
        name: str,
        *,
        tier: HypothesisTier = HypothesisTier.TIER_1_HEURISTIC,
        scores: dict[str, float] | None = None,
        confidence: float = 0.92,
        respect_cache_flag: bool = False,
    ) -> None:
        super().__init__(name=name)
        self.tier = tier
        self._scores = scores or {"Up": 0.92, "Flat": 0.05, "Down": 0.03}
        self._confidence = confidence
        self._respect_cache_flag = respect_cache_flag

    def predict(self, ctx: FeatureContext, label_space: LabelSpace) -> HypothesisOutput:
        if self._respect_cache_flag and not ctx.allow_cache_lookup:
            return abstain_output(self, reason="cache lookup disabled")
        return ok_output(self, raw_scores=self._scores, confidence=self._confidence)


class TestPipelineEndToEnd:
    def test_from_yaml_has_no_hypotheses_and_abstains_cleanly(
        self,
        sample_lob_rgb: np.ndarray,
    ) -> None:
        pipeline = LOBClassifierPipeline.from_yaml(DEFAULT_YAML)
        assert pipeline.hypotheses == ()

        payload = RawImagePayload(
            array=sample_lob_rgb,
            metadata=SampleMetadata(sample_id="s-000", symbol="BTCUSDT.P"),
        )
        result = pipeline.classify(payload)

        assert result.decision.status == DecisionStatus.ABSTAINED
        assert result.decision.label == "Unknown"
        assert result.decision.is_abstained is True
        assert result.trace.quality_report is not None
        assert result.trace.quality_report.passed is True
        assert result.trace.hypothesis_outputs == []
        assert len(result.trace.content_hash) == 64
        assert len(result.trace.phash) == 16
        assert isinstance(pipeline.telemetry_sink, InMemoryTelemetrySink)
        assert len(pipeline.telemetry_sink) == 1

    def test_explicit_empty_hypotheses_config_abstains_cleanly(
        self,
        sample_lob_rgb: np.ndarray,
    ) -> None:
        cfg = PipelineConfig.from_yaml(DEFAULT_YAML)
        cfg.hypotheses = []
        pipeline = LOBClassifierPipeline.from_config(cfg)
        assert pipeline.hypotheses == ()

        result = pipeline.classify(
            RawImagePayload(
                array=sample_lob_rgb,
                metadata=SampleMetadata(sample_id="s-empty"),
            )
        )
        assert result.decision.status == DecisionStatus.ABSTAINED
        assert result.decision.label == "Unknown"
        assert result.trace.hypothesis_outputs == []

    def test_populated_pipeline_classifies_valid_heatmap_end_to_end(
        self,
        sample_lob_rgb: np.ndarray,
    ) -> None:
        cfg = PipelineConfig.from_yaml(DEFAULT_YAML)
        cfg.hypotheses = []
        h1 = _DummyHypothesis("dummy_t1", tier=HypothesisTier.TIER_1_HEURISTIC)
        pipeline = LOBClassifierPipeline.from_config(cfg, extra_hypotheses=[h1])
        payload = RawImagePayload(
            array=sample_lob_rgb,
            metadata=SampleMetadata(sample_id="s-001", symbol="BTCUSDT.P"),
        )

        result = pipeline.classify(payload)

        assert result.decision.status == DecisionStatus.DECIDED
        assert result.decision.label == "Up"
        assert result.trace.sample_id == "s-001"
        assert result.trace.config_hash == pipeline.config.config_hash()
        assert result.trace.quality_report is not None
        assert result.trace.quality_report.passed is True
        assert len(result.trace.hypothesis_outputs) == 1
        assert isinstance(pipeline.telemetry_sink, InMemoryTelemetrySink)
        assert len(pipeline.telemetry_sink) == 1
        assert result.trace.total_latency_ms >= 0.0
        assert "ingestion" in result.trace.stage_latencies_ms

    def test_quality_gate_short_circuits_downstream_stages(self) -> None:
        h1 = _DummyHypothesis("dummy_t1")
        pipeline = LOBClassifierPipeline.from_yaml(DEFAULT_YAML, extra_hypotheses=[h1])
        payload = RawImagePayload(
            array=_make_blank_rgb(),
            metadata=SampleMetadata(sample_id="blank-1"),
        )

        result = pipeline.classify(payload)

        assert result.decision.status == DecisionStatus.REJECTED_QUALITY
        assert result.decision.label == "Unknown"
        assert result.decision.is_abstained is True
        assert result.trace.quality_report is not None
        assert result.trace.quality_report.passed is False
        assert result.trace.feature_events == []
        assert result.trace.hypothesis_outputs == []

    def test_invalid_bytes_returns_error_decision_safely(self) -> None:
        pipeline = LOBClassifierPipeline.from_yaml(DEFAULT_YAML)
        payload = RawImagePayload(
            image_bytes=b"not a valid png image",
            metadata=SampleMetadata(sample_id="bad-1"),
        )

        result = pipeline.classify(payload)

        assert result.decision.status == DecisionStatus.ERROR
        assert result.decision.label == "Unknown"
        assert result.decision.is_abstained is True
        assert "IngestionError" in result.decision.reason

    def test_per_request_mode_and_cache_overrides_do_not_mutate_defaults(
        self,
        sample_lob_rgb: np.ndarray,
    ) -> None:
        cfg = PipelineConfig.from_yaml(DEFAULT_YAML)
        cfg.hypotheses = []
        cfg.execution.mode = ExecutionMode.CASCADE
        cfg.execution.allow_cache_lookup = True
        cfg.execution.early_exit.min_active_hypotheses = 1
        cfg.execution.early_exit.min_confidence = 0.85
        cfg.execution.early_exit.min_margin = 0.40

        t0 = _DummyHypothesis(
            "cache_probe",
            tier=HypothesisTier.TIER_0_CACHE,
            scores={"Up": 0.96, "Flat": 0.02, "Down": 0.02},
            confidence=0.96,
            respect_cache_flag=True,
        )
        t3 = _DummyHypothesis("deep_probe", tier=HypothesisTier.TIER_3_DEEP_CV)
        pipeline = LOBClassifierPipeline.from_config(cfg, extra_hypotheses=[t0, t3])

        # Default CASCADE run exits early after Tier 0.
        cascade = pipeline.classify(
            RawImagePayload(array=sample_lob_rgb, metadata=SampleMetadata(sample_id="orig"))
        )
        cascade_statuses = {o.name: o.status for o in cascade.trace.hypothesis_outputs}
        assert cascade_statuses["cache_probe"] == HypothesisStatus.OK
        assert cascade_statuses["deep_probe"] == HypothesisStatus.SKIPPED

        # FULL_EVAL + allow_cache_lookup=False runs all tiers without mutating defaults.
        full = pipeline.classify(
            RawImagePayload(array=sample_lob_rgb, metadata=SampleMetadata(sample_id="override")),
            mode=ExecutionMode.FULL_EVAL,
            allow_cache_lookup=False,
        )

        assert full.trace.mode == ExecutionMode.FULL_EVAL
        statuses = {o.name: o.status for o in full.trace.hypothesis_outputs}
        assert statuses["cache_probe"] == HypothesisStatus.ABSTAIN
        assert statuses["deep_probe"] == HypothesisStatus.OK
        assert pipeline.config.execution.mode == ExecutionMode.CASCADE
        assert pipeline.config.execution.allow_cache_lookup is True

    def test_accessors_and_missing_hypothesis_key_error(self) -> None:
        h1 = _DummyHypothesis("custom_h")
        pipeline = LOBClassifierPipeline.from_yaml(DEFAULT_YAML, extra_hypotheses=[h1])

        found = pipeline.get_hypothesis("custom_h")
        assert found is h1
        assert pipeline.similarity_index is not None
        assert pipeline.duplicate_cache is not None
        assert pipeline.feature_cache is not None

        with pytest.raises(KeyError):
            pipeline.get_hypothesis("nonexistent")

    def test_classify_batch_preserves_order(self, sample_lob_rgb: np.ndarray) -> None:
        pipeline = LOBClassifierPipeline.from_yaml(DEFAULT_YAML)
        batch = [
            RawImagePayload(array=sample_lob_rgb, metadata=SampleMetadata(sample_id="b-1")),
            RawImagePayload(array=_make_blank_rgb(), metadata=SampleMetadata(sample_id="b-2")),
        ]

        results = pipeline.classify_batch(batch)

        assert len(results) == 2
        assert results[0].trace.sample_id == "b-1"
        assert results[1].trace.sample_id == "b-2"
        assert results[1].decision.status == DecisionStatus.REJECTED_QUALITY

    def test_jsonl_telemetry_contains_no_raw_image_bytes(
        self,
        tmp_path: Path,
        sample_lob_rgb: np.ndarray,
    ) -> None:
        jsonl_path = tmp_path / "traces.jsonl"
        cfg = PipelineConfig.from_yaml(DEFAULT_YAML)
        cfg.telemetry.sink = "jsonl"
        cfg.telemetry.jsonl_path = str(jsonl_path)
        pipeline = LOBClassifierPipeline.from_config(cfg)

        result = pipeline.classify(
            RawImagePayload(array=sample_lob_rgb, metadata=SampleMetadata(sample_id="j-1"))
        )
        assert isinstance(pipeline.telemetry_sink, JsonlTelemetrySink)
        pipeline.telemetry_sink.close()

        raw_text = jsonl_path.read_text(encoding="utf-8").strip()
        lines = raw_text.splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["sample_id"] == "j-1"
        assert parsed["config_hash"] == cfg.config_hash()
        assert "raw_rgb" not in parsed
        serialized = json.dumps(result_to_dict(result))
        assert json.loads(serialized)["decision"]["label"] == result.decision.label

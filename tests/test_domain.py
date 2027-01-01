"""Unit tests for lob_classifier.domain."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from lob_classifier.domain import (
    ArbitrationConfig,
    ArbitrationStrategyType,
    CalibratedHypothesisOutput,
    CalibratorConfig,
    CalibratorType,
    ClassificationResult,
    ConflictConfig,
    ConflictPolicy,
    ConflictReport,
    Decision,
    DecisionStatus,
    EarlyExitConfig,
    EarlyExitInfo,
    ExecutionConfig,
    ExecutionMode,
    ExecutionTrace,
    FeatureEvent,
    FeaturesConfig,
    GateConfig,
    HypothesisOutput,
    HypothesisSpecConfig,
    HypothesisStatus,
    HypothesisTier,
    IngestionConfig,
    LabelSpace,
    LOBHeatmapFeatureConfig,
    NormalizedImage,
    PipelineConfig,
    QualityConfig,
    QualityReport,
    RawImagePayload,
    ROIConfig,
    SampleMetadata,
    TelemetryConfig,
)


class TestLabelSpace:
    def test_valid_label_space_lookup_and_uniform(self) -> None:
        space = LabelSpace(classes=("Up", "Flat", "Down"), unknown_label="Unknown")
        assert space.size == 3
        assert space.index_of("Up") == 0
        assert space.index_of("Flat") == 1
        assert space.index_of("Down") == 2
        assert space.contains("Up") is True
        assert space.contains("Unknown") is False
        assert space.contains("Sideways") is False

        uniform = space.uniform_distribution()
        assert list(uniform.keys()) == ["Up", "Flat", "Down"]
        assert uniform["Up"] == pytest.approx(1.0 / 3.0)
        assert uniform["Flat"] == pytest.approx(1.0 / 3.0)
        assert uniform["Down"] == pytest.approx(1.0 / 3.0)
        space.validate_distribution(uniform)

    def test_label_space_is_immutable(self) -> None:
        space = LabelSpace()
        with pytest.raises(FrozenInstanceError):
            space.unknown_label = "Other"  # type: ignore[misc]

    def test_label_space_index_of_missing_raises(self) -> None:
        space = LabelSpace()
        with pytest.raises(ValueError, match="Unknown class label"):
            space.index_of("Sideways")

    @pytest.mark.parametrize(
        ("classes", "unknown_label"),
        [
            ((), "Unknown"),
            (("Up", "Up", "Down"), "Unknown"),
            (("Up", "Flat", "Down"), "Flat"),
        ],
    )
    def test_invalid_label_space_rejected(
        self, classes: tuple[str, ...], unknown_label: str
    ) -> None:
        with pytest.raises(ValueError):
            LabelSpace(classes=classes, unknown_label=unknown_label)

    def test_normalize_scores_sum_normalizes_non_negative(self) -> None:
        space = LabelSpace()
        probs = space.normalize_scores({"Up": 3.0, "Flat": 1.0, "Down": 0.0})
        assert probs == pytest.approx({"Up": 0.75, "Flat": 0.25, "Down": 0.0})
        space.validate_distribution(probs)

    def test_normalize_scores_softmax_for_signed_logits(self) -> None:
        space = LabelSpace()
        probs = space.normalize_scores({"Up": 2.0, "Flat": 0.0, "Down": -1.0})
        assert all(v > 0.0 for v in probs.values())
        assert sum(probs.values()) == pytest.approx(1.0)
        assert probs["Up"] > probs["Flat"] > probs["Down"]
        space.validate_distribution(probs)

    def test_normalize_scores_softmax_is_numerically_stable(self) -> None:
        space = LabelSpace()
        probs = space.normalize_scores({"Up": 1000.0, "Flat": 999.0, "Down": -1000.0})
        assert all(np.isfinite(v) for v in probs.values())
        assert sum(probs.values()) == pytest.approx(1.0)
        assert probs["Up"] > probs["Flat"] > probs["Down"]

    def test_normalize_scores_all_zeros_falls_back_to_uniform_softmax(self) -> None:
        space = LabelSpace()
        probs = space.normalize_scores({"Up": 0.0, "Flat": 0.0, "Down": 0.0})
        assert probs == pytest.approx({"Up": 1.0 / 3.0, "Flat": 1.0 / 3.0, "Down": 1.0 / 3.0})
        space.validate_distribution(probs)

    @pytest.mark.parametrize(
        "raw_scores",
        [
            {"Up": 1.0, "Flat": 2.0},
            {"Up": 1.0, "Flat": 2.0, "Down": 0.5, "Extra": 0.1},
            {"Up": float("nan"), "Flat": 1.0, "Down": 1.0},
            {"Up": float("inf"), "Flat": 1.0, "Down": 1.0},
            {"Up": float("-inf"), "Flat": 1.0, "Down": 1.0},
        ],
    )
    def test_normalize_scores_rejects_invalid_keys_or_non_finite(
        self, raw_scores: dict[str, float]
    ) -> None:
        space = LabelSpace()
        with pytest.raises(ValueError):
            space.normalize_scores(raw_scores)

    @pytest.mark.parametrize(
        "probs",
        [
            {"Up": 0.5, "Flat": 0.5},
            {"Up": 0.5, "Flat": 0.5, "Down": 0.0, "Extra": 0.0},
            {"Up": 0.6, "Flat": 0.5, "Down": -0.1},
            {"Up": float("nan"), "Flat": 0.5, "Down": 0.5},
            {"Up": float("inf"), "Flat": 0.0, "Down": 0.0},
            {"Up": 0.4, "Flat": 0.4, "Down": 0.1},
        ],
    )
    def test_validate_distribution_rejects_invalid(self, probs: dict[str, float]) -> None:
        space = LabelSpace()
        with pytest.raises(ValueError):
            space.validate_distribution(probs)

    def test_validate_distribution_respects_tolerance(self) -> None:
        space = LabelSpace()
        probs = {"Up": 0.5, "Flat": 0.5, "Down": 5e-6}
        space.validate_distribution(probs, tol=1e-5)
        with pytest.raises(ValueError):
            space.validate_distribution(probs, tol=1e-6)


class TestEnumsAndModels:
    def test_enum_values_and_tier_ordering(self) -> None:
        assert ExecutionMode.CASCADE.value == "cascade"
        assert ExecutionMode.FULL_EVAL.value == "full_eval"

        assert HypothesisTier.TIER_0_CACHE < HypothesisTier.TIER_1_HEURISTIC
        assert HypothesisTier.TIER_1_HEURISTIC < HypothesisTier.TIER_2_EMBEDDING_ML
        assert HypothesisTier.TIER_2_EMBEDDING_ML < HypothesisTier.TIER_3_DEEP_CV
        assert HypothesisTier.TIER_3_DEEP_CV < HypothesisTier.TIER_4_EXTERNAL

        assert HypothesisStatus.OK.value == "ok"
        assert HypothesisStatus.ABSTAIN.value == "abstain"
        assert HypothesisStatus.SKIPPED.value == "skipped"
        assert HypothesisStatus.ERROR.value == "error"
        assert HypothesisStatus.TIMEOUT.value == "timeout"

        assert DecisionStatus.DECIDED.value == "decided"
        assert DecisionStatus.ABSTAINED.value == "abstained"
        assert DecisionStatus.REJECTED_QUALITY.value == "rejected_quality"
        assert DecisionStatus.ERROR.value == "error"

        assert ConflictPolicy.ABSTAIN.value == "abstain"
        assert ConflictPolicy.FALLBACK_WEIGHTED.value == "fallback_weighted"
        assert ConflictPolicy.PREFER_HIGHEST_TIER.value == "prefer_highest_tier"

        assert ArbitrationStrategyType.WEIGHTED_VOTING.value == "weighted_voting"
        assert ArbitrationStrategyType.PRIORITY_CASCADE.value == "priority_cascade"
        assert ArbitrationStrategyType.CONSENSUS.value == "consensus"

        assert CalibratorType.IDENTITY.value == "identity"
        assert CalibratorType.TEMPERATURE.value == "temperature"
        assert CalibratorType.SHRINKAGE.value == "shrinkage"

    def test_raw_image_payload_accepts_exactly_one_source(self) -> None:
        arr = np.zeros((16, 16, 3), dtype=np.uint8)
        meta = SampleMetadata(
            sample_id="s1",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            symbol="BTCUSDT",
            timeframe="1s",
            source="test",
            extra={"k": "v"},
        )
        assert RawImagePayload(image_path="a.png", metadata=meta).image_path == "a.png"
        assert RawImagePayload(image_path=Path("a.png")).image_path == Path("a.png")
        assert RawImagePayload(image_bytes=b"abc").image_bytes == b"abc"
        assert RawImagePayload(pil_image=object()).pil_image is not None
        assert RawImagePayload(array=arr).array is arr

        with pytest.raises(ValueError, match="exactly one"):
            RawImagePayload()

        with pytest.raises(ValueError, match="exactly one"):
            RawImagePayload(image_path="a.png", image_bytes=b"abc")

        with pytest.raises(ValueError, match="exactly one"):
            RawImagePayload(pil_image=object(), array=arr)

    def test_normalized_image_is_readonly_and_validates_shape_dtype(self) -> None:
        source = np.zeros((128, 128, 3), dtype=np.uint8)
        source[10, 20, 0] = 200
        img = NormalizedImage(
            rgb=source,
            original_size=(128, 128),
            cropped_size=(128, 128),
            roi_applied=False,
            content_hash="abc",
            phash="0000000000000000",
            quality_report=QualityReport(passed=True),
        )
        assert img.rgb.dtype == np.uint8
        assert img.rgb.shape == (128, 128, 3)
        assert img.rgb.flags.writeable is False

        # Mutating the original buffer must not alter NormalizedImage.rgb.
        source[10, 20, 0] = 0
        assert img.rgb[10, 20, 0] == 200

        with pytest.raises(ValueError):
            img.rgb[0, 0, 0] = 1

        with pytest.raises(ValueError):
            NormalizedImage(
                rgb=np.zeros((128, 128), dtype=np.uint8),
                original_size=(128, 128),
                cropped_size=(128, 128),
                roi_applied=False,
                content_hash="a",
                phash="b",
                quality_report=QualityReport(passed=True),
            )

        with pytest.raises(ValueError):
            NormalizedImage(
                rgb=np.zeros((128, 128, 3), dtype=np.float32),
                original_size=(128, 128),
                cropped_size=(128, 128),
                roi_applied=False,
                content_hash="a",
                phash="b",
                quality_report=QualityReport(passed=True),
            )

    def test_normalized_image_tick_grid_preserves_channels_and_memoizes(self) -> None:
        rng = np.random.default_rng(7)
        grid = np.zeros((128, 64, 3), dtype=np.uint8)
        grid[:, :, 0] = rng.integers(0, 256, size=(128, 64), dtype=np.uint8)
        grid[:, :, 1] = rng.integers(0, 256, size=(128, 64), dtype=np.uint8)
        rgb = np.repeat(grid, 2, axis=1)

        img = NormalizedImage(
            rgb=rgb,
            original_size=(128, 128),
            cropped_size=(128, 128),
            roi_applied=False,
            content_hash="hash",
            phash="0" * 16,
            quality_report=QualityReport(passed=True),
        )
        tick_grid_1 = img.get_tick_grid(horizontal_stride=2)
        tick_grid_2 = img.get_tick_grid(horizontal_stride=2)
        assert tick_grid_1 is tick_grid_2
        assert tick_grid_1.shape == (128, 64, 3)
        assert tick_grid_1.flags.writeable is False
        assert np.array_equal(tick_grid_1, grid)

        with pytest.raises(ValueError):
            img.get_tick_grid(horizontal_stride=0)

    def test_normalized_image_resized_views_are_memoized(self) -> None:
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb[:64, :, 0] = 255
        img = NormalizedImage(
            rgb=rgb,
            original_size=(128, 128),
            cropped_size=(128, 128),
            roi_applied=False,
            content_hash="hash",
            phash="0" * 16,
            quality_report=QualityReport(passed=True),
        )
        resized_1 = img.get_resized(64, 64, resampling="nearest")
        resized_2 = img.get_resized(64, 64, resampling="nearest")
        assert resized_1 is resized_2
        assert resized_1.shape == (64, 64, 3)
        assert resized_1.dtype == np.uint8
        assert resized_1.flags.writeable is False

        for mode in ("bilinear", "bicubic", "lanczos"):
            other = img.get_resized(32, 48, resampling=mode)
            assert other.shape == (48, 32, 3)
            assert other.flags.writeable is False

        with pytest.raises(ValueError, match="Unsupported resampling"):
            img.get_resized(32, 32, resampling="box")

        with pytest.raises(ValueError):
            img.get_resized(0, 32)

    def test_decision_is_abstained_property_and_trace_models(self) -> None:
        decided = Decision(
            label="Up",
            confidence=0.8,
            probabilities={"Up": 0.8, "Flat": 0.1, "Down": 0.1},
            status=DecisionStatus.DECIDED,
        )
        assert decided.is_abstained is False

        for status in (
            DecisionStatus.ABSTAINED,
            DecisionStatus.REJECTED_QUALITY,
            DecisionStatus.ERROR,
        ):
            d = Decision(
                label="Unknown",
                confidence=0.0,
                probabilities={"Up": 1 / 3, "Flat": 1 / 3, "Down": 1 / 3},
                status=status,
            )
            assert d.is_abstained is True

        event = FeatureEvent(name="lob_heatmap", version="1.0", cache_hit=False, latency_ms=1.2)
        h_out = HypothesisOutput(
            name="obi",
            version="1.0",
            tier=HypothesisTier.TIER_1_HEURISTIC,
            status=HypothesisStatus.OK,
            raw_scores={"Up": 0.7, "Flat": 0.2, "Down": 0.1},
            confidence=0.7,
        )
        cal_out = CalibratedHypothesisOutput(
            output=h_out,
            probabilities={"Up": 0.7, "Flat": 0.2, "Down": 0.1},
            top_label="Up",
            top_confidence=0.7,
        )
        conflict = ConflictReport(
            has_conflict=False,
            disagreement_ratio=0.0,
            js_divergence=0.0,
            top1_top2_margin=0.5,
        )
        trace = ExecutionTrace(
            sample_id="s1",
            pipeline_version="0.1.0",
            config_hash="0" * 64,
            mode=ExecutionMode.CASCADE,
            feature_events=[event],
            hypothesis_outputs=[h_out],
            calibrated_outputs=[cal_out],
            early_exit=EarlyExitInfo(triggered=False),
        )
        result = ClassificationResult(decision=decided, trace=trace)
        assert result.decision.conflict is None
        assert conflict.has_conflict is False
        assert result.trace.feature_events[0].name == "lob_heatmap"
        assert result.trace.calibrated_outputs[0].top_label == "Up"


class TestConfig:
    def test_default_pipeline_config_and_deterministic_hash(self) -> None:
        cfg1 = PipelineConfig()
        cfg2 = PipelineConfig()

        h1 = cfg1.config_hash()
        h2 = cfg2.config_hash()
        assert len(h1) == 64
        assert h1 == h2

        space = cfg1.to_label_space()
        assert space.classes == ("Up", "Flat", "Down")
        assert space.unknown_label == "Unknown"

    def test_changed_threshold_alters_config_hash(self) -> None:
        cfg1 = PipelineConfig()
        cfg2 = cfg1.model_copy(
            update={
                "arbitration": cfg1.arbitration.model_copy(
                    update={
                        "gate": cfg1.arbitration.gate.model_copy(update={"min_confidence": 0.6})
                    }
                )
            }
        )
        assert cfg1.config_hash() != cfg2.config_hash()

    def test_from_yaml_loads_pipeline_config(self, tmp_path: Path) -> None:
        yaml_path = tmp_path / "pipeline.yaml"
        payload = {
            "pipeline_version": "0.2.0",
            "classes": ["Up", "Flat", "Down"],
            "unknown_label": "Unknown",
            "execution": {"mode": "full_eval"},
            "hypotheses": [
                {
                    "name": "example",
                    "key": "example_hypothesis",
                    "weight": 1.5,
                    "calibrator": {"type": "temperature", "temperature": 1.2},
                }
            ],
            "telemetry": {"sink": "none"},
        }
        yaml_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

        cfg = PipelineConfig.from_yaml(yaml_path)
        assert cfg.pipeline_version == "0.2.0"
        assert cfg.execution.mode == ExecutionMode.FULL_EVAL
        assert cfg.hypotheses[0].weight == 1.5
        assert cfg.hypotheses[0].calibrator.type == CalibratorType.TEMPERATURE
        assert cfg.telemetry.sink == "none"

    def test_from_yaml_rejects_non_mapping(self, tmp_path: Path) -> None:
        yaml_path = tmp_path / "bad.yaml"
        yaml_path.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="mapping"):
            PipelineConfig.from_yaml(yaml_path)

    def test_validation_errors_for_invalid_bounds_and_channels(self) -> None:
        with pytest.raises(ValidationError):
            GateConfig(min_confidence=1.5)
        with pytest.raises(ValidationError):
            GateConfig(min_margin=-0.1)
        with pytest.raises(ValidationError):
            LOBHeatmapFeatureConfig(ask_channel=3)
        with pytest.raises(ValidationError):
            LOBHeatmapFeatureConfig(ask_channel=0, bid_channel=0)
        with pytest.raises(ValidationError):
            CalibratorConfig(temperature=0.0)
        with pytest.raises(ValidationError):
            CalibratorConfig(alpha=1.5)
        with pytest.raises(ValidationError):
            ROIConfig(left=0.5, top=0.0, right=0.5, bottom=1.0)
        with pytest.raises(ValidationError):
            ROIConfig(left=-0.1, top=0.0, right=0.5, bottom=1.0, relative=True)
        with pytest.raises(ValidationError):
            QualityConfig(min_occupied_ratio=0.8, max_occupied_ratio=0.2)
        with pytest.raises(ValidationError):
            PipelineConfig(classes=("Up", "Up"), unknown_label="Unknown")
        with pytest.raises(ValidationError):
            PipelineConfig(classes=("Up", "Unknown"), unknown_label="Unknown")
        with pytest.raises(ValidationError):
            TelemetryConfig(sink="stdout")  # type: ignore[arg-type]

    def test_all_config_models_construct_and_forbid_extra(self) -> None:
        cfg = PipelineConfig(
            ingestion=IngestionConfig(
                roi=ROIConfig(left=0, top=0, right=64, bottom=64, relative=False)
            ),
            features=FeaturesConfig(),
            hypotheses=[HypothesisSpecConfig(name="h1", key="k1")],
            execution=ExecutionConfig(early_exit=EarlyExitConfig()),
            arbitration=ArbitrationConfig(conflict=ConflictConfig(), gate=GateConfig()),
            telemetry=TelemetryConfig(),
        )
        assert cfg.ingestion.roi is not None
        assert cfg.ingestion.roi.relative is False

        with pytest.raises(ValidationError):
            GateConfig(unknown_field=123)  # type: ignore[call-arg]

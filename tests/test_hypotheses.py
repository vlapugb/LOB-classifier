"""Unit tests for the tiered hypotheses framework."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import numpy as np
import pytest

from lob_classifier.arbitration import (
    ArbitrationStage,
    TemperatureCalibrator,
)
from lob_classifier.domain import (
    ArbitrationConfig,
    ConflictConfig,
    EarlyExitConfig,
    ExecutionConfig,
    ExecutionMode,
    HypothesisOutput,
    HypothesisSpecConfig,
    HypothesisStatus,
    HypothesisTier,
    LabelSpace,
    NormalizedImage,
    QualityReport,
    SampleMetadata,
)
from lob_classifier.features import (
    DuplicateCache,
    FeatureContext,
    FeatureRegistry,
    LOBHeatmapExtractor,
    PatchHistogramEmbeddingBackend,
    SimilarityIndex,
    VisionEmbeddingExtractor,
)
from lob_classifier.hypotheses import (
    BaseHypothesis,
    EarlyExitPolicy,
    HypothesisRegistry,
    StageExecutor,
    abstain_output,
    default_registry,
    ok_output,
    register_hypothesis,
)


def _make_normalized_image(
    rgb: np.ndarray,
    *,
    content_hash: str = "abc123",
    phash: str = "0000000000000000",
    timestamp: datetime | None = None,
    symbol: str | None = "BTCUSDT",
) -> NormalizedImage:
    h, w, _ = rgb.shape
    return NormalizedImage(
        rgb=rgb,
        original_size=(w, h),
        cropped_size=(w, h),
        roi_applied=False,
        content_hash=content_hash,
        phash=phash,
        quality_report=QualityReport(passed=True),
        metadata=SampleMetadata(sample_id="s1", timestamp=timestamp, symbol=symbol),
    )


def _make_feature_registry() -> FeatureRegistry:
    registry = FeatureRegistry()
    registry.register(LOBHeatmapExtractor())
    registry.register(VisionEmbeddingExtractor(PatchHistogramEmbeddingBackend()))
    return registry


def _make_ctx(
    rgb: np.ndarray,
    *,
    content_hash: str = "abc123",
    phash: str = "0000000000000000",
    timestamp: datetime | None = None,
    symbol: str | None = "BTCUSDT",
    duplicate_cache: DuplicateCache | None = None,
    similarity_index: SimilarityIndex | None = None,
    allow_cache_lookup: bool = True,
    causal_embargo_seconds: float = 30.0,
) -> FeatureContext:
    img = _make_normalized_image(
        rgb,
        content_hash=content_hash,
        phash=phash,
        timestamp=timestamp,
        symbol=symbol,
    )
    return FeatureContext(
        image=img,
        registry=_make_feature_registry(),
        duplicate_cache=duplicate_cache,
        similarity_index=similarity_index,
        allow_cache_lookup=allow_cache_lookup,
        causal_embargo_seconds=causal_embargo_seconds,
    )


class _FixedHypothesis(BaseHypothesis):
    name = "fixed"
    version = "1.0.0"
    tier = HypothesisTier.TIER_1_HEURISTIC

    def __init__(
        self,
        name: str | None = None,
        tier: HypothesisTier = HypothesisTier.TIER_1_HEURISTIC,
        scores: dict[str, float] | None = None,
        confidence: float = 0.9,
        sleep_s: float = 0.0,
        raise_exc: Exception | None = None,
        abstain: bool = False,
        **params: Any,
    ) -> None:
        super().__init__(name=name, **params)
        self.tier = tier
        self._scores = scores or {"Up": 0.9, "Flat": 0.05, "Down": 0.05}
        self._confidence = confidence
        self._sleep_s = sleep_s
        self._raise_exc = raise_exc
        self._abstain = abstain
        self.call_count = 0

    def predict(self, ctx: FeatureContext, label_space: LabelSpace) -> HypothesisOutput:
        self.call_count += 1
        if self._sleep_s > 0.0:
            time.sleep(self._sleep_s)
        if self._raise_exc is not None:
            raise self._raise_exc
        if self._abstain:
            return abstain_output(self, reason="forced abstain")
        return ok_output(self, self._scores, self._confidence, reason="fixed ok")


# ---------------------------------------------------------------------------
# Base & Registry
# ---------------------------------------------------------------------------


def test_default_registry_contains_brightness_entropy() -> None:
    assert default_registry.keys() == ("brightness_entropy",)


def test_base_helpers_ok_and_abstain() -> None:
    hyp = _FixedHypothesis(name="custom_name", alpha=0.5)
    assert hyp.name == "custom_name"
    assert hyp.params == {"alpha": 0.5}

    ok = ok_output(
        hyp,
        raw_scores={"Up": 0.8, "Flat": 0.1, "Down": 0.1},
        confidence=0.8,
        signals={"sig": 1.2},
        reason="clear up",
        latency_ms=1.5,
    )
    assert ok.status == HypothesisStatus.OK
    assert ok.name == "custom_name"
    assert ok.tier == HypothesisTier.TIER_1_HEURISTIC
    assert ok.confidence == pytest.approx(0.8)
    assert ok.signals == {"sig": 1.2}
    assert ok.latency_ms == pytest.approx(1.5)

    ab = abstain_output(hyp, reason="no signal", signals={"s": 0.0})
    assert ab.status == HypothesisStatus.ABSTAIN
    assert ab.raw_scores == {}
    assert ab.confidence == 0.0
    assert ab.reason == "no signal"


def test_registry_register_custom_h4_and_create() -> None:
    registry = HypothesisRegistry()

    @registry.decorator("custom_h4")
    class CustomH4(BaseHypothesis):
        name = "default_h4"
        tier = HypothesisTier.TIER_4_EXTERNAL

        def predict(self, ctx: FeatureContext, label_space: LabelSpace) -> HypothesisOutput:
            return ok_output(self, {"Up": 1.0, "Flat": 0.0, "Down": 0.0}, 1.0)

    spec = HypothesisSpecConfig(
        name="my_h4",
        key="custom_h4",
        weight=2.5,
        params={"threshold": 0.42},
    )
    instance = registry.create(spec)
    assert isinstance(instance, CustomH4)
    assert instance.name == "my_h4"
    assert instance.tier == HypothesisTier.TIER_4_EXTERNAL
    assert instance.params == {"threshold": 0.42}


def test_global_register_hypothesis_decorator_rejects_duplicate() -> None:
    key = "test_unique_custom_h4_xyz"
    try:

        @register_hypothesis(key)
        class First(BaseHypothesis):
            def predict(self, ctx: FeatureContext, label_space: LabelSpace) -> HypothesisOutput:
                return abstain_output(self, "noop")

        assert default_registry.contains(key)

        with pytest.raises(ValueError, match="already registered"):

            @register_hypothesis(key)
            class Second(BaseHypothesis):
                def predict(
                    self,
                    ctx: FeatureContext,
                    label_space: LabelSpace,
                ) -> HypothesisOutput:
                    return abstain_output(self, "noop")
    finally:
        default_registry._classes.pop(key, None)


def test_registry_validation_errors() -> None:
    registry = HypothesisRegistry()
    with pytest.raises(ValueError, match="BaseHypothesis"):
        registry.register("bad", dict)  # type: ignore[arg-type]

    with pytest.raises(KeyError):
        registry.get("nonexistent_key")

    registry.register("dup", _FixedHypothesis)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("dup", _FixedHypothesis)


# ---------------------------------------------------------------------------
# EarlyExitPolicy & StageExecutor
# ---------------------------------------------------------------------------


def test_early_exit_policy_checks_conditions() -> None:
    ls = LabelSpace()
    high_up = HypothesisOutput(
        name="h1",
        version="1.0.0",
        tier=HypothesisTier.TIER_1_HEURISTIC,
        status=HypothesisStatus.OK,
        raw_scores={"Up": 0.92, "Flat": 0.05, "Down": 0.03},
        confidence=0.92,
    )
    high_down = HypothesisOutput(
        name="h2",
        version="1.0.0",
        tier=HypothesisTier.TIER_1_HEURISTIC,
        status=HypothesisStatus.OK,
        raw_scores={"Up": 0.03, "Flat": 0.05, "Down": 0.92},
        confidence=0.92,
    )

    disabled = EarlyExitPolicy(EarlyExitConfig(enabled=False))
    assert not disabled.should_exit(1, [high_up], ls).triggered

    min_tier = EarlyExitPolicy(EarlyExitConfig(enabled=True, min_tier=2))
    assert not min_tier.should_exit(1, [high_up], ls).triggered

    min_active = EarlyExitPolicy(EarlyExitConfig(enabled=True, min_active_hypotheses=2))
    assert not min_active.should_exit(1, [high_up], ls).triggered

    ok_policy = EarlyExitPolicy(
        EarlyExitConfig(enabled=True, min_tier=1, min_confidence=0.85, min_margin=0.40)
    )
    info = ok_policy.should_exit(1, [high_up], ls)
    assert info.triggered
    assert info.after_tier == 1

    blocked = EarlyExitPolicy(
        EarlyExitConfig(
            enabled=True,
            min_tier=1,
            min_confidence=0.3,
            min_margin=0.0,
            block_on_conflict=True,
        )
    )
    assert not blocked.should_exit(1, [high_up, high_down], ls).triggered

    unblocked = EarlyExitPolicy(
        EarlyExitConfig(
            enabled=True,
            min_tier=1,
            min_confidence=0.3,
            min_margin=0.0,
            block_on_conflict=False,
        )
    )
    assert unblocked.should_exit(1, [high_up, high_down], ls).triggered


def test_early_exit_policy_uses_arbitration_stage_calibration() -> None:
    ls = LabelSpace()
    stage = ArbitrationStage(
        ArbitrationConfig(conflict=ConflictConfig()),
        calibrators={"h1": TemperatureCalibrator(temperature=10.0)},
        weights={"h1": 1.0},
    )
    policy = EarlyExitPolicy(
        EarlyExitConfig(enabled=True, min_tier=1, min_confidence=0.85, min_margin=0.40),
        arbitration_stage=stage,
    )
    sharp = HypothesisOutput(
        name="h1",
        version="1.0.0",
        tier=HypothesisTier.TIER_1_HEURISTIC,
        status=HypothesisStatus.OK,
        raw_scores={"Up": 0.95, "Flat": 0.03, "Down": 0.02},
        confidence=0.95,
    )
    # High temperature softens probabilities below early-exit threshold.
    assert not policy.should_exit(1, [sharp], ls).triggered


def test_stage_executor_cascade_skips_higher_tiers(sample_lob_rgb: np.ndarray) -> None:
    ctx = _make_ctx(sample_lob_rgb)
    ls = LabelSpace()

    t1 = _FixedHypothesis(
        name="h1",
        tier=HypothesisTier.TIER_1_HEURISTIC,
        scores={"Up": 0.94, "Flat": 0.04, "Down": 0.02},
        confidence=0.94,
    )
    t2 = _FixedHypothesis(name="h2", tier=HypothesisTier.TIER_2_EMBEDDING_ML)
    t3 = _FixedHypothesis(name="h3", tier=HypothesisTier.TIER_3_DEEP_CV)

    exec_cfg = ExecutionConfig(
        mode=ExecutionMode.CASCADE,
        early_exit=EarlyExitConfig(
            enabled=True,
            min_tier=1,
            min_active_hypotheses=1,
            min_confidence=0.85,
            min_margin=0.40,
            block_on_conflict=True,
        ),
    )
    executor = StageExecutor([t3, t1, t2], execution_config=exec_cfg)
    outputs, early_exit = executor.execute(ctx, ls)

    assert early_exit.triggered
    assert early_exit.after_tier == 1
    assert t1.call_count == 1
    assert t2.call_count == 0
    assert t3.call_count == 0

    by_name = {o.name: o for o in outputs}
    assert by_name["h1"].status == HypothesisStatus.OK
    assert by_name["h2"].status == HypothesisStatus.SKIPPED
    assert by_name["h2"].reason == "early_exit_after_tier_1"
    assert by_name["h3"].status == HypothesisStatus.SKIPPED
    assert by_name["h3"].reason == "early_exit_after_tier_1"


def test_stage_executor_full_eval_runs_all_tiers(sample_lob_rgb: np.ndarray) -> None:
    ctx = _make_ctx(sample_lob_rgb)
    ls = LabelSpace()

    t0 = _FixedHypothesis(name="h0", tier=HypothesisTier.TIER_0_CACHE)
    t1 = _FixedHypothesis(
        name="h1",
        tier=HypothesisTier.TIER_1_HEURISTIC,
        scores={"Up": 0.96, "Flat": 0.02, "Down": 0.02},
        confidence=0.96,
    )
    t2 = _FixedHypothesis(name="h2", tier=HypothesisTier.TIER_2_EMBEDDING_ML)
    t3 = _FixedHypothesis(name="h3", tier=HypothesisTier.TIER_3_DEEP_CV)

    exec_cfg = ExecutionConfig(
        mode=ExecutionMode.FULL_EVAL,
        parallel_within_tier=True,
        early_exit=EarlyExitConfig(enabled=True, min_tier=0, min_confidence=0.5),
    )
    executor = StageExecutor([t0, t1, t2, t3], execution_config=exec_cfg)
    outputs, early_exit = executor.execute(ctx, ls)

    assert not early_exit.triggered
    assert all(h.call_count == 1 for h in (t0, t1, t2, t3))
    assert all(o.status == HypothesisStatus.OK for o in outputs)


def test_stage_executor_isolates_errors_and_timeouts(sample_lob_rgb: np.ndarray) -> None:
    ctx = _make_ctx(sample_lob_rgb)
    ls = LabelSpace()

    failing = _FixedHypothesis(name="boom", raise_exc=RuntimeError("kaboom"))
    slow = _FixedHypothesis(name="slow", sleep_s=1.0)
    healthy = _FixedHypothesis(name="ok_hyp")

    exec_cfg = ExecutionConfig(mode=ExecutionMode.FULL_EVAL)
    executor = StageExecutor(
        [failing, slow, healthy],
        execution_config=exec_cfg,
        timeouts_ms={"slow": 50.0, "boom": 500.0, "ok_hyp": 500.0},
    )

    t0 = time.perf_counter()
    outputs, _ = executor.execute(ctx, ls)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.7
    by_name = {o.name: o for o in outputs}
    assert by_name["boom"].status == HypothesisStatus.ERROR
    assert by_name["boom"].error is not None
    assert "RuntimeError: kaboom" in by_name["boom"].error
    assert by_name["slow"].status == HypothesisStatus.TIMEOUT
    assert by_name["ok_hyp"].status == HypothesisStatus.OK

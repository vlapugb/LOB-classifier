"""Tests for LiquidityWallHypothesis, CC wall features, and statistical checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lob_classifier import (
    HypothesisStatus,
    HypothesisTier,
    LabelSpace,
    LOBClassifierPipeline,
    NormalizedImage,
    QualityReport,
    RawImagePayload,
    SampleMetadata,
)
from lob_classifier.evaluation import (
    DatasetSample,
    LiquidityWallValidationReport,
    TargetInfo,
    verify_liquidity_wall_hypothesis,
)
from lob_classifier.features import FeatureContext, FeatureRegistry, LOBHeatmapExtractor
from lob_classifier.hypotheses import LiquidityWallHypothesis

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default_pipeline.yaml"


def _make_normalized_image(rgb: np.ndarray) -> NormalizedImage:
    h, w, _ = rgb.shape
    return NormalizedImage(
        rgb=rgb,
        original_size=(w, h),
        cropped_size=(w, h),
        roi_applied=False,
        content_hash="abc123",
        phash="0000000000000000",
        quality_report=QualityReport(passed=True),
        metadata=SampleMetadata(sample_id="s1", symbol="BTCUSDT"),
    )


def _make_ctx(rgb: np.ndarray) -> FeatureContext:
    reg = FeatureRegistry()
    reg.register(LOBHeatmapExtractor())
    return FeatureContext(image=_make_normalized_image(rgb), registry=reg)


def _build_wall_heatmap(*, ask_wall: bool, bid_wall: bool) -> np.ndarray:
    grid = np.zeros((128, 64, 3), dtype=np.uint8)
    grid[54:64, :, 0] = 120
    grid[65:75, :, 1] = 120
    if ask_wall:
        grid[56:58, 10:46, 0] = 240
    if bid_wall:
        grid[70:72, 10:46, 1] = 240
    return np.repeat(grid, 2, axis=1)


def test_horizontal_wall_cc_detection_and_aspect_filter() -> None:
    grid = np.zeros((128, 64, 3), dtype=np.uint8)
    grid[70:72, 10:42, 1] = 235
    grid[50:52, 10:50, 0] = 180
    img = _make_normalized_image(np.repeat(grid, 2, axis=1))
    feats = LOBHeatmapExtractor().compute(img, FeatureContext(img, FeatureRegistry()))
    assert feats["has_bid_wall"] is True
    assert feats["bid_cc_max_width"] == pytest.approx(32.0)
    assert feats["bid_cc_max_area"] == pytest.approx(64.0)
    assert feats["has_ask_wall"] is False

    grid_v = np.zeros((128, 64, 3), dtype=np.uint8)
    grid_v[60:80, 20:24, 1] = 240
    img_v = _make_normalized_image(np.repeat(grid_v, 2, axis=1))
    feats_v = LOBHeatmapExtractor().compute(img_v, FeatureContext(img_v, FeatureRegistry()))
    assert feats_v["has_bid_wall"] is False
    assert feats_v["bid_cc_max_width"] == pytest.approx(0.0)


def test_liquidity_wall_support_resistance_spoofing_and_abstain() -> None:
    ls = LabelSpace()
    hyp = LiquidityWallHypothesis()
    assert hyp.tier == HypothesisTier.TIER_1_HEURISTIC
    assert hyp.required_features == ("lob_heatmap",)

    out_bid = hyp.predict(_make_ctx(_build_wall_heatmap(ask_wall=False, bid_wall=True)), ls)
    assert out_bid.status == HypothesisStatus.OK
    assert out_bid.raw_scores["Down"] < out_bid.raw_scores["Flat"]
    assert out_bid.raw_scores["Down"] < out_bid.raw_scores["Up"]

    out_ask = hyp.predict(_make_ctx(_build_wall_heatmap(ask_wall=True, bid_wall=False)), ls)
    assert out_ask.status == HypothesisStatus.OK
    assert out_ask.raw_scores["Up"] < out_ask.raw_scores["Flat"]
    assert out_ask.raw_scores["Up"] < out_ask.raw_scores["Down"]

    out_both = hyp.predict(_make_ctx(_build_wall_heatmap(ask_wall=True, bid_wall=True)), ls)
    assert max(out_both.raw_scores, key=out_both.raw_scores.get) == "Flat"  # type: ignore[arg-type]

    out_none = hyp.predict(_make_ctx(_build_wall_heatmap(ask_wall=False, bid_wall=False)), ls)
    assert out_none.status == HypothesisStatus.ABSTAIN

    spoof = LiquidityWallHypothesis(polarity=-1.0)
    assert (
        spoof.predict(_make_ctx(_build_wall_heatmap(ask_wall=False, bid_wall=True)), ls).raw_scores[
            "Down"
        ]
        > spoof.predict(
            _make_ctx(_build_wall_heatmap(ask_wall=False, bid_wall=True)), ls
        ).raw_scores["Up"]
    )


def test_liquidity_wall_fit_and_weight_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    ls = LabelSpace()
    n = 40
    x_up = np.column_stack(
        [
            rng.normal(2.0, 1.0, n),
            rng.normal(5.0, 2.0, n),
            np.zeros(n),
            rng.normal(40.0, 4.0, n),
            rng.normal(90.0, 10.0, n),
            np.ones(n),
        ]
    )
    x_flat = np.column_stack(
        [
            rng.normal(38.0, 4.0, n),
            rng.normal(85.0, 10.0, n),
            np.ones(n),
            rng.normal(38.0, 4.0, n),
            rng.normal(85.0, 10.0, n),
            np.ones(n),
        ]
    )
    x_down = np.column_stack(
        [
            rng.normal(40.0, 4.0, n),
            rng.normal(90.0, 10.0, n),
            np.ones(n),
            rng.normal(2.0, 1.0, n),
            rng.normal(5.0, 2.0, n),
            np.zeros(n),
        ]
    )
    X = np.vstack([x_up, x_flat, x_down])
    y = np.repeat(np.array([0, 1, 2], dtype=np.int64), n)

    hyp = LiquidityWallHypothesis()
    hyp.fit(X, y, ls, lr=0.3, epochs=400, l2_reg=1e-3)
    probs = hyp.predict_proba_matrix(X)
    assert float(np.mean(np.argmax(probs, axis=1) == y)) >= 0.95

    w_path = tmp_path / "liquidity_wall.npz"
    hyp.save_weights(w_path)
    reloaded = LiquidityWallHypothesis(weights_path=w_path)
    assert reloaded.is_fitted
    np.testing.assert_allclose(reloaded.predict_proba_matrix(X), probs, atol=1e-6)


def test_verify_liquidity_wall_hypothesis_end_to_end() -> None:
    pipeline = LOBClassifierPipeline.from_yaml(DEFAULT_YAML)
    samples: list[DatasetSample] = []
    for i in range(12):
        label = "Up" if i < 10 else "Flat"
        samples.append(
            DatasetSample(
                payload=RawImagePayload(
                    array=_build_wall_heatmap(ask_wall=False, bid_wall=True),
                    metadata=SampleMetadata(sample_id=f"bid_{i}"),
                ),
                target=TargetInfo(true_label=label, ret_k40_bps=2.0),
            )
        )
    for i in range(12):
        label = "Down" if i < 10 else "Flat"
        samples.append(
            DatasetSample(
                payload=RawImagePayload(
                    array=_build_wall_heatmap(ask_wall=True, bid_wall=False),
                    metadata=SampleMetadata(sample_id=f"ask_{i}"),
                ),
                target=TargetInfo(true_label=label, ret_k40_bps=-2.0),
            )
        )

    report = verify_liquidity_wall_hypothesis(pipeline, samples)
    assert isinstance(report, LiquidityWallValidationReport)
    assert report.num_samples == 24
    assert report.conditional_checks["Down_given_bid_wall"].observed_direction == (
        "support_resistance"
    )
    assert report.conditional_checks["Up_given_ask_wall"].observed_direction == (
        "support_resistance"
    )
    assert report.overall_confidence > 0.99
    md = report.to_markdown()
    assert "Conf (1-p)" in md
    assert ">99.9999%" not in md

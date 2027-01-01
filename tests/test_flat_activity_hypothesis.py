"""Tests for FlatActivityHypothesis, Sobel/polyline features, and statistical checks."""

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
    FlatActivityValidationReport,
    TargetInfo,
    verify_flat_activity_hypothesis,
)
from lob_classifier.features import FeatureContext, FeatureRegistry, LOBHeatmapExtractor
from lob_classifier.hypotheses import FlatActivityHypothesis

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


def _build_activity_heatmap(*, jagged: bool, shift: int = 14) -> np.ndarray:
    grid = np.zeros((128, 64, 3), dtype=np.uint8)
    for t in range(64):
        if jagged:
            phase = (t // 2) % 2
            mid = 64 + (shift if phase == 0 else -shift)
            ask_val = 230 if phase == 0 else 60
            bid_val = 60 if phase == 0 else 230
        else:
            mid = 64
            ask_val = 140
            bid_val = 140
        grid[mid - 10 : mid, t, 0] = ask_val
        grid[mid + 1 : mid + 11, t, 1] = bid_val
    return np.repeat(grid, 2, axis=1)


def test_constant_and_moving_sobel_polyline_features() -> None:
    ext = LOBHeatmapExtractor()
    calm = _make_normalized_image(_build_activity_heatmap(jagged=False))
    c_feats = ext.compute(calm, FeatureContext(calm, FeatureRegistry()))
    assert c_feats["sobel_x_mean"] == pytest.approx(0.0, abs=1e-7)
    assert c_feats["mid_vertical_range"] == pytest.approx(0.0, abs=1e-7)
    assert c_feats["mid_polyline_length"] == pytest.approx(63.0, abs=1e-6)

    active = _make_normalized_image(_build_activity_heatmap(jagged=True))
    a_feats = ext.compute(active, FeatureContext(active, FeatureRegistry()))
    expected_len = float(
        np.sum(np.sqrt(1.0 + np.diff(a_feats["mid_row"].astype(np.float64)) ** 2))
    )
    assert a_feats["sobel_x_mean"] > 0.0
    assert a_feats["mid_vertical_range"] == pytest.approx(a_feats["price_range_ticks"])
    assert a_feats["mid_polyline_length"] == pytest.approx(expected_len, abs=1e-6)


def test_flat_activity_zero_shot_and_no_directional_bias() -> None:
    ls = LabelSpace()
    hyp = FlatActivityHypothesis()
    assert hyp.tier == HypothesisTier.TIER_1_HEURISTIC
    assert hyp.required_features == ("lob_heatmap",)
    assert not hyp.is_fitted

    out_calm = hyp.predict(_make_ctx(_build_activity_heatmap(jagged=False)), ls)
    assert out_calm.status == HypothesisStatus.OK
    assert out_calm.raw_scores["Flat"] > 0.5
    assert out_calm.raw_scores["Up"] == pytest.approx(out_calm.raw_scores["Down"])

    out_active = hyp.predict(_make_ctx(_build_activity_heatmap(jagged=True)), ls)
    assert out_active.status == HypothesisStatus.OK
    assert out_active.raw_scores["Flat"] < 0.5
    assert out_active.raw_scores["Up"] == pytest.approx(out_active.raw_scores["Down"])

    abstaining = FlatActivityHypothesis(abstain_when_active=True)
    assert abstaining.predict(_make_ctx(_build_activity_heatmap(jagged=True)), ls).status == (
        HypothesisStatus.ABSTAIN
    )


def test_flat_activity_logistic_fit_and_weight_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_half = 60
    x_flat = np.column_stack(
        [
            rng.normal(0.004, 0.001, n_half),
            rng.normal(1.0, 0.4, n_half),
            rng.normal(0.5, 0.2, n_half),
        ]
    )
    x_active = np.column_stack(
        [
            rng.normal(0.030, 0.005, n_half),
            rng.normal(12.0, 2.0, n_half),
            rng.normal(18.0, 3.0, n_half),
        ]
    )
    X = np.vstack([x_flat, x_active]).astype(np.float64)
    y = np.concatenate([np.ones(n_half), np.zeros(n_half)])

    hyp = FlatActivityHypothesis()
    hyp.fit(X, y, lr=0.3, epochs=500, l2_reg=1e-3)
    probs = hyp.predict_flat_proba_matrix(X)
    assert float(np.mean((probs >= 0.5).astype(np.float64) == y)) >= 0.98

    w_path = tmp_path / "flat_activity.npz"
    hyp.save_weights(w_path)
    reloaded = FlatActivityHypothesis(weights_path=w_path)
    assert reloaded.is_fitted
    np.testing.assert_allclose(reloaded.predict_flat_proba_matrix(X), probs, atol=1e-6)


def test_verify_flat_activity_hypothesis_end_to_end() -> None:
    pipeline = LOBClassifierPipeline.from_yaml(DEFAULT_YAML)
    samples: list[DatasetSample] = []
    for i in range(10):
        samples.append(
            DatasetSample(
                payload=RawImagePayload(
                    array=_build_activity_heatmap(jagged=False),
                    metadata=SampleMetadata(sample_id=f"flat_{i}"),
                ),
                target=TargetInfo(true_label="Flat", ret_k40_bps=0.05 * (i % 3)),
            )
        )
    for i in range(10):
        label = "Up" if i % 2 == 0 else "Down"
        ret = (5.0 + i) * (1.0 if label == "Up" else -1.0)
        samples.append(
            DatasetSample(
                payload=RawImagePayload(
                    array=_build_activity_heatmap(jagged=True, shift=6 + (i % 6)),
                    metadata=SampleMetadata(sample_id=f"act_{i}"),
                ),
                target=TargetInfo(true_label=label, ret_k40_bps=ret),
            )
        )

    report = verify_flat_activity_hypothesis(pipeline, samples)
    assert isinstance(report, FlatActivityValidationReport)
    assert report.num_samples == 20
    assert report.mann_whitney_by_feature["sobel_x_mean"].roc_auc_non_flat == pytest.approx(1.0)
    assert report.spearman_abs_ret_by_feature["sobel_x_mean"].rho > 0.7
    assert report.sobel_quartile_chi2.q1_flat_rate == pytest.approx(1.0)
    assert report.sobel_quartile_chi2.q4_flat_rate == pytest.approx(0.0)
    md = report.to_markdown()
    assert "Conf (1-p)" in md
    assert "Overall hypothesis confidence (1 - p)" in md
    assert ">99.9999%" not in md

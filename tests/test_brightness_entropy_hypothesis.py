"""Tests for BrightnessEntropyHypothesis, entropy features, and statistical checks."""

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
    BrightnessEntropyValidationReport,
    DatasetSample,
    TargetInfo,
    verify_brightness_entropy_hypothesis,
)
from lob_classifier.features import FeatureContext, FeatureRegistry, LOBHeatmapExtractor
from lob_classifier.hypotheses import BrightnessEntropyHypothesis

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


def _build_entropy_heatmap(*, ask_uniform: bool, bid_uniform: bool) -> np.ndarray:
    grid = np.zeros((128, 64, 3), dtype=np.uint8)
    vals = np.linspace(25, 255, 64, dtype=np.uint8)
    for t in range(64):
        grid[54:64, t, 0] = vals[t] if ask_uniform else 140
        grid[65:75, t, 1] = vals[t] if bid_uniform else 140
    return np.repeat(grid, 2, axis=1)


def test_nonzero_shannon_entropy_constant_uniform_and_empty() -> None:
    ext = LOBHeatmapExtractor()
    const_img = _make_normalized_image(
        _build_entropy_heatmap(ask_uniform=False, bid_uniform=False)
    )
    const_feats = ext.compute(const_img, FeatureContext(const_img, FeatureRegistry()))
    assert const_feats["entropy_ask"] == pytest.approx(0.0, abs=1e-7)
    assert const_feats["entropy_bid"] == pytest.approx(0.0, abs=1e-7)
    assert const_feats["entropy_combined"] == pytest.approx(0.0, abs=1e-7)
    assert const_feats["entropy_diff_bid_ask"] == pytest.approx(0.0, abs=1e-7)

    uni_img = _make_normalized_image(_build_entropy_heatmap(ask_uniform=False, bid_uniform=True))
    uni_feats = ext.compute(uni_img, FeatureContext(uni_img, FeatureRegistry()))
    assert uni_feats["entropy_bid"] > 4.5
    assert uni_feats["entropy_ask"] == pytest.approx(0.0, abs=1e-7)
    assert uni_feats["entropy_diff_bid_ask"] > 4.5

    empty_img = _make_normalized_image(np.zeros((128, 128, 3), dtype=np.uint8))
    empty_feats = ext.compute(empty_img, FeatureContext(empty_img, FeatureRegistry()))
    assert empty_feats["entropy_combined"] == 0.0


def test_brightness_entropy_zero_shot_and_polarity() -> None:
    ls = LabelSpace()
    hyp = BrightnessEntropyHypothesis()
    assert hyp.tier == HypothesisTier.TIER_1_HEURISTIC
    assert hyp.required_features == ("lob_heatmap",)

    out_flat = hyp.predict(
        _make_ctx(_build_entropy_heatmap(ask_uniform=True, bid_uniform=True)),
        ls,
    )
    assert out_flat.status == HypothesisStatus.OK
    assert max(out_flat.raw_scores, key=out_flat.raw_scores.get) == "Flat"  # type: ignore[arg-type]

    bid_high = _build_entropy_heatmap(ask_uniform=False, bid_uniform=True)
    out_up = hyp.predict(_make_ctx(bid_high), ls)
    assert out_up.raw_scores["Up"] > out_up.raw_scores["Down"]

    ask_high = _build_entropy_heatmap(ask_uniform=True, bid_uniform=False)
    out_down = hyp.predict(_make_ctx(ask_high), ls)
    assert out_down.raw_scores["Down"] > out_down.raw_scores["Up"]

    inv = BrightnessEntropyHypothesis(flat_polarity=-1.0, diff_polarity=-1.0)
    assert inv.predict(_make_ctx(bid_high), ls).raw_scores["Down"] > inv.predict(
        _make_ctx(bid_high), ls
    ).raw_scores["Up"]


def test_brightness_entropy_fit_and_weight_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    ls = LabelSpace()
    n = 40
    x_up = np.column_stack(
        [
            rng.normal(2.5, 0.2, n),
            rng.normal(3.2, 0.2, n),
            rng.normal(1.2, 0.2, n),
            rng.normal(2.0, 0.2, n),
        ]
    )
    x_flat = np.column_stack(
        [
            rng.normal(4.8, 0.15, n),
            rng.normal(4.7, 0.15, n),
            rng.normal(4.7, 0.15, n),
            rng.normal(0.0, 0.1, n),
        ]
    )
    x_down = np.column_stack(
        [
            rng.normal(2.5, 0.2, n),
            rng.normal(1.2, 0.2, n),
            rng.normal(3.2, 0.2, n),
            rng.normal(-2.0, 0.2, n),
        ]
    )
    X = np.vstack([x_up, x_flat, x_down])
    y = np.repeat(np.array([0, 1, 2], dtype=np.int64), n)

    hyp = BrightnessEntropyHypothesis()
    hyp.fit(X, y, ls, lr=0.3, epochs=400, l2_reg=1e-3)
    probs = hyp.predict_proba_matrix(X)
    assert float(np.mean(np.argmax(probs, axis=1) == y)) >= 0.95

    w_path = tmp_path / "brightness_entropy.npz"
    hyp.save_weights(w_path)
    reloaded = BrightnessEntropyHypothesis(weights_path=w_path)
    assert reloaded.is_fitted
    np.testing.assert_allclose(reloaded.predict_proba_matrix(X), probs, atol=1e-6)


def test_verify_brightness_entropy_hypothesis_end_to_end() -> None:
    pipeline = LOBClassifierPipeline.from_yaml(DEFAULT_YAML)

    def _make_img(ask_bins: int, bid_bins: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        g = np.zeros((128, 64, 3), dtype=np.uint8)
        ask_palette = np.linspace(40, 245, max(ask_bins, 1), dtype=np.uint8)
        bid_palette = np.linspace(40, 245, max(bid_bins, 1), dtype=np.uint8)
        g[54:64, :, 0] = rng.choice(ask_palette, size=(10, 64))
        g[65:75, :, 1] = rng.choice(bid_palette, size=(10, 64))
        return np.repeat(g, 2, axis=1)

    samples: list[DatasetSample] = []
    for i in range(10):
        samples.append(
            DatasetSample(
                payload=RawImagePayload(
                    array=_make_img(32, 32, 100 + i),
                    metadata=SampleMetadata(sample_id=f"flat_{i}"),
                ),
                target=TargetInfo(true_label="Flat", ret_k40_bps=0.1 * (i % 3)),
            )
        )
        samples.append(
            DatasetSample(
                payload=RawImagePayload(
                    array=_make_img(2, 14, 200 + i),
                    metadata=SampleMetadata(sample_id=f"up_{i}"),
                ),
                target=TargetInfo(true_label="Up", ret_k40_bps=6.0 + i),
            )
        )
        samples.append(
            DatasetSample(
                payload=RawImagePayload(
                    array=_make_img(14, 2, 300 + i),
                    metadata=SampleMetadata(sample_id=f"down_{i}"),
                ),
                target=TargetInfo(true_label="Down", ret_k40_bps=-(6.0 + i)),
            )
        )

    report = verify_brightness_entropy_hypothesis(pipeline, samples)
    assert isinstance(report, BrightnessEntropyValidationReport)
    assert report.num_samples == 30
    assert report.roc_auc_checks["Flat_vs_UpDown_H_I"].roc_auc == pytest.approx(1.0)
    assert report.roc_auc_checks["Up_vs_Down_H_G_minus_H_R"].roc_auc == pytest.approx(1.0)
    assert report.spearman_abs_ret_by_feature["entropy_combined"].rho < -0.5
    assert report.overall_confidence > 0.999
    md = report.to_markdown()
    assert "Kruskal-Wallis" in md
    assert "Holm" in md
    assert "Conf (1-p)" in md
    assert ">99.9999%" not in md

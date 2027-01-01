"""Unit and integration tests for the evaluation module."""

from __future__ import annotations

import csv
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lob_classifier import (
    DecisionStatus,
    ExecutionMode,
    HypothesisStatus,
    HypothesisTier,
    LabelSpace,
    LOBClassifierPipeline,
    PipelineConfig,
    RawImagePayload,
    SampleMetadata,
)
from lob_classifier.domain import HypothesisOutput
from lob_classifier.evaluation import (
    CascadeComparison,
    ClassifierMetrics,
    ConditionalProbabilityResult,
    ContingencyChiSquareResult,
    DatasetSample,
    EvaluationReport,
    EvaluationRunner,
    KruskalWallisResult,
    ManifestDatasetLoader,
    PredictionRecord,
    SyntheticLOBHeatmapGenerator,
    TargetInfo,
    chi_square_2x2,
    chi_square_contingency,
    compute_agreement_matrix,
    compute_classifier_metrics,
    conditional_probability_comparison,
    holm_bonferroni,
    kruskal_wallis,
    mann_whitney_u,
    quartile_flat_chi_square,
    spearman_correlation,
)
from lob_classifier.hypotheses import BaseHypothesis

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "configs" / "default_pipeline.yaml"


def _save_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")


class _StubHypothesis(BaseHypothesis):
    """Deterministic stub hypothesis for testing EvaluationRunner edge cases."""

    def __init__(
        self,
        name: str,
        *,
        mode: str = "ok",
        label: str = "Up",
        scores: dict[str, float] | None = None,
    ) -> None:
        self._name = name
        self._mode = mode
        self._label = label
        self._scores = scores

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def tier(self) -> HypothesisTier:
        return HypothesisTier.TIER_1_HEURISTIC

    def predict(self, ctx: object, label_space: LabelSpace) -> HypothesisOutput:
        if self._mode == "abstain":
            return HypothesisOutput(
                name=self._name,
                version=self.version,
                tier=self.tier,
                status=HypothesisStatus.ABSTAIN,
                reason="no signal",
            )
        if self._mode == "error":
            return HypothesisOutput(
                name=self._name,
                version=self.version,
                tier=self.tier,
                status=HypothesisStatus.ERROR,
                error="boom",
            )
        if self._mode == "timeout":
            return HypothesisOutput(
                name=self._name,
                version=self.version,
                tier=self.tier,
                status=HypothesisStatus.TIMEOUT,
                error="timed out",
            )
        if self._mode == "skipped":
            return HypothesisOutput(
                name=self._name,
                version=self.version,
                tier=self.tier,
                status=HypothesisStatus.SKIPPED,
            )
        raw = self._scores or {
            c: (0.8 if c == self._label else 0.1) for c in label_space.classes
        }
        return HypothesisOutput(
            name=self._name,
            version=self.version,
            tier=self.tier,
            status=HypothesisStatus.OK,
            raw_scores=raw,
            confidence=max(raw.values()),
            latency_ms=1.5,
        )


class TestManifestDatasetLoader:
    def test_anti_leakage_manifest_isolates_targets_and_future_returns(
        self, tmp_path: Path
    ) -> None:
        gen = SyntheticLOBHeatmapGenerator(seed=7)
        manifest_path = tmp_path / "manifest.csv"
        fieldnames = [
            "sample_id",
            "rel_path",
            "split",
            "label",
            "end_row_idx",
            "end_ts_ms",
            "end_datetime",
            "mid_end",
            "spread_end",
            "ret_k40_bps",
            "ret_k20_bps",
        ]
        rows = [
            {
                "sample_id": "s_0001",
                "rel_path": "val/Up/s_0001.png",
                "split": "val",
                "label": "Up",
                "end_row_idx": "100",
                "end_ts_ms": "1700000000000",
                "end_datetime": "2023-11-14T22:13:20Z",
                "mid_end": "36500.5",
                "spread_end": "0.1",
                "ret_k40_bps": "12.5",
                "ret_k20_bps": "6.25",
            },
            {
                "sample_id": "s_0002",
                "rel_path": "train/Down/s_0002.png",
                "split": "train",
                "label": "Down",
                "end_row_idx": "50",
                "end_ts_ms": "1699999950000",
                "end_datetime": "2023-11-14T22:12:30Z",
                "mid_end": "36480.0",
                "spread_end": "0.2",
                "ret_k40_bps": "-8.0",
                "ret_k20_bps": "-3.5",
            },
        ]
        for row in rows:
            _save_png(tmp_path / row["rel_path"], gen.generate_heatmap(row["label"]))

        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        loader = ManifestDatasetLoader(
            tmp_path,
            symbol="BTCUSDT.P",
            timeframe="50s",
            source="btc-lob-heatmaps",
        )
        samples = loader.load(split="val")

        assert len(samples) == 1
        sample = samples[0]
        assert isinstance(sample, DatasetSample)
        assert isinstance(sample.target, TargetInfo)

        # Allowlisted metadata only.
        meta = sample.payload.metadata
        assert meta.sample_id == "s_0001"
        assert meta.timestamp == datetime.fromtimestamp(1700000000.0, tz=UTC)
        assert meta.timestamp.tzinfo is UTC
        assert meta.symbol == "BTCUSDT.P"
        assert meta.timeframe == "50s"
        assert meta.source == "btc-lob-heatmaps"
        assert meta.extra == {}

        forbidden = {
            "label",
            "mid_end",
            "spread_end",
            "ret_k40_bps",
            "ret_k20_bps",
            "end_row_idx",
            "end_datetime",
        }
        assert forbidden.isdisjoint(meta.extra.keys())
        assert forbidden.isdisjoint(vars(meta).keys())

        # Target fields preserved strictly in TargetInfo.
        assert sample.target.true_label == "Up"
        assert sample.target.ret_k40_bps == pytest.approx(12.5)
        assert sample.target.ret_k20_bps == pytest.approx(6.25)
        assert sample.target.split == "val"
        assert sample.payload.image_path == tmp_path / "val/Up/s_0001.png"

    def test_manifest_empty_optional_fields_parsed_as_none(self, tmp_path: Path) -> None:
        gen = SyntheticLOBHeatmapGenerator(seed=1)
        rel_path = "test/Flat/sample_x.png"
        _save_png(tmp_path / rel_path, gen.generate_heatmap("Flat"))
        with (tmp_path / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["sample_id", "rel_path", "split", "label", "end_ts_ms", "ret_k40_bps"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "sample_id": "sample_x",
                    "rel_path": rel_path,
                    "split": "test",
                    "label": "Flat",
                    "end_ts_ms": "",
                    "ret_k40_bps": "",
                }
            )

        samples = ManifestDatasetLoader(tmp_path).load("test")
        assert len(samples) == 1
        assert samples[0].payload.metadata.timestamp is None
        assert samples[0].payload.metadata.extra == {}
        assert samples[0].target.ret_k40_bps is None
        assert samples[0].target.ret_k20_bps is None

    def test_fallback_directory_scan_when_manifest_missing(self, tmp_path: Path) -> None:
        gen = SyntheticLOBHeatmapGenerator(seed=3)
        _save_png(tmp_path / "val" / "Up" / "b.png", gen.generate_heatmap("Up"))
        _save_png(tmp_path / "val" / "Up" / "a.png", gen.generate_heatmap("Up"))
        _save_png(tmp_path / "val" / "Down" / "c.png", gen.generate_heatmap("Down"))

        samples = ManifestDatasetLoader(tmp_path, symbol="ETHUSDT").load("val")

        assert len(samples) == 3
        assert [(s.payload.metadata.sample_id, s.target.true_label) for s in samples] == [
            ("c", "Down"),
            ("a", "Up"),
            ("b", "Up"),
        ]
        for s in samples:
            assert s.payload.metadata.timestamp is None
            assert s.payload.metadata.symbol == "ETHUSDT"
            assert s.payload.metadata.source == "btc-lob-heatmaps"
            assert s.payload.metadata.extra == {}
            assert s.target.ret_k40_bps is None
            assert s.target.ret_k20_bps is None
            assert s.target.split == "val"

    def test_fallback_missing_split_dir_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            ManifestDatasetLoader(tmp_path).load("nonexistent")

    def test_limit_and_balanced_sampling_preserve_order(self, tmp_path: Path) -> None:
        gen = SyntheticLOBHeatmapGenerator(seed=5)
        rows = []
        labels = ["Up", "Up", "Up", "Up", "Flat", "Flat", "Down", "Down", "Down"]
        for i, label in enumerate(labels):
            sample_id = f"s_{i:02d}"
            rel = f"val/{label}/{sample_id}.png"
            _save_png(tmp_path / rel, gen.generate_heatmap(label))
            rows.append(
                {
                    "sample_id": sample_id,
                    "rel_path": rel,
                    "split": "val",
                    "label": label,
                    "end_ts_ms": str(1700000000000 + i * 1000),
                    "ret_k40_bps": str(float(i)),
                }
            )
        with (tmp_path / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["sample_id", "rel_path", "split", "label", "end_ts_ms", "ret_k40_bps"],
            )
            writer.writeheader()
            writer.writerows(rows)

        loader = ManifestDatasetLoader(tmp_path)

        # Unbalanced limit takes first N rows in order.
        first_four = loader.load("val", limit=4, balanced=False)
        assert [s.payload.metadata.sample_id for s in first_four] == [
            "s_00",
            "s_01",
            "s_02",
            "s_03",
        ]

        # Balanced limit takes 2 from each class chronologically, sorted by sample_id.
        balanced_six = loader.load("val", limit=6, balanced=True)
        assert [s.payload.metadata.sample_id for s in balanced_six] == [
            "s_00",
            "s_01",
            "s_04",
            "s_05",
            "s_06",
            "s_07",
        ]
        counts: dict[str, int] = {}
        for s in balanced_six:
            counts[s.target.true_label] = counts.get(s.target.true_label, 0) + 1
        assert counts == {"Up": 2, "Flat": 2, "Down": 2}

        # Zero limit returns empty list.
        assert loader.load("val", limit=0) == []

        # Negative limit raises ValueError.
        with pytest.raises(ValueError, match="limit"):
            loader.load("val", limit=-1)


class TestSyntheticLOBHeatmapGenerator:
    def test_seed_guarantees_reproducible_datasets(self) -> None:
        gen_a = SyntheticLOBHeatmapGenerator(seed=42)
        gen_b = SyntheticLOBHeatmapGenerator(seed=42)

        ds_a = gen_a.generate_dataset(samples_per_class=4)
        ds_b = gen_b.generate_dataset(samples_per_class=4)

        assert len(ds_a) == 12
        assert len(ds_b) == 12
        for sa, sb in zip(ds_a, ds_b, strict=True):
            assert sa.target == sb.target
            assert sa.payload.metadata == sb.payload.metadata
            assert sa.payload.array is not None
            assert sb.payload.array is not None
            assert np.array_equal(sa.payload.array, sb.payload.array)

    def test_heatmap_format_channels_and_horizontal_repeat(self) -> None:
        gen = SyntheticLOBHeatmapGenerator(seed=42, center_row=64)
        for label in ("Up", "Flat", "Down"):
            img = gen.generate_heatmap(label)
            assert img.shape == (128, 128, 3)
            assert img.dtype == np.uint8
            # Blue channel strictly zero.
            assert int(img[:, :, 2].sum()) == 0
            # Exact 2x horizontal repeat.
            assert np.array_equal(img[:, 0::2, :], img[:, 1::2, :])
            # Both ask and bid channels present.
            assert int((img[:, :, 0] > 0).sum()) > 0
            assert int((img[:, :, 1] > 0).sum()) > 0
            # Sparse heatmap with significant empty background.
            occupied_ratio = float(((img[:, :, 0] > 0) | (img[:, :, 1] > 0)).mean())
            assert 0.05 <= occupied_ratio <= 0.45

        up = gen.generate_heatmap("Up")
        down = gen.generate_heatmap("Down")
        # Up has stronger Bid (G) than Ask (R); Down has stronger Ask (R) than Bid (G).
        assert float(up[:, :, 1].sum()) > float(up[:, :, 0].sum())
        assert float(down[:, :, 0].sum()) > float(down[:, :, 1].sum())

    def test_unknown_label_raises_value_error(self) -> None:
        gen = SyntheticLOBHeatmapGenerator(seed=1)
        with pytest.raises(ValueError, match="Sideways"):
            gen.generate_heatmap("Sideways")

    def test_generate_dataset_timestamps_and_target_isolation(self) -> None:
        start = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
        gen = SyntheticLOBHeatmapGenerator(seed=9)
        samples = gen.generate_dataset(
            samples_per_class=3,
            start_timestamp=start,
            step_seconds=50.0,
            symbol="SYNTH",
        )
        assert len(samples) == 9
        for i, sample in enumerate(samples):
            assert sample.payload.metadata.timestamp == start + timedelta(seconds=50.0 * i)
            assert sample.payload.metadata.symbol == "SYNTH"
            assert sample.payload.metadata.extra == {}
            assert sample.target.ret_k40_bps is not None

        timestamps = [s.payload.metadata.timestamp for s in samples]
        assert timestamps == sorted(t for t in timestamps if t is not None)

    def test_blank_and_corrupt_helpers(self) -> None:
        blank = SyntheticLOBHeatmapGenerator.make_blank_image()
        assert blank.shape == (128, 128, 3)
        assert blank.dtype == np.uint8
        assert int(blank.sum()) == 0

        corrupt = SyntheticLOBHeatmapGenerator.make_corrupt_bytes()
        assert isinstance(corrupt, bytes)
        assert len(corrupt) > 0


class TestMetrics:
    def test_perfect_predictions_with_abstention(self) -> None:
        label_space = LabelSpace()
        records = [
            PredictionRecord(
                true_label="Up",
                pred_label="Up",
                abstained=False,
                probabilities={"Up": 0.9, "Flat": 0.05, "Down": 0.05},
                latency_ms=10.0,
                ret_bps=10.0,
            ),
            PredictionRecord(
                true_label="Flat",
                pred_label="Flat",
                abstained=False,
                probabilities={"Up": 0.1, "Flat": 0.8, "Down": 0.1},
                latency_ms=20.0,
                ret_bps=0.0,
            ),
            PredictionRecord(
                true_label="Down",
                pred_label="Down",
                abstained=False,
                probabilities={"Up": 0.05, "Flat": 0.05, "Down": 0.9},
                latency_ms=30.0,
                ret_bps=-10.0,
            ),
            PredictionRecord(
                true_label="Up",
                pred_label="Unknown",
                abstained=True,
                probabilities=None,
                latency_ms=40.0,
                ret_bps=5.0,
            ),
        ]

        metrics = compute_classifier_metrics("test_clf", records, label_space)

        assert isinstance(metrics, ClassifierMetrics)
        assert metrics.name == "test_clf"
        assert metrics.total_samples == 4
        assert metrics.decided_samples == 3
        assert metrics.abstained_samples == 1
        assert metrics.error_samples == 0
        assert metrics.skipped_samples == 0
        assert metrics.coverage == pytest.approx(0.75)
        assert metrics.selective_accuracy == pytest.approx(1.0)
        assert metrics.accuracy == pytest.approx(0.75)
        assert metrics.mean_latency_ms == pytest.approx(25.0)
        assert metrics.p95_latency_ms == pytest.approx(float(np.percentile([10, 20, 30, 40], 95)))

        # Brier score computed only over the 3 records with non-None probabilities.
        brier_up = (0.9 - 1.0) ** 2 + 0.05**2 + 0.05**2
        brier_flat = 0.1**2 + (0.8 - 1.0) ** 2 + 0.1**2
        brier_down = 0.05**2 + 0.05**2 + (0.9 - 1.0) ** 2
        expected_brier = (brier_up + brier_flat + brier_down) / 3.0
        assert metrics.brier_score == pytest.approx(expected_brier)

    def test_realized_return_aggregated_by_predicted_label(self) -> None:
        label_space = LabelSpace()
        records = [
            PredictionRecord("Up", "Up", False, ret_bps=10.0),
            PredictionRecord("Down", "Up", False, ret_bps=4.0),
            PredictionRecord("Down", "Down", False, ret_bps=-12.0),
            PredictionRecord("Flat", "Down", False, ret_bps=-6.0),
            PredictionRecord("Up", "Unknown", True, ret_bps=100.0),  # ignored
            PredictionRecord("Flat", "Flat", False, ret_bps=None),  # ignored
        ]

        metrics = compute_classifier_metrics("ret_clf", records, label_space)

        assert metrics.mean_ret_bps_by_pred == {
            "Up": pytest.approx(7.0),
            "Down": pytest.approx(-9.0),
        }

    def test_empty_records_guard_division_by_zero(self) -> None:
        metrics = compute_classifier_metrics("empty", [], LabelSpace())
        assert metrics.total_samples == 0
        assert metrics.decided_samples == 0
        assert metrics.coverage == 0.0
        assert metrics.accuracy == 0.0
        assert metrics.selective_accuracy == 0.0
        assert metrics.macro_f1 == 0.0
        assert metrics.brier_score is None
        assert metrics.mean_latency_ms == 0.0
        assert metrics.p95_latency_ms == 0.0
        assert metrics.mean_ret_bps_by_pred == {}

    def test_error_and_skipped_accounting(self) -> None:
        records = [
            PredictionRecord("Up", "Up", False, latency_ms=5.0),
            PredictionRecord("Down", "Unknown", True, error=True, latency_ms=1.0),
            PredictionRecord("Flat", "Unknown", True, skipped=True, latency_ms=0.0),
        ]
        metrics = compute_classifier_metrics("mixed", records, LabelSpace())
        assert metrics.total_samples == 3
        assert metrics.decided_samples == 1
        assert metrics.abstained_samples == 0
        assert metrics.error_samples == 1
        assert metrics.skipped_samples == 1
        assert metrics.coverage == pytest.approx(1.0 / 3.0)
        assert metrics.selective_accuracy == pytest.approx(1.0)
        assert metrics.accuracy == pytest.approx(1.0 / 3.0)

    def test_compute_agreement_matrix(self) -> None:
        preds = {
            "h1": ["Up", "Down", "Flat", "Up"],
            "h2": ["Up", "Down", "Up", "Down"],
            "h3": ["Up", "Down", "Flat", "Up"],
        }
        matrix = compute_agreement_matrix(preds)
        assert matrix["h1"]["h1"] == pytest.approx(1.0)
        assert matrix["h1"]["h3"] == pytest.approx(1.0)
        assert matrix["h1"]["h2"] == pytest.approx(0.5)
        assert matrix["h2"]["h1"] == pytest.approx(0.5)

        empty = compute_agreement_matrix({"h1": [], "h2": []})
        assert empty == {"h1": {"h1": 0.0, "h2": 0.0}, "h2": {"h1": 0.0, "h2": 0.0}}

        with pytest.raises(ValueError, match="length"):
            compute_agreement_matrix({"h1": ["Up"], "h2": ["Up", "Down"]})


class TestEvaluationRunner:
    def test_evaluate_with_cascade_comparison_and_serialization(self) -> None:
        cfg = PipelineConfig.from_yaml(DEFAULT_YAML)
        cfg.hypotheses = []
        stubs = [
            _StubHypothesis("stub_up", mode="ok", label="Up"),
            _StubHypothesis("stub_flat", mode="ok", label="Flat"),
        ]
        pipeline = LOBClassifierPipeline.from_config(cfg, extra_hypotheses=stubs)
        gen = SyntheticLOBHeatmapGenerator(seed=42)
        samples = gen.generate_dataset(samples_per_class=2)

        runner = EvaluationRunner(pipeline)
        report = runner.evaluate(samples, compare_cascade=True, allow_cache_lookup=False)

        assert isinstance(report, EvaluationReport)
        assert report.num_samples == 6
        assert report.ensemble_metrics.name == "ensemble"
        assert report.ensemble_metrics.total_samples == 6
        assert set(report.hypothesis_metrics.keys()) == {"stub_up", "stub_flat"}
        assert "ensemble" in report.agreement_matrix
        assert isinstance(report.cascade_comparison, CascadeComparison)
        assert 0.0 <= report.cascade_comparison.early_exit_rate <= 1.0
        assert math.isclose(
            report.cascade_comparison.accuracy_delta,
            report.cascade_comparison.cascade_accuracy - report.cascade_comparison.full_accuracy,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )

        # Dict serialization.
        as_dict = report.to_dict()
        assert as_dict["num_samples"] == 6
        assert "ensemble_metrics" in as_dict
        assert "hypothesis_metrics" in as_dict
        assert "agreement_matrix" in as_dict
        assert as_dict["cascade_comparison"] is not None

        # Markdown rendering.
        md = report.to_markdown()
        assert "| Source |" in md or "Accuracy" in md
        assert "ensemble" in md
        assert "Agreement Matrix" in md
        assert "Cascade Comparison" in md

    def test_evaluate_empty_hypotheses_pipeline(self) -> None:
        cfg = PipelineConfig.from_yaml(DEFAULT_YAML)
        cfg.hypotheses = []
        pipeline = LOBClassifierPipeline.from_config(cfg)
        assert pipeline.hypotheses == ()
        samples = SyntheticLOBHeatmapGenerator(seed=42).generate_dataset(samples_per_class=2)

        report = EvaluationRunner(pipeline).evaluate(samples, compare_cascade=True)
        assert report.num_samples == 6
        assert report.hypothesis_metrics == {}
        assert report.ensemble_metrics.abstained_samples == 6
        assert report.ensemble_metrics.coverage == 0.0

    def test_evaluate_without_cascade_comparison_handles_all_statuses(self) -> None:
        cfg = PipelineConfig()
        cfg.execution.mode = ExecutionMode.FULL_EVAL
        cfg.hypotheses = []
        stubs = [
            _StubHypothesis("h_ok", mode="ok", label="Up"),
            _StubHypothesis("h_abstain", mode="abstain"),
            _StubHypothesis("h_error", mode="error"),
            _StubHypothesis("h_timeout", mode="timeout"),
            _StubHypothesis("h_skipped", mode="skipped"),
        ]
        pipeline = LOBClassifierPipeline.from_config(cfg, extra_hypotheses=stubs)

        gen = SyntheticLOBHeatmapGenerator(seed=11)
        samples = [
            DatasetSample(
                payload=RawImagePayload(
                    array=gen.generate_heatmap("Up"),
                    metadata=SampleMetadata(sample_id="ok-1"),
                ),
                target=TargetInfo(true_label="Up", ret_k40_bps=15.0),
            ),
            DatasetSample(
                payload=RawImagePayload(
                    array=SyntheticLOBHeatmapGenerator.make_blank_image(),
                    metadata=SampleMetadata(sample_id="blank-1"),
                ),
                target=TargetInfo(true_label="Down", ret_k40_bps=-10.0),
            ),
        ]

        report = EvaluationRunner(pipeline).evaluate(samples, compare_cascade=False)
        assert report.cascade_comparison is None
        assert report.num_samples == 2

        ok_m = report.hypothesis_metrics["h_ok"]
        assert ok_m.decided_samples == 1
        assert ok_m.skipped_samples == 1
        assert ok_m.mean_ret_bps_by_pred == {"Up": pytest.approx(15.0)}

        abstain_m = report.hypothesis_metrics["h_abstain"]
        assert abstain_m.abstained_samples == 1
        assert abstain_m.skipped_samples == 1

        err_m = report.hypothesis_metrics["h_error"]
        assert err_m.error_samples == 1
        timeout_m = report.hypothesis_metrics["h_timeout"]
        assert timeout_m.error_samples == 1
        skipped_m = report.hypothesis_metrics["h_skipped"]
        assert skipped_m.skipped_samples == 2

        # Blank sample is rejected by quality gate, not an error.
        assert report.ensemble_metrics.decided_samples == 1
        assert report.ensemble_metrics.abstained_samples == 1
        assert report.ensemble_metrics.error_samples == 0
        assert report.ensemble_metrics.skipped_samples == 0
        assert "Cascade Comparison" not in report.to_markdown()

    def test_evaluate_handles_empty_sample_list(self) -> None:
        cfg = PipelineConfig()
        cfg.hypotheses = []
        pipeline = LOBClassifierPipeline.from_config(
            cfg,
            extra_hypotheses=[_StubHypothesis("stub_h1")],
        )

        report = EvaluationRunner(pipeline).evaluate([], compare_cascade=True)
        assert report.num_samples == 0
        assert report.ensemble_metrics.total_samples == 0
        assert report.cascade_comparison is not None
        assert report.cascade_comparison.speedup_ratio == 0.0
        assert report.cascade_comparison.early_exit_rate == 0.0
        assert DecisionStatus.DECIDED.value == "decided"


class TestFlatActivityStats:
    def test_mann_whitney_u_separated_and_tied(self) -> None:
        flat = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        active = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        res = mann_whitney_u(flat, active)
        assert res.n_flat == 5
        assert res.n_non_flat == 5
        assert res.roc_auc_non_flat == pytest.approx(1.0)
        assert res.u_stat_flat == pytest.approx(0.0)
        assert res.z_score < -2.0
        assert res.p_value_less < 0.01
        assert res.p_value_two_sided < 0.02
        assert res.confidence == pytest.approx(1.0 - res.p_value_less)

        tied = mann_whitney_u(np.array([2.0, 2.0, 2.0]), np.array([2.0, 2.0, 2.0]))
        assert tied.roc_auc_non_flat == pytest.approx(0.5)
        assert tied.p_value_two_sided == pytest.approx(1.0)
        assert tied.confidence == pytest.approx(1.0 - tied.p_value_less)

    def test_spearman_correlation_monotonic_and_ties(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        y_pos = x**2
        y_neg = -x * 3.0

        pos = spearman_correlation(x, y_pos)
        assert pos.n == 8
        assert pos.rho == pytest.approx(1.0)
        assert pos.p_value_two_sided < 1e-6
        assert pos.confidence == pytest.approx(1.0 - pos.p_value_two_sided)

        neg = spearman_correlation(x, y_neg)
        assert neg.rho == pytest.approx(-1.0)
        assert neg.p_value_two_sided < 1e-6
        assert neg.confidence == pytest.approx(1.0 - neg.p_value_two_sided)

        # Ties should remain exact and finite.
        tx = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 4.0])
        ty = np.array([10.0, 10.0, 20.0, 30.0, 30.0, 40.0])
        tied = spearman_correlation(tx, ty)
        assert tied.rho == pytest.approx(1.0)
        assert tied.p_value_two_sided < 0.01

    def test_chi_square_2x2_closed_form_and_quartile_test(self) -> None:
        chi2, p_val = chi_square_2x2(80, 20, 20, 80)
        assert chi2 == pytest.approx(72.0)
        assert p_val < 1e-15

        zero_chi2, zero_p = chi_square_2x2(0, 0, 10, 10)
        assert zero_chi2 == 0.0
        assert zero_p == 1.0

        values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=np.float64)
        is_flat = np.array([1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0], dtype=np.int64)
        qres = quartile_flat_chi_square(values, is_flat, feature_name="sobel_x_mean")
        assert qres.q1_flat_rate == pytest.approx(1.0)
        assert qres.q4_flat_rate == pytest.approx(0.0)
        assert qres.rate_diff == pytest.approx(1.0)
        assert qres.chi2_stat > 4.0
        assert qres.p_value < 0.05
        assert qres.confidence == pytest.approx(1.0 - qres.p_value)

    def test_confidence_formatting_rounds_to_4_decimals(self) -> None:
        from lob_classifier.evaluation.stats import _fmt_confidence

        assert _fmt_confidence(0.05) == "95.0000%"
        assert _fmt_confidence(0.001234) == "99.8766%"
        assert _fmt_confidence(1e-9) == "100.0000%"
        assert _fmt_confidence(0.0) == "100.0000%"


class TestLiquidityWallStats:
    def test_chi_square_contingency_df2_df6_and_zero_margins(self) -> None:
        # 2x3 table with df=2: exact survival function is exp(-chi2 / 2).
        table_2x3 = np.array([[40, 10, 10], [10, 10, 40]], dtype=np.int64)
        res = chi_square_contingency(
            table_2x3,
            name="bid_wall_x_class",
            row_labels=("no_wall", "has_wall"),
            col_labels=("Up", "Flat", "Down"),
        )
        assert isinstance(res, ContingencyChiSquareResult)
        assert res.df == 2
        assert res.chi2_stat == pytest.approx(36.0)
        assert res.p_value == pytest.approx(math.exp(-18.0), rel=1e-9)
        assert res.confidence == pytest.approx(1.0 - res.p_value)

        # 4x3 table with df=6.
        table_4x3 = np.array(
            [[30, 10, 10], [10, 30, 10], [10, 10, 30], [20, 20, 20]],
            dtype=np.int64,
        )
        res6 = chi_square_contingency(table_4x3, name="regime_x_class")
        assert res6.df == 6
        assert res6.chi2_stat > 20.0
        assert res6.p_value < 0.005

        # Degenerate zero-row guard.
        deg = chi_square_contingency(np.array([[0, 0, 0], [5, 5, 5]], dtype=np.int64))
        assert deg.chi2_stat == 0.0
        assert deg.p_value == 1.0
        assert deg.confidence == 0.0

    def test_conditional_probability_support_and_spoofing(self) -> None:
        # Support: bid wall reduces Down from 80% to 10%.
        has_wall = np.array([1] * 20 + [0] * 20, dtype=np.int64)
        is_down_sup = np.array([1] * 2 + [0] * 18 + [1] * 16 + [0] * 4, dtype=np.int64)
        sup = conditional_probability_comparison(
            has_wall, is_down_sup, wall_name="bid_wall", target_class="Down"
        )
        assert isinstance(sup, ConditionalProbabilityResult)
        assert sup.p_target_given_wall == pytest.approx(0.10)
        assert sup.p_target_given_no_wall == pytest.approx(0.80)
        assert sup.diff == pytest.approx(-0.70)
        assert sup.observed_direction == "support_resistance"
        assert sup.p_value < 1e-4
        assert sup.confidence == pytest.approx(1.0 - sup.p_value)

        # Spoofing: bid wall increases Down from 10% to 80%.
        is_down_spoof = np.array([1] * 16 + [0] * 4 + [1] * 2 + [0] * 18, dtype=np.int64)
        spoof = conditional_probability_comparison(
            has_wall, is_down_spoof, wall_name="bid_wall", target_class="Down"
        )
        assert spoof.observed_direction == "spoofing_or_magnet"
        assert spoof.diff == pytest.approx(0.70)


class TestBrightnessEntropyStats:
    def test_holm_bonferroni_adjustment_and_order(self) -> None:
        adjusted = holm_bonferroni([0.01, 0.04, 0.03])
        assert adjusted == pytest.approx([0.03, 0.06, 0.06])
        assert holm_bonferroni([]) == []
        clamped = holm_bonferroni([0.5, 0.8])
        assert clamped == pytest.approx([1.0, 1.0])

    def test_kruskal_wallis_separated_and_tied(self) -> None:
        sep = kruskal_wallis(
            {
                "Up": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
                "Flat": np.array([10.0, 11.0, 12.0, 13.0, 14.0]),
                "Down": np.array([20.0, 21.0, 22.0, 23.0, 24.0]),
            },
            feature_name="entropy_combined",
        )
        assert isinstance(sep, KruskalWallisResult)
        assert sep.df == 2
        assert sep.h_stat > 10.0
        assert sep.p_value < 0.005
        assert sep.confidence == pytest.approx(1.0 - sep.p_value)

        tied = kruskal_wallis(
            {
                "Up": np.array([2.0, 2.0, 2.0]),
                "Flat": np.array([2.0, 2.0, 2.0]),
                "Down": np.array([2.0, 2.0, 2.0]),
            },
            feature_name="entropy_combined",
        )
        assert tied.h_stat == 0.0
        assert tied.p_value == 1.0
        assert tied.confidence == 0.0

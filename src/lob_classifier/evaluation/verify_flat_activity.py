"""Statistical verification runner for FlatActivityHypothesis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from lob_classifier.evaluation.dataset import DatasetSample
from lob_classifier.evaluation.stats import (
    MannWhitneyResult,
    QuartileChiSquareResult,
    SpearmanResult,
    _fmt_confidence,
    _fmt_p,
    mann_whitney_u,
    quartile_flat_chi_square,
    spearman_correlation,
)
from lob_classifier.hypotheses.flat_activity import FlatActivityHypothesis
from lob_classifier.pipeline import LOBClassifierPipeline


@dataclass
class FlatActivityValidationReport:
    """Consolidated report for all 3 statistical checks of ``FlatActivityHypothesis``."""

    num_samples: int
    flat_count: int
    non_flat_count: int
    mann_whitney_by_feature: dict[str, MannWhitneyResult]
    spearman_abs_ret_by_feature: dict[str, SpearmanResult]
    sobel_quartile_chi2: QuartileChiSquareResult
    overall_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return asdict(self)

    def to_markdown(self) -> str:
        """Render all 3 statistical verification tables as Markdown."""
        overall_max_p = max(0.0, 1.0 - self.overall_confidence)
        lines = [
            f"## Flat Activity Hypothesis Validation ({self.num_samples} samples: "
            f"Flat={self.flat_count}, Up/Down={self.non_flat_count})",
            "",
            f"**Overall hypothesis confidence (1 - p):** {_fmt_confidence(overall_max_p)}",
            "",
            "### 1. Mann-Whitney U & ROC-AUC (Flat < {Up, Down})",
            "",
            "| Feature | Flat med | Up/Down med | Flat mean | Up/Down mean "
            "| z | p (less) | Conf (1-p) | ROC-AUC |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, mw in self.mann_whitney_by_feature.items():
            lines.append(
                f"| {name} | {mw.flat_median:.5f} | {mw.non_flat_median:.5f} "
                f"| {mw.flat_mean:.5f} | {mw.non_flat_mean:.5f} "
                f"| {mw.z_score:.2f} | {_fmt_p(mw.p_value_less)} "
                f"| {_fmt_confidence(mw.p_value_less)} | {mw.roc_auc_non_flat:.4f} |"
            )

        lines.extend(
            [
                "",
                "### 2. Spearman Rank Correlation with |r_10s| (|ret_k40_bps|)",
                "",
                "| Feature | n | rho | t | p (two-sided) | Conf (1-p) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, sp in self.spearman_abs_ret_by_feature.items():
            lines.append(
                f"| {name} | {sp.n} | {sp.rho:+.4f} | {sp.t_stat:+.2f} "
                f"| {_fmt_p(sp.p_value_two_sided)} | {_fmt_confidence(sp.p_value_two_sided)} |"
            )

        q = self.sobel_quartile_chi2
        ratio_str = f"{q.rate_ratio:.2f}x" if q.rate_ratio is not None else "n/a"
        lines.extend(
            [
                "",
                f"### 3. Quartile Chi-Square Test ({q.feature_name})",
                "",
                f"- Q1 (<= {q.q1_threshold:.5f}): Flat = {q.q1_flat}/{q.q1_total} "
                f"({q.q1_flat_rate:.2%})",
                f"- Q4 (>= {q.q4_threshold:.5f}): Flat = {q.q4_flat}/{q.q4_total} "
                f"({q.q4_flat_rate:.2%})",
                f"- Difference (Q1 - Q4): {q.rate_diff:+.2%} | Ratio: {ratio_str}",
                f"- Pearson chi2 (df=1): {q.chi2_stat:.2f} | p-value: {_fmt_p(q.p_value)} "
                f"| Confidence (1 - p): {_fmt_confidence(q.p_value)}",
            ]
        )
        return "\n".join(lines)


def verify_flat_activity_hypothesis(
    pipeline: LOBClassifierPipeline,
    samples: Sequence[DatasetSample],
    *,
    allow_cache_lookup: bool = False,
) -> FlatActivityValidationReport:
    """Run all 3 statistical checks for ``FlatActivityHypothesis`` over labeled samples."""
    feature_names = ("sobel_x_mean", "mid_vertical_range", "mid_polyline_length", "activity_score")
    values_by_feature: dict[str, list[float]] = {name: [] for name in feature_names}
    is_flat_list: list[int] = []
    abs_ret_values: dict[str, list[float]] = {name: [] for name in feature_names}
    abs_ret_targets: list[float] = []

    flat_hyp = next(
        (h for h in pipeline.hypotheses if isinstance(h, FlatActivityHypothesis)),
        None,
    )

    for sample in samples:
        ctx, rejected = pipeline.build_context(
            sample.payload,
            allow_cache_lookup=allow_cache_lookup,
        )
        if rejected is not None:
            continue

        hm = ctx.get("lob_heatmap")
        sobel = float(hm["sobel_x_mean"])
        vrange = float(hm["mid_vertical_range"])
        length = float(hm["mid_polyline_length"])

        pred = (
            flat_hyp.predict(ctx, pipeline.label_space)
            if flat_hyp is not None
            else FlatActivityHypothesis().predict(ctx, pipeline.label_space)
        )
        activity = float(pred.signals["activity_score"])

        row_vals = {
            "sobel_x_mean": sobel,
            "mid_vertical_range": vrange,
            "mid_polyline_length": length,
            "activity_score": activity,
        }
        is_flat = 1 if sample.target.true_label == "Flat" else 0
        is_flat_list.append(is_flat)
        for name, val in row_vals.items():
            values_by_feature[name].append(val)

        if sample.target.ret_k40_bps is not None:
            abs_ret_targets.append(abs(float(sample.target.ret_k40_bps)))
            for name, val in row_vals.items():
                abs_ret_values[name].append(val)

    is_flat_arr = np.asarray(is_flat_list, dtype=np.int64)
    flat_mask = is_flat_arr == 1
    non_flat_mask = ~flat_mask

    mw_map: dict[str, MannWhitneyResult] = {}
    sp_map: dict[str, SpearmanResult] = {}
    ret_arr = np.asarray(abs_ret_targets, dtype=np.float64)

    for name in feature_names:
        feat_arr = np.asarray(values_by_feature[name], dtype=np.float64)
        mw_map[name] = mann_whitney_u(feat_arr[flat_mask], feat_arr[non_flat_mask])
        sp_map[name] = spearman_correlation(
            np.asarray(abs_ret_values[name], dtype=np.float64),
            ret_arr,
        )

    sobel_arr = np.asarray(values_by_feature["sobel_x_mean"], dtype=np.float64)
    q_chi2 = quartile_flat_chi_square(sobel_arr, is_flat_arr, feature_name="sobel_x_mean")

    all_confidences = [
        *(r.confidence for r in mw_map.values()),
        *(r.confidence for r in sp_map.values()),
        q_chi2.confidence,
    ]
    overall_confidence = min(all_confidences) if all_confidences else 0.0

    return FlatActivityValidationReport(
        num_samples=int(is_flat_arr.size),
        flat_count=int(flat_mask.sum()),
        non_flat_count=int(non_flat_mask.sum()),
        mann_whitney_by_feature=mw_map,
        spearman_abs_ret_by_feature=sp_map,
        sobel_quartile_chi2=q_chi2,
        overall_confidence=overall_confidence,
    )

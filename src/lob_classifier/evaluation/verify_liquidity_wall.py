"""Statistical verification runner for LiquidityWallHypothesis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from lob_classifier.evaluation.dataset import DatasetSample
from lob_classifier.evaluation.stats import (
    ConditionalProbabilityResult,
    ContingencyChiSquareResult,
    _confidence_from_p,
    _fmt_confidence,
    _fmt_p,
    chi_square_contingency,
    conditional_probability_comparison,
    mann_whitney_u,
)
from lob_classifier.pipeline import LOBClassifierPipeline


@dataclass
class WallMannWhitneyResult:
    """Named Mann-Whitney U comparison for a liquidity wall metric between two class groups."""

    feature_name: str
    group_a_label: str
    group_b_label: str
    n_a: int
    n_b: int
    a_median: float
    b_median: float
    a_mean: float
    b_mean: float
    u_stat_a: float
    z_score: float
    p_value_less: float
    p_value_two_sided: float
    confidence_two_sided: float
    roc_auc_b_gt_a: float


def _wall_mw(
    feature_name: str,
    values: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    group_a_label: str,
    group_b_label: str,
) -> WallMannWhitneyResult:
    res = mann_whitney_u(values[mask_a], values[mask_b])
    return WallMannWhitneyResult(
        feature_name=feature_name,
        group_a_label=group_a_label,
        group_b_label=group_b_label,
        n_a=res.n_flat,
        n_b=res.n_non_flat,
        a_median=res.flat_median,
        b_median=res.non_flat_median,
        a_mean=res.flat_mean,
        b_mean=res.non_flat_mean,
        u_stat_a=res.u_stat_flat,
        z_score=res.z_score,
        p_value_less=res.p_value_less,
        p_value_two_sided=res.p_value_two_sided,
        confidence_two_sided=_confidence_from_p(res.p_value_two_sided),
        roc_auc_b_gt_a=res.roc_auc_non_flat,
    )


@dataclass
class LiquidityWallValidationReport:
    """Consolidated report for all 3 statistical checks of ``LiquidityWallHypothesis``."""

    num_samples: int
    class_counts: dict[str, int]
    mann_whitney_checks: list[WallMannWhitneyResult]
    contingency_checks: dict[str, ContingencyChiSquareResult]
    conditional_checks: dict[str, ConditionalProbabilityResult]
    overall_confidence: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return asdict(self)

    def to_markdown(self) -> str:
        """Render all 3 statistical verification sections as Markdown."""
        overall_max_p = max(0.0, 1.0 - self.overall_confidence)
        counts_str = ", ".join(f"{k}={v}" for k, v in self.class_counts.items())
        lines = [
            f"## Liquidity Wall Hypothesis Validation ({self.num_samples} samples: {counts_str})",
            "",
            f"**Overall hypothesis confidence (1 - p):** {_fmt_confidence(overall_max_p)}",
            "",
            "### 1. Mann-Whitney U (Wall Width & Area Across Classes)",
            "",
            "| Feature | Group A | Group B | A med | B med | A mean | B mean "
            "| z | p (2-sided) | Conf (1-p) | AUC(B>A) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for mw in self.mann_whitney_checks:
            lines.append(
                f"| {mw.feature_name} | {mw.group_a_label} | {mw.group_b_label} "
                f"| {mw.a_median:.2f} | {mw.b_median:.2f} | {mw.a_mean:.2f} | {mw.b_mean:.2f} "
                f"| {mw.z_score:.2f} | {_fmt_p(mw.p_value_two_sided)} "
                f"| {_fmt_confidence(mw.p_value_two_sided)} | {mw.roc_auc_b_gt_a:.4f} |"
            )

        lines.extend(["", "### 2. Contingency Tables Chi-Square (wall x class)", ""])
        for ct in self.contingency_checks.values():
            lines.append(
                f"**{ct.name}** — chi2={ct.chi2_stat:.2f}, df={ct.df}, "
                f"p={_fmt_p(ct.p_value)}, Conf (1-p)={_fmt_confidence(ct.p_value)}"
            )
            lines.append("")
            header = "| Row | " + " | ".join(ct.col_labels) + " |"
            sep = "| --- | " + " | ".join("---:" for _ in ct.col_labels) + " |"
            lines.extend([header, sep])
            for r_idx, r_lbl in enumerate(ct.row_labels):
                vals = " | ".join(
                    str(ct.counts[r_idx][c_idx]) for c_idx in range(len(ct.col_labels))
                )
                lines.append(f"| {r_lbl} | {vals} |")
            lines.append("")

        lines.extend(
            [
                "### 3. Conditional Probabilities",
                "",
                "| Test | P(target\\|wall) | P(target\\|no wall) | Diff "
                "| Ratio | chi2 | p | Conf (1-p) | Direction |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for key, cp in self.conditional_checks.items():
            ratio_str = f"{cp.ratio:.2f}x" if cp.ratio is not None else "n/a"
            lines.append(
                f"| {key} | {cp.p_target_given_wall:.2%} "
                f"({cp.with_wall_target}/{cp.with_wall_total}) "
                f"| {cp.p_target_given_no_wall:.2%} "
                f"({cp.without_wall_target}/{cp.without_wall_total}) "
                f"| {cp.diff:+.2%} | {ratio_str} | {cp.chi2_stat:.2f} "
                f"| {_fmt_p(cp.p_value)} | {_fmt_confidence(cp.p_value)} "
                f"| {cp.observed_direction} |"
            )

        return "\n".join(lines)


def verify_liquidity_wall_hypothesis(
    pipeline: LOBClassifierPipeline,
    samples: Sequence[DatasetSample],
    *,
    allow_cache_lookup: bool = False,
) -> LiquidityWallValidationReport:
    """Run all 3 statistical checks for ``LiquidityWallHypothesis`` over labeled samples."""
    classes = ("Up", "Flat", "Down")
    labels_list: list[str] = []
    ask_w_list: list[float] = []
    ask_a_list: list[float] = []
    has_ask_list: list[int] = []
    bid_w_list: list[float] = []
    bid_a_list: list[float] = []
    has_bid_list: list[int] = []

    for sample in samples:
        ctx, rejected = pipeline.build_context(
            sample.payload,
            allow_cache_lookup=allow_cache_lookup,
        )
        if rejected is not None:
            continue
        hm = ctx.get("lob_heatmap")
        labels_list.append(sample.target.true_label)
        ask_w_list.append(float(hm["ask_cc_max_width"]))
        ask_a_list.append(float(hm["ask_cc_max_area"]))
        has_ask_list.append(1 if bool(hm["has_ask_wall"]) else 0)
        bid_w_list.append(float(hm["bid_cc_max_width"]))
        bid_a_list.append(float(hm["bid_cc_max_area"]))
        has_bid_list.append(1 if bool(hm["has_bid_wall"]) else 0)

    labels = np.asarray(labels_list, dtype=object)
    ask_w = np.asarray(ask_w_list, dtype=np.float64)
    ask_a = np.asarray(ask_a_list, dtype=np.float64)
    has_ask = np.asarray(has_ask_list, dtype=np.int64)
    bid_w = np.asarray(bid_w_list, dtype=np.float64)
    bid_a = np.asarray(bid_a_list, dtype=np.float64)
    has_bid = np.asarray(has_bid_list, dtype=np.int64)

    mask_up = labels == "Up"
    mask_down = labels == "Down"
    mask_not_up = ~mask_up
    mask_not_down = ~mask_down

    class_counts = {c: int((labels == c).sum()) for c in classes}

    mw_checks = [
        _wall_mw("bid_cc_max_width", bid_w, mask_down, mask_not_down, "Down", "{Up,Flat}"),
        _wall_mw("bid_cc_max_width", bid_w, mask_down, mask_up, "Down", "Up"),
        _wall_mw("bid_cc_max_area", bid_a, mask_down, mask_not_down, "Down", "{Up,Flat}"),
        _wall_mw("bid_cc_max_area", bid_a, mask_down, mask_up, "Down", "Up"),
        _wall_mw("ask_cc_max_width", ask_w, mask_up, mask_not_up, "Up", "{Down,Flat}"),
        _wall_mw("ask_cc_max_width", ask_w, mask_up, mask_down, "Up", "Down"),
        _wall_mw("ask_cc_max_area", ask_a, mask_up, mask_not_up, "Up", "{Down,Flat}"),
        _wall_mw("ask_cc_max_area", ask_a, mask_up, mask_down, "Up", "Down"),
    ]

    bid_table = np.zeros((2, 3), dtype=np.int64)
    ask_table = np.zeros((2, 3), dtype=np.int64)
    regime_table = np.zeros((4, 3), dtype=np.int64)
    for j, cls in enumerate(classes):
        cm = labels == cls
        bid_table[0, j] = int(((has_bid == 0) & cm).sum())
        bid_table[1, j] = int(((has_bid == 1) & cm).sum())
        ask_table[0, j] = int(((has_ask == 0) & cm).sum())
        ask_table[1, j] = int(((has_ask == 1) & cm).sum())
        regime_table[0, j] = int(((has_bid == 0) & (has_ask == 0) & cm).sum())
        regime_table[1, j] = int(((has_bid == 1) & (has_ask == 0) & cm).sum())
        regime_table[2, j] = int(((has_bid == 0) & (has_ask == 1) & cm).sum())
        regime_table[3, j] = int(((has_bid == 1) & (has_ask == 1) & cm).sum())

    contingency_checks = {
        "has_bid_wall_x_class": chi_square_contingency(
            bid_table,
            name="has_bid_wall_x_class",
            row_labels=("no_bid_wall", "has_bid_wall"),
            col_labels=classes,
        ),
        "has_ask_wall_x_class": chi_square_contingency(
            ask_table,
            name="has_ask_wall_x_class",
            row_labels=("no_ask_wall", "has_ask_wall"),
            col_labels=classes,
        ),
        "wall_regime_x_class": chi_square_contingency(
            regime_table,
            name="wall_regime_x_class",
            row_labels=("none", "bid_only", "ask_only", "both"),
            col_labels=classes,
        ),
    }

    conditional_checks = {
        "Down_given_bid_wall": conditional_probability_comparison(
            has_bid, mask_down, wall_name="bid_wall", target_class="Down"
        ),
        "Up_given_ask_wall": conditional_probability_comparison(
            has_ask, mask_up, wall_name="ask_wall", target_class="Up"
        ),
    }

    primary_confidences = [
        contingency_checks["has_bid_wall_x_class"].confidence,
        contingency_checks["has_ask_wall_x_class"].confidence,
        conditional_checks["Down_given_bid_wall"].confidence,
        conditional_checks["Up_given_ask_wall"].confidence,
    ]
    overall_confidence = min(primary_confidences) if primary_confidences else 0.0

    return LiquidityWallValidationReport(
        num_samples=int(labels.size),
        class_counts=class_counts,
        mann_whitney_checks=mw_checks,
        contingency_checks=contingency_checks,
        conditional_checks=conditional_checks,
        overall_confidence=overall_confidence,
    )

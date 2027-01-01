"""Statistical verification runner for BrightnessEntropyHypothesis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from lob_classifier.evaluation.dataset import DatasetSample
from lob_classifier.evaluation.stats import (
    KruskalWallisResult,
    SpearmanResult,
    _confidence_from_p,
    _fmt_confidence,
    _fmt_p,
    holm_bonferroni,
    kruskal_wallis,
    mann_whitney_u,
    spearman_correlation,
)
from lob_classifier.pipeline import LOBClassifierPipeline


@dataclass
class PairwiseMannWhitneyResult:
    """Pairwise Mann-Whitney U result with Holm-Bonferroni adjusted p-value."""

    feature_name: str
    group_a: str
    group_b: str
    a_median: float
    b_median: float
    z_score: float
    p_value_raw: float
    p_value_holm: float
    confidence_holm: float
    roc_auc_b_gt_a: float


@dataclass
class EntropyRocAucResult:
    """ROC-AUC comparison separating ``positive_label`` from ``negative_label``."""

    name: str
    feature_name: str
    positive_label: str
    negative_label: str
    n_pos: int
    n_neg: int
    pos_median: float
    neg_median: float
    roc_auc: float
    z_score: float
    p_value_two_sided: float
    confidence: float


@dataclass
class BrightnessEntropyValidationReport:
    """Consolidated report for all 3 statistical checks of ``BrightnessEntropyHypothesis``."""

    num_samples: int
    class_counts: dict[str, int]
    kruskal_by_feature: dict[str, KruskalWallisResult]
    pairwise_mw_by_feature: dict[str, list[PairwiseMannWhitneyResult]]
    roc_auc_checks: dict[str, EntropyRocAucResult]
    spearman_abs_ret_by_feature: dict[str, SpearmanResult]
    overall_confidence: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return asdict(self)

    def to_markdown(self) -> str:
        """Render all 3 statistical verification sections as Markdown."""
        overall_max_p = max(0.0, 1.0 - self.overall_confidence)
        counts_str = ", ".join(f"{k}={v}" for k, v in self.class_counts.items())
        lines = [
            f"## Brightness Entropy Hypothesis Validation ({self.num_samples} samples: "
            f"{counts_str})",
            "",
            f"**Overall hypothesis confidence (1 - p):** {_fmt_confidence(overall_max_p)}",
            "",
            "### 1a. Kruskal-Wallis H Test (Up vs Flat vs Down)",
            "",
            "| Feature | Up med | Flat med | Down med | H | df | p | Conf (1-p) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, kw in self.kruskal_by_feature.items():
            lines.append(
                f"| {name} | {kw.group_medians.get('Up', 0.0):.4f} "
                f"| {kw.group_medians.get('Flat', 0.0):.4f} "
                f"| {kw.group_medians.get('Down', 0.0):.4f} "
                f"| {kw.h_stat:.2f} | {kw.df} | {_fmt_p(kw.p_value)} "
                f"| {_fmt_confidence(kw.p_value)} |"
            )

        lines.extend(
            [
                "",
                "### 1b. Pairwise Mann-Whitney U (Holm-Bonferroni Adjusted)",
                "",
                "| Feature | Pair (A vs B) | A med | B med | z | p (raw) | p (Holm) "
                "| Conf (1-p) | AUC(B>A) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pairs in self.pairwise_mw_by_feature.values():
            for pw in pairs:
                lines.append(
                    f"| {pw.feature_name} | {pw.group_a} vs {pw.group_b} "
                    f"| {pw.a_median:.4f} | {pw.b_median:.4f} | {pw.z_score:.2f} "
                    f"| {_fmt_p(pw.p_value_raw)} | {_fmt_p(pw.p_value_holm)} "
                    f"| {_fmt_confidence(pw.p_value_holm)} | {pw.roc_auc_b_gt_a:.4f} |"
                )

        lines.extend(
            [
                "",
                "### 2. ROC-AUC Discrimination Checks",
                "",
                "| Check | Feature | Pos vs Neg | Pos med | Neg med "
                "| ROC-AUC | z | p (2-sided) | Conf (1-p) |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rc in self.roc_auc_checks.values():
            lines.append(
                f"| {rc.name} | {rc.feature_name} | {rc.positive_label} vs {rc.negative_label} "
                f"| {rc.pos_median:.4f} | {rc.neg_median:.4f} | {rc.roc_auc:.4f} "
                f"| {rc.z_score:.2f} | {_fmt_p(rc.p_value_two_sided)} "
                f"| {_fmt_confidence(rc.p_value_two_sided)} |"
            )

        lines.extend(
            [
                "",
                "### 3. Spearman Rank Correlation with |r_10s| (|ret_k40_bps|)",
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
        return "\n".join(lines)


def _roc_auc_check(
    name: str,
    feature_name: str,
    pos_values: np.ndarray,
    neg_values: np.ndarray,
    positive_label: str,
    negative_label: str,
) -> EntropyRocAucResult:
    mw = mann_whitney_u(neg_values, pos_values)
    return EntropyRocAucResult(
        name=name,
        feature_name=feature_name,
        positive_label=positive_label,
        negative_label=negative_label,
        n_pos=mw.n_non_flat,
        n_neg=mw.n_flat,
        pos_median=mw.non_flat_median,
        neg_median=mw.flat_median,
        roc_auc=mw.roc_auc_non_flat,
        z_score=-mw.z_score,
        p_value_two_sided=mw.p_value_two_sided,
        confidence=_confidence_from_p(mw.p_value_two_sided),
    )


def verify_brightness_entropy_hypothesis(
    pipeline: LOBClassifierPipeline,
    samples: Sequence[DatasetSample],
    *,
    allow_cache_lookup: bool = False,
) -> BrightnessEntropyValidationReport:
    """Run all 3 statistical checks for ``BrightnessEntropyHypothesis`` over labeled samples."""
    classes = ("Up", "Flat", "Down")
    feature_names = ("entropy_combined", "entropy_bid", "entropy_ask", "entropy_diff_bid_ask")
    labels_list: list[str] = []
    values_by_feature: dict[str, list[float]] = {name: [] for name in feature_names}
    abs_ret_values: dict[str, list[float]] = {name: [] for name in feature_names}
    abs_ret_targets: list[float] = []

    for sample in samples:
        ctx, rejected = pipeline.build_context(
            sample.payload,
            allow_cache_lookup=allow_cache_lookup,
        )
        if rejected is not None:
            continue
        hm = ctx.get("lob_heatmap")
        labels_list.append(sample.target.true_label)
        for name in feature_names:
            val = float(hm[name])
            values_by_feature[name].append(val)
            if sample.target.ret_k40_bps is not None:
                abs_ret_values[name].append(val)
        if sample.target.ret_k40_bps is not None:
            abs_ret_targets.append(abs(float(sample.target.ret_k40_bps)))

    labels = np.asarray(labels_list, dtype=object)
    class_counts = {c: int((labels == c).sum()) for c in classes}
    mask_up = labels == "Up"
    mask_flat = labels == "Flat"
    mask_down = labels == "Down"
    mask_non_flat = ~mask_flat

    kruskal_map: dict[str, KruskalWallisResult] = {}
    pairwise_map: dict[str, list[PairwiseMannWhitneyResult]] = {}
    spearman_map: dict[str, SpearmanResult] = {}
    ret_arr = np.asarray(abs_ret_targets, dtype=np.float64)

    pairs = (
        ("Up", "Flat", mask_up, mask_flat),
        ("Flat", "Down", mask_flat, mask_down),
        ("Up", "Down", mask_up, mask_down),
    )

    for name in feature_names:
        arr = np.asarray(values_by_feature[name], dtype=np.float64)
        kruskal_map[name] = kruskal_wallis(
            {"Up": arr[mask_up], "Flat": arr[mask_flat], "Down": arr[mask_down]},
            feature_name=name,
        )
        raw_mws = [mann_whitney_u(arr[ma], arr[mb]) for _, _, ma, mb in pairs]
        holm_ps = holm_bonferroni([m.p_value_two_sided for m in raw_mws])
        pairwise_map[name] = [
            PairwiseMannWhitneyResult(
                feature_name=name,
                group_a=ga,
                group_b=gb,
                a_median=mw.flat_median,
                b_median=mw.non_flat_median,
                z_score=mw.z_score,
                p_value_raw=mw.p_value_two_sided,
                p_value_holm=hp,
                confidence_holm=_confidence_from_p(hp),
                roc_auc_b_gt_a=mw.roc_auc_non_flat,
            )
            for (ga, gb, _, _), mw, hp in zip(pairs, raw_mws, holm_ps, strict=True)
        ]
        spearman_map[name] = spearman_correlation(
            np.asarray(abs_ret_values[name], dtype=np.float64),
            ret_arr,
        )

    hi_arr = np.asarray(values_by_feature["entropy_combined"], dtype=np.float64)
    hg_arr = np.asarray(values_by_feature["entropy_bid"], dtype=np.float64)
    hr_arr = np.asarray(values_by_feature["entropy_ask"], dtype=np.float64)
    hd_arr = np.asarray(values_by_feature["entropy_diff_bid_ask"], dtype=np.float64)

    roc_checks = {
        "Flat_vs_UpDown_H_I": _roc_auc_check(
            "Flat_vs_UpDown_H_I",
            "entropy_combined",
            hi_arr[mask_flat],
            hi_arr[mask_non_flat],
            "Flat",
            "{Up,Down}",
        ),
        "Flat_vs_UpDown_H_G": _roc_auc_check(
            "Flat_vs_UpDown_H_G",
            "entropy_bid",
            hg_arr[mask_flat],
            hg_arr[mask_non_flat],
            "Flat",
            "{Up,Down}",
        ),
        "Flat_vs_UpDown_H_R": _roc_auc_check(
            "Flat_vs_UpDown_H_R",
            "entropy_ask",
            hr_arr[mask_flat],
            hr_arr[mask_non_flat],
            "Flat",
            "{Up,Down}",
        ),
        "Up_vs_Down_H_G_minus_H_R": _roc_auc_check(
            "Up_vs_Down_H_G_minus_H_R",
            "entropy_diff_bid_ask",
            hd_arr[mask_up],
            hd_arr[mask_down],
            "Up",
            "Down",
        ),
    }

    primary_confidences = [
        kruskal_map["entropy_combined"].confidence,
        kruskal_map["entropy_diff_bid_ask"].confidence,
        roc_checks["Flat_vs_UpDown_H_I"].confidence,
        roc_checks["Up_vs_Down_H_G_minus_H_R"].confidence,
    ]
    overall_confidence = min(primary_confidences) if primary_confidences else 0.0

    return BrightnessEntropyValidationReport(
        num_samples=int(labels.size),
        class_counts=class_counts,
        kruskal_by_feature=kruskal_map,
        pairwise_mw_by_feature=pairwise_map,
        roc_auc_checks=roc_checks,
        spearman_abs_ret_by_feature=spearman_map,
        overall_confidence=overall_confidence,
    )

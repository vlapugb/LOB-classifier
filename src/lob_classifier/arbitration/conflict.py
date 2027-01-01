"""Inter-hypothesis conflict detection using weighted disagreement and JS divergence."""

from __future__ import annotations

import math

from lob_classifier.domain import (
    CalibratedHypothesisOutput,
    ConflictConfig,
    ConflictReport,
    LabelSpace,
)


def compute_weighted_distribution(
    calibrated: list[CalibratedHypothesisOutput], label_space: LabelSpace
) -> tuple[dict[str, float], list[CalibratedHypothesisOutput], float]:
    """Compute weight-averaged probabilities across positive-weight calibrated outputs."""
    positive = [item for item in calibrated if math.isfinite(item.weight) and item.weight > 0.0]
    total_weight = sum(item.weight for item in positive)
    if total_weight <= 0.0:
        return label_space.uniform_distribution(), [], 0.0

    avg_probs = dict.fromkeys(label_space.classes, 0.0)
    for item in positive:
        norm_weight = item.weight / total_weight
        for label in label_space.classes:
            avg_probs[label] += norm_weight * item.probabilities[label]
    return avg_probs, positive, total_weight


def top_label_and_margin(
    probabilities: dict[str, float], label_space: LabelSpace
) -> tuple[str, float, float]:
    """Return (top1_label, top1_prob, top1_top2_margin) with deterministic tie-breaking."""
    ranked = sorted(
        ((label, probabilities[label]) for label in label_space.classes),
        key=lambda pair: pair[1],
        reverse=True,
    )
    top_label, top_prob = ranked[0]
    margin = top_prob - ranked[1][1] if len(ranked) >= 2 else top_prob
    return top_label, top_prob, margin


def _shannon_entropy(probabilities: dict[str, float], classes: tuple[str, ...]) -> float:
    entropy = 0.0
    for label in classes:
        prob = probabilities[label]
        if prob > 0.0:
            entropy -= prob * math.log(prob)
    return entropy


class ConflictAnalyzer:
    """Evaluates disagreement ratio and normalized JS divergence across hypotheses."""

    def __init__(self, config: ConflictConfig) -> None:
        self.config = config

    def analyze(
        self, calibrated: list[CalibratedHypothesisOutput], label_space: LabelSpace
    ) -> ConflictReport:
        """Analyze conflict metrics for the provided active calibrated outputs."""
        if not calibrated:
            return ConflictReport(
                has_conflict=False,
                disagreement_ratio=0.0,
                js_divergence=0.0,
                top1_top2_margin=0.0,
                conflicting_hypotheses=(),
                details="No active hypotheses.",
            )

        if len(calibrated) == 1:
            _, _, margin = top_label_and_margin(calibrated[0].probabilities, label_space)
            return ConflictReport(
                has_conflict=False,
                disagreement_ratio=0.0,
                js_divergence=0.0,
                top1_top2_margin=margin,
                conflicting_hypotheses=(),
                details="Single active hypothesis.",
            )

        avg_probs, positive, total_weight = compute_weighted_distribution(calibrated, label_space)
        if not positive:
            return ConflictReport(
                has_conflict=False,
                disagreement_ratio=0.0,
                js_divergence=0.0,
                top1_top2_margin=0.0,
                conflicting_hypotheses=(),
                details="No positive-weight active hypotheses.",
            )

        top1_label, _, margin = top_label_and_margin(avg_probs, label_space)
        conflicting = [item for item in positive if item.top_label != top1_label]
        disagreement_weight = sum(item.weight for item in conflicting)
        disagreement_ratio = disagreement_weight / total_weight
        conflicting_names = tuple(item.output.name for item in conflicting)

        if label_space.size <= 1:
            js_divergence = 0.0
        else:
            avg_entropy = _shannon_entropy(avg_probs, label_space.classes)
            weighted_entropy = sum(
                (item.weight / total_weight)
                * _shannon_entropy(item.probabilities, label_space.classes)
                for item in positive
            )
            raw_jsd = avg_entropy - weighted_entropy
            normalized_jsd = raw_jsd / math.log(label_space.size)
            js_divergence = min(1.0, max(0.0, normalized_jsd))

        has_conflict = (
            disagreement_ratio > self.config.max_disagreement_ratio
            or js_divergence > self.config.max_js_divergence
        )
        details = (
            f"disagreement_ratio={disagreement_ratio:.4f}, "
            f"js_divergence={js_divergence:.4f}, "
            f"margin={margin:.4f}"
        )
        if conflicting_names:
            details += f", conflicting={','.join(conflicting_names)}"

        return ConflictReport(
            has_conflict=has_conflict,
            disagreement_ratio=disagreement_ratio,
            js_divergence=js_divergence,
            top1_top2_margin=margin,
            conflicting_hypotheses=conflicting_names,
            details=details,
        )

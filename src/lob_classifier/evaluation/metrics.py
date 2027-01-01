"""Classification, calibration, latency, return, and agreement metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from lob_classifier.domain.labels import LabelSpace


@dataclass
class PredictionRecord:
    """Normalized prediction record consumed by metric aggregation."""

    true_label: str
    pred_label: str
    abstained: bool
    probabilities: dict[str, float] | None = None
    latency_ms: float = 0.0
    ret_bps: float | None = None
    error: bool = False
    skipped: bool = False


@dataclass
class ClassifierMetrics:
    """Aggregate evaluation metrics for a single hypothesis or ensemble."""

    name: str
    total_samples: int
    decided_samples: int
    abstained_samples: int
    error_samples: int
    skipped_samples: int
    coverage: float
    accuracy: float
    selective_accuracy: float
    macro_f1: float
    per_class_precision: dict[str, float]
    per_class_recall: dict[str, float]
    brier_score: float | None
    mean_latency_ms: float
    p95_latency_ms: float
    mean_ret_bps_by_pred: dict[str, float]


def compute_classifier_metrics(
    name: str,
    records: Sequence[PredictionRecord],
    label_space: LabelSpace,
) -> ClassifierMetrics:
    """Compute classification, calibration, latency, and realized-return metrics."""
    total_samples = len(records)
    error_samples = sum(1 for r in records if r.error)
    skipped_samples = sum(1 for r in records if r.skipped and not r.error)
    abstained_samples = sum(1 for r in records if r.abstained and not r.error and not r.skipped)
    decided = [r for r in records if not r.abstained and not r.error and not r.skipped]
    decided_samples = len(decided)

    coverage = decided_samples / total_samples if total_samples > 0 else 0.0
    correct = sum(1 for r in decided if r.pred_label == r.true_label)
    accuracy = correct / total_samples if total_samples > 0 else 0.0
    selective_accuracy = correct / decided_samples if decided_samples > 0 else 0.0

    per_class_precision: dict[str, float] = {}
    per_class_recall: dict[str, float] = {}
    f1_scores: list[float] = []

    for cls in label_space.classes:
        tp = sum(1 for r in decided if r.true_label == cls and r.pred_label == cls)
        fp = sum(1 for r in decided if r.true_label != cls and r.pred_label == cls)
        total_true = sum(1 for r in records if r.true_label == cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / total_true if total_true > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class_precision[cls] = precision
        per_class_recall[cls] = recall
        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

    brier_values: list[float] = []
    for r in records:
        if r.probabilities is None or not label_space.contains(r.true_label):
            continue
        score = sum(
            (r.probabilities.get(cls, 0.0) - (1.0 if r.true_label == cls else 0.0)) ** 2
            for cls in label_space.classes
        )
        brier_values.append(score)
    brier_score = float(sum(brier_values) / len(brier_values)) if brier_values else None

    if records:
        latencies = np.asarray([r.latency_ms for r in records], dtype=np.float64)
        mean_latency_ms = float(np.mean(latencies))
        p95_latency_ms = float(np.percentile(latencies, 95))
    else:
        mean_latency_ms = 0.0
        p95_latency_ms = 0.0

    ret_buckets: dict[str, list[float]] = {}
    for r in decided:
        if r.ret_bps is None:
            continue
        ret_buckets.setdefault(r.pred_label, []).append(float(r.ret_bps))

    ordered_labels = [cls for cls in label_space.classes if cls in ret_buckets]
    extra_labels = sorted(label for label in ret_buckets if label not in label_space.classes)
    mean_ret_bps_by_pred = {
        label: float(sum(ret_buckets[label]) / len(ret_buckets[label]))
        for label in (*ordered_labels, *extra_labels)
    }

    return ClassifierMetrics(
        name=name,
        total_samples=total_samples,
        decided_samples=decided_samples,
        abstained_samples=abstained_samples,
        error_samples=error_samples,
        skipped_samples=skipped_samples,
        coverage=coverage,
        accuracy=accuracy,
        selective_accuracy=selective_accuracy,
        macro_f1=macro_f1,
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall,
        brier_score=brier_score,
        mean_latency_ms=mean_latency_ms,
        p95_latency_ms=p95_latency_ms,
        mean_ret_bps_by_pred=mean_ret_bps_by_pred,
    )


def compute_agreement_matrix(
    predictions_by_source: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, float]]:
    """Compute pairwise exact label match fractions across prediction sources."""
    sources = list(predictions_by_source.keys())
    lengths = {len(predictions_by_source[src]) for src in sources}
    if len(lengths) > 1:
        raise ValueError(f"All prediction sequences must have equal length, got {sorted(lengths)}")

    n = next(iter(lengths), 0)
    matrix: dict[str, dict[str, float]] = {}
    for src_a in sources:
        seq_a = predictions_by_source[src_a]
        row: dict[str, float] = {}
        for src_b in sources:
            if n == 0:
                row[src_b] = 0.0
            else:
                seq_b = predictions_by_source[src_b]
                matches = sum(1 for a, b in zip(seq_a, seq_b, strict=True) if a == b)
                row[src_b] = matches / n
        matrix[src_a] = row
    return matrix

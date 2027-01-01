"""Comparative hypothesis and cascade evaluation runner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from lob_classifier.domain.labels import LabelSpace
from lob_classifier.domain.models import (
    CalibratedHypothesisOutput,
    DecisionStatus,
    ExecutionMode,
    HypothesisOutput,
    HypothesisStatus,
)
from lob_classifier.evaluation.dataset import DatasetSample
from lob_classifier.evaluation.metrics import (
    ClassifierMetrics,
    PredictionRecord,
    compute_agreement_matrix,
    compute_classifier_metrics,
)
from lob_classifier.pipeline import LOBClassifierPipeline


@dataclass
class CascadeComparison:
    """Comparison summary between ``FULL_EVAL`` and ``CASCADE`` execution modes."""

    full_mean_latency_ms: float
    cascade_mean_latency_ms: float
    speedup_ratio: float
    early_exit_rate: float
    full_accuracy: float
    cascade_accuracy: float
    accuracy_delta: float
    full_coverage: float
    cascade_coverage: float


def _argmax_label(scores: Mapping[str, float]) -> str:
    return max(scores.items(), key=lambda item: item[1])[0]


def _hypothesis_output_to_record(
    output: HypothesisOutput | None,
    calibrated: CalibratedHypothesisOutput | None,
    *,
    true_label: str,
    ret_bps: float | None,
    decision_status: DecisionStatus,
    label_space: LabelSpace,
) -> PredictionRecord:
    if output is None:
        return PredictionRecord(
            true_label=true_label,
            pred_label=label_space.unknown_label,
            abstained=True,
            probabilities=None,
            latency_ms=0.0,
            ret_bps=ret_bps,
            error=decision_status == DecisionStatus.ERROR,
            skipped=decision_status == DecisionStatus.REJECTED_QUALITY,
        )

    if output.status == HypothesisStatus.OK:
        probabilities: dict[str, float] | None = None
        if calibrated is not None and calibrated.probabilities:
            probabilities = dict(calibrated.probabilities)
            pred_label = calibrated.top_label
        elif output.raw_scores:
            try:
                probabilities = label_space.normalize_scores(output.raw_scores)
                pred_label = _argmax_label(probabilities)
            except ValueError:
                pred_label = _argmax_label(output.raw_scores)
        else:
            return PredictionRecord(
                true_label=true_label,
                pred_label=label_space.unknown_label,
                abstained=True,
                probabilities=None,
                latency_ms=output.latency_ms,
                ret_bps=ret_bps,
            )
        return PredictionRecord(
            true_label=true_label,
            pred_label=pred_label,
            abstained=False,
            probabilities=probabilities,
            latency_ms=output.latency_ms,
            ret_bps=ret_bps,
        )

    if output.status == HypothesisStatus.ABSTAIN:
        return PredictionRecord(
            true_label=true_label,
            pred_label=label_space.unknown_label,
            abstained=True,
            probabilities=None,
            latency_ms=output.latency_ms,
            ret_bps=ret_bps,
        )

    if output.status in (HypothesisStatus.ERROR, HypothesisStatus.TIMEOUT):
        return PredictionRecord(
            true_label=true_label,
            pred_label=label_space.unknown_label,
            abstained=True,
            probabilities=None,
            latency_ms=output.latency_ms,
            ret_bps=ret_bps,
            error=True,
        )

    return PredictionRecord(
        true_label=true_label,
        pred_label=label_space.unknown_label,
        abstained=True,
        probabilities=None,
        latency_ms=output.latency_ms,
        ret_bps=ret_bps,
        skipped=True,
    )


def _format_brier(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


def _format_ret_map(values: Mapping[str, float]) -> str:
    if not values:
        return "n/a"
    return ", ".join(f"{label}: {val:+.2f}" for label, val in values.items())


@dataclass
class EvaluationReport:
    """Structured evaluation results for hypotheses, ensemble, and optional cascade."""

    num_samples: int
    ensemble_metrics: ClassifierMetrics
    hypothesis_metrics: dict[str, ClassifierMetrics]
    agreement_matrix: dict[str, dict[str, float]]
    cascade_comparison: CascadeComparison | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report into a JSON-compatible dictionary."""
        return asdict(self)

    def to_markdown(self) -> str:
        """Render the evaluation report as clean Markdown tables."""
        lines: list[str] = [
            f"## Evaluation Report ({self.num_samples} samples)",
            "",
            "| Source | Accuracy | Sel.Acc | Coverage | Macro-F1 | Brier "
            "| Mean ms | P95 ms | Mean ret (bps) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]

        rows = [*self.hypothesis_metrics.values(), self.ensemble_metrics]
        for metrics in rows:
            lines.append(
                f"| {metrics.name} "
                f"| {metrics.accuracy:.4f} "
                f"| {metrics.selective_accuracy:.4f} "
                f"| {metrics.coverage:.4f} "
                f"| {metrics.macro_f1:.4f} "
                f"| {_format_brier(metrics.brier_score)} "
                f"| {metrics.mean_latency_ms:.2f} "
                f"| {metrics.p95_latency_ms:.2f} "
                f"| {_format_ret_map(metrics.mean_ret_bps_by_pred)} |"
            )

        if self.cascade_comparison is not None:
            cc = self.cascade_comparison
            lines.extend(
                [
                    "",
                    "### Cascade Comparison",
                    "",
                    f"- Full mean latency: {cc.full_mean_latency_ms:.2f} ms",
                    f"- Cascade mean latency: {cc.cascade_mean_latency_ms:.2f} ms",
                    f"- Speedup ratio: {cc.speedup_ratio:.2f}x",
                    f"- Early exit rate: {cc.early_exit_rate:.4f}",
                    f"- Full accuracy / coverage: {cc.full_accuracy:.4f} / {cc.full_coverage:.4f}",
                    f"- Cascade accuracy / coverage: "
                    f"{cc.cascade_accuracy:.4f} / {cc.cascade_coverage:.4f}",
                    f"- Accuracy delta (cascade - full): {cc.accuracy_delta:+.4f}",
                ]
            )

        if self.agreement_matrix:
            sources = list(self.agreement_matrix.keys())
            header = "| Source | " + " | ".join(sources) + " |"
            sep = "| --- | " + " | ".join("---:" for _ in sources) + " |"
            lines.extend(["", "### Agreement Matrix", "", header, sep])
            for src in sources:
                vals = " | ".join(f"{self.agreement_matrix[src][other]:.2f}" for other in sources)
                lines.append(f"| {src} | {vals} |")

        return "\n".join(lines)


class EvaluationRunner:
    """Benchmarks every hypothesis alongside the ensemble and compares cascade mode."""

    def __init__(self, pipeline: LOBClassifierPipeline) -> None:
        self.pipeline = pipeline

    def evaluate(
        self,
        samples: Sequence[DatasetSample],
        *,
        compare_cascade: bool = True,
        allow_cache_lookup: bool = False,
    ) -> EvaluationReport:
        """Run ``FULL_EVAL`` across all samples and optionally compare against ``CASCADE``."""
        label_space = self.pipeline.label_space
        hypothesis_names = [h.name for h in self.pipeline.hypotheses]

        ensemble_records: list[PredictionRecord] = []
        hypothesis_records: dict[str, list[PredictionRecord]] = {
            name: [] for name in hypothesis_names
        }
        predictions_by_source: dict[str, list[str]] = {name: [] for name in hypothesis_names}
        predictions_by_source["ensemble"] = []

        for sample in samples:
            result = self.pipeline.classify(
                sample.payload,
                mode=ExecutionMode.FULL_EVAL,
                allow_cache_lookup=allow_cache_lookup,
            )
            true_label = sample.target.true_label
            ret_bps = sample.target.ret_k40_bps

            ensemble_records.append(
                PredictionRecord(
                    true_label=true_label,
                    pred_label=result.decision.label,
                    abstained=result.decision.is_abstained,
                    probabilities=(
                        dict(result.decision.probabilities)
                        if result.decision.probabilities
                        else None
                    ),
                    latency_ms=result.trace.total_latency_ms,
                    ret_bps=ret_bps,
                    error=result.decision.status == DecisionStatus.ERROR,
                )
            )
            predictions_by_source["ensemble"].append(result.decision.label)

            raw_by_name = {out.name: out for out in result.trace.hypothesis_outputs}
            cal_by_name = {cal.output.name: cal for cal in result.trace.calibrated_outputs}

            for name in hypothesis_names:
                record = _hypothesis_output_to_record(
                    raw_by_name.get(name),
                    cal_by_name.get(name),
                    true_label=true_label,
                    ret_bps=ret_bps,
                    decision_status=result.decision.status,
                    label_space=label_space,
                )
                hypothesis_records[name].append(record)
                predictions_by_source[name].append(record.pred_label)

        ensemble_metrics = compute_classifier_metrics("ensemble", ensemble_records, label_space)
        hypothesis_metrics = {
            name: compute_classifier_metrics(name, records, label_space)
            for name, records in hypothesis_records.items()
        }
        agreement_matrix = compute_agreement_matrix(predictions_by_source)

        cascade_comparison: CascadeComparison | None = None
        if compare_cascade:
            cascade_records: list[PredictionRecord] = []
            early_exits = 0
            for sample in samples:
                c_result = self.pipeline.classify(
                    sample.payload,
                    mode=ExecutionMode.CASCADE,
                    allow_cache_lookup=allow_cache_lookup,
                )
                if c_result.trace.early_exit.triggered:
                    early_exits += 1
                cascade_records.append(
                    PredictionRecord(
                        true_label=sample.target.true_label,
                        pred_label=c_result.decision.label,
                        abstained=c_result.decision.is_abstained,
                        probabilities=(
                            dict(c_result.decision.probabilities)
                            if c_result.decision.probabilities
                            else None
                        ),
                        latency_ms=c_result.trace.total_latency_ms,
                        ret_bps=sample.target.ret_k40_bps,
                        error=c_result.decision.status == DecisionStatus.ERROR,
                    )
                )

            cascade_metrics = compute_classifier_metrics(
                "ensemble_cascade", cascade_records, label_space
            )
            full_lat = ensemble_metrics.mean_latency_ms
            casc_lat = cascade_metrics.mean_latency_ms
            speedup = full_lat / casc_lat if casc_lat > 0.0 else 0.0
            early_exit_rate = early_exits / len(samples) if samples else 0.0
            cascade_comparison = CascadeComparison(
                full_mean_latency_ms=full_lat,
                cascade_mean_latency_ms=casc_lat,
                speedup_ratio=speedup,
                early_exit_rate=early_exit_rate,
                full_accuracy=ensemble_metrics.accuracy,
                cascade_accuracy=cascade_metrics.accuracy,
                accuracy_delta=cascade_metrics.accuracy - ensemble_metrics.accuracy,
                full_coverage=ensemble_metrics.coverage,
                cascade_coverage=cascade_metrics.coverage,
            )

        return EvaluationReport(
            num_samples=len(samples),
            ensemble_metrics=ensemble_metrics,
            hypothesis_metrics=hypothesis_metrics,
            agreement_matrix=agreement_matrix,
            cascade_comparison=cascade_comparison,
        )

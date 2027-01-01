"""Evaluation utilities: loader, synthetic generator, metrics, stats, and runner."""

from lob_classifier.evaluation.dataset import DatasetSample, ManifestDatasetLoader, TargetInfo
from lob_classifier.evaluation.metrics import (
    ClassifierMetrics,
    PredictionRecord,
    compute_agreement_matrix,
    compute_classifier_metrics,
)
from lob_classifier.evaluation.runner import (
    CascadeComparison,
    EvaluationReport,
    EvaluationRunner,
)
from lob_classifier.evaluation.stats import (
    ConditionalProbabilityResult,
    ContingencyChiSquareResult,
    KruskalWallisResult,
    MannWhitneyResult,
    QuartileChiSquareResult,
    SpearmanResult,
    chi_square_2x2,
    chi_square_contingency,
    conditional_probability_comparison,
    holm_bonferroni,
    kruskal_wallis,
    mann_whitney_u,
    quartile_flat_chi_square,
    rankdata_average,
    spearman_correlation,
)
from lob_classifier.evaluation.synthetic import SyntheticLOBHeatmapGenerator
from lob_classifier.evaluation.verify_brightness_entropy import (
    BrightnessEntropyValidationReport,
    EntropyRocAucResult,
    PairwiseMannWhitneyResult,
    verify_brightness_entropy_hypothesis,
)

__all__ = [
    "BrightnessEntropyValidationReport",
    "CascadeComparison",
    "ClassifierMetrics",
    "ConditionalProbabilityResult",
    "ContingencyChiSquareResult",
    "DatasetSample",
    "EntropyRocAucResult",
    "EvaluationReport",
    "EvaluationRunner",
    "KruskalWallisResult",
    "ManifestDatasetLoader",
    "MannWhitneyResult",
    "PairwiseMannWhitneyResult",
    "PredictionRecord",
    "QuartileChiSquareResult",
    "SpearmanResult",
    "SyntheticLOBHeatmapGenerator",
    "TargetInfo",
    "chi_square_2x2",
    "chi_square_contingency",
    "compute_agreement_matrix",
    "compute_classifier_metrics",
    "conditional_probability_comparison",
    "holm_bonferroni",
    "kruskal_wallis",
    "mann_whitney_u",
    "quartile_flat_chi_square",
    "rankdata_average",
    "spearman_correlation",
    "verify_brightness_entropy_hypothesis",
]

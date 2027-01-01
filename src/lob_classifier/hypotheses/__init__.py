"""Tiered hypothesis registry, executor, and Flat activity hypothesis."""

from lob_classifier.hypotheses.base import BaseHypothesis, abstain_output, ok_output
from lob_classifier.hypotheses.executor import EarlyExitPolicy, StageExecutor
from lob_classifier.hypotheses.flat_activity import (
    FlatActivityHypothesis,
    extract_flat_activity_features,
)
from lob_classifier.hypotheses.registry import (
    HypothesisRegistry,
    default_registry,
    register_hypothesis,
)

__all__ = [
    "BaseHypothesis",
    "EarlyExitPolicy",
    "FlatActivityHypothesis",
    "HypothesisRegistry",
    "StageExecutor",
    "abstain_output",
    "default_registry",
    "extract_flat_activity_features",
    "ok_output",
    "register_hypothesis",
]

"""Tiered hypothesis registry and executor framework."""

from lob_classifier.hypotheses.base import BaseHypothesis, abstain_output, ok_output
from lob_classifier.hypotheses.executor import EarlyExitPolicy, StageExecutor
from lob_classifier.hypotheses.registry import (
    HypothesisRegistry,
    default_registry,
    register_hypothesis,
)

__all__ = [
    "BaseHypothesis",
    "EarlyExitPolicy",
    "HypothesisRegistry",
    "StageExecutor",
    "abstain_output",
    "default_registry",
    "ok_output",
    "register_hypothesis",
]

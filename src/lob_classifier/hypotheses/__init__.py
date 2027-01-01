"""Tiered hypothesis registry, executor, and brightness entropy hypothesis."""

from lob_classifier.hypotheses.base import BaseHypothesis, abstain_output, ok_output
from lob_classifier.hypotheses.brightness_entropy import (
    BrightnessEntropyHypothesis,
    extract_brightness_entropy_vector,
)
from lob_classifier.hypotheses.executor import EarlyExitPolicy, StageExecutor
from lob_classifier.hypotheses.registry import (
    HypothesisRegistry,
    default_registry,
    register_hypothesis,
)

__all__ = [
    "BaseHypothesis",
    "BrightnessEntropyHypothesis",
    "EarlyExitPolicy",
    "HypothesisRegistry",
    "StageExecutor",
    "abstain_output",
    "default_registry",
    "extract_brightness_entropy_vector",
    "ok_output",
    "register_hypothesis",
]

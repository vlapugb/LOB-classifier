"""Abstract base class and output helpers for LOB classification hypotheses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from lob_classifier.domain import (
    HypothesisOutput,
    HypothesisStatus,
    HypothesisTier,
    LabelSpace,
)
from lob_classifier.features import FeatureContext


class BaseHypothesis(ABC):
    """Base contract implemented by all tiered LOB classification hypotheses."""

    name: str = "base"
    version: str = "1.0.0"
    tier: HypothesisTier = HypothesisTier.TIER_1_HEURISTIC
    required_features: tuple[str, ...] = ()

    def __init__(self, name: str | None = None, **params: Any) -> None:
        if name is not None:
            self.name = name
        self.params: dict[str, Any] = dict(params)

    @abstractmethod
    def predict(self, ctx: FeatureContext, label_space: LabelSpace) -> HypothesisOutput:
        """Compute a raw uncalibrated prediction for the given feature context."""


def ok_output(
    hypothesis: BaseHypothesis,
    raw_scores: dict[str, float],
    confidence: float,
    signals: dict[str, Any] | None = None,
    reason: str = "",
    latency_ms: float = 0.0,
) -> HypothesisOutput:
    """Build an OK HypothesisOutput for a hypothesis."""
    clamped_confidence = float(min(1.0, max(0.0, confidence)))
    return HypothesisOutput(
        name=hypothesis.name,
        version=hypothesis.version,
        tier=hypothesis.tier,
        status=HypothesisStatus.OK,
        raw_scores=dict(raw_scores),
        confidence=clamped_confidence,
        latency_ms=float(latency_ms),
        signals=dict(signals) if signals is not None else {},
        reason=reason,
    )


def abstain_output(
    hypothesis: BaseHypothesis,
    reason: str,
    signals: dict[str, Any] | None = None,
    latency_ms: float = 0.0,
) -> HypothesisOutput:
    """Build an ABSTAIN HypothesisOutput for a hypothesis."""
    return HypothesisOutput(
        name=hypothesis.name,
        version=hypothesis.version,
        tier=hypothesis.tier,
        status=HypothesisStatus.ABSTAIN,
        raw_scores={},
        confidence=0.0,
        latency_ms=float(latency_ms),
        signals=dict(signals) if signals is not None else {},
        reason=reason,
    )

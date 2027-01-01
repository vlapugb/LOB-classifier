"""Pluggable arbitration strategies combining calibrated hypothesis outputs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from lob_classifier.arbitration.conflict import (
    compute_weighted_distribution,
    top_label_and_margin,
)
from lob_classifier.domain import (
    ArbitrationConfig,
    ArbitrationStrategyType,
    CalibratedHypothesisOutput,
    LabelSpace,
)


@dataclass
class ArbitrationProposal:
    """Candidate decision emitted by an arbitration strategy prior to gating."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    margin: float
    has_consensus: bool = True
    reason: str = ""


def _empty_proposal(label_space: LabelSpace) -> ArbitrationProposal:
    return ArbitrationProposal(
        label=label_space.unknown_label,
        confidence=0.0,
        probabilities=label_space.uniform_distribution(),
        margin=0.0,
        has_consensus=False,
        reason="No active hypotheses.",
    )


def _validate_unit_threshold(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
    return parsed


@runtime_checkable
class Arbitrator(Protocol):
    """Protocol for aggregating calibrated hypothesis outputs into a proposal."""

    def aggregate(
        self, calibrated: list[CalibratedHypothesisOutput], label_space: LabelSpace
    ) -> ArbitrationProposal:
        """Aggregate calibrated hypothesis outputs into an ArbitrationProposal."""


class WeightedVotingArbitrator:
    """Combines hypotheses via weight-averaged probability distributions."""

    def aggregate(
        self, calibrated: list[CalibratedHypothesisOutput], label_space: LabelSpace
    ) -> ArbitrationProposal:
        """Return the weighted-average probability proposal across active hypotheses."""
        avg_probs, positive, _ = compute_weighted_distribution(calibrated, label_space)
        if not positive:
            return _empty_proposal(label_space)

        top_label, top_prob, margin = top_label_and_margin(avg_probs, label_space)
        return ArbitrationProposal(
            label=top_label,
            confidence=top_prob,
            probabilities=avg_probs,
            margin=margin,
            has_consensus=True,
            reason="Weighted voting aggregation.",
        )


class PriorityCascadeArbitrator:
    """Selects the weighted vote of the highest tier exceeding min_confidence."""

    def __init__(self, min_confidence: float = 0.60) -> None:
        self.min_confidence = _validate_unit_threshold(min_confidence, "min_confidence")

    def aggregate(
        self, calibrated: list[CalibratedHypothesisOutput], label_space: LabelSpace
    ) -> ArbitrationProposal:
        """Evaluate tiers from highest to lowest and fall back to global weighted vote."""
        avg_probs, positive, _ = compute_weighted_distribution(calibrated, label_space)
        if not positive:
            return _empty_proposal(label_space)

        by_tier: dict[int, list[CalibratedHypothesisOutput]] = {}
        for item in positive:
            by_tier.setdefault(int(item.output.tier), []).append(item)

        for tier in sorted(by_tier.keys(), reverse=True):
            tier_probs, _, _ = compute_weighted_distribution(by_tier[tier], label_space)
            top_label, top_prob, margin = top_label_and_margin(tier_probs, label_space)
            if top_prob >= self.min_confidence:
                return ArbitrationProposal(
                    label=top_label,
                    confidence=top_prob,
                    probabilities=tier_probs,
                    margin=margin,
                    has_consensus=True,
                    reason=(
                        f"Selected tier {tier} with confidence {top_prob:.3f} "
                        f">= {self.min_confidence:.3f}."
                    ),
                )

        top_label, top_prob, margin = top_label_and_margin(avg_probs, label_space)
        return ArbitrationProposal(
            label=top_label,
            confidence=top_prob,
            probabilities=avg_probs,
            margin=margin,
            has_consensus=True,
            reason="No tier met confidence threshold; fallback to global weighted vote.",
        )


class ConsensusArbitrator:
    """Weighted voting strategy that requires minimum weighted agreement for top label."""

    def __init__(self, min_agreement: float = 0.60) -> None:
        self.min_agreement = _validate_unit_threshold(min_agreement, "min_agreement")

    def aggregate(
        self, calibrated: list[CalibratedHypothesisOutput], label_space: LabelSpace
    ) -> ArbitrationProposal:
        """Aggregate with weighted voting and flag lack of consensus if below threshold."""
        avg_probs, positive, total_weight = compute_weighted_distribution(calibrated, label_space)
        if not positive:
            return _empty_proposal(label_space)

        top_label, top_prob, margin = top_label_and_margin(avg_probs, label_space)
        agreement_weight = sum(item.weight for item in positive if item.top_label == top_label)
        agreement_ratio = agreement_weight / total_weight

        if agreement_ratio < self.min_agreement:
            return ArbitrationProposal(
                label=top_label,
                confidence=top_prob,
                probabilities=avg_probs,
                margin=margin,
                has_consensus=False,
                reason=(
                    f"Weighted agreement {agreement_ratio:.3f} for {top_label!r} is below "
                    f"min_agreement={self.min_agreement:.3f}."
                ),
            )

        return ArbitrationProposal(
            label=top_label,
            confidence=top_prob,
            probabilities=avg_probs,
            margin=margin,
            has_consensus=True,
            reason=(
                f"Consensus reached for {top_label!r} with weighted agreement "
                f"{agreement_ratio:.3f}."
            ),
        )


def build_arbitrator(config: ArbitrationConfig) -> Arbitrator:
    """Instantiate an Arbitrator matching the configured strategy."""
    if config.strategy == ArbitrationStrategyType.WEIGHTED_VOTING:
        return WeightedVotingArbitrator()
    if config.strategy == ArbitrationStrategyType.PRIORITY_CASCADE:
        return PriorityCascadeArbitrator(min_confidence=config.priority_min_confidence)
    if config.strategy == ArbitrationStrategyType.CONSENSUS:
        return ConsensusArbitrator(min_agreement=config.consensus_min_agreement)
    raise ValueError(f"Unsupported arbitration strategy: {config.strategy!r}")

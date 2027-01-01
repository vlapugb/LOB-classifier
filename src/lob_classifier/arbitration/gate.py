"""Decision gating with abstention policies and end-to-end arbitration stage."""

from __future__ import annotations

import math

from lob_classifier.arbitration.calibration import IdentityCalibrator, ScoreCalibrator
from lob_classifier.arbitration.conflict import (
    ConflictAnalyzer,
    compute_weighted_distribution,
    top_label_and_margin,
)
from lob_classifier.arbitration.strategies import ArbitrationProposal, build_arbitrator
from lob_classifier.domain import (
    ArbitrationConfig,
    CalibratedHypothesisOutput,
    ConflictConfig,
    ConflictPolicy,
    ConflictReport,
    Decision,
    DecisionStatus,
    GateConfig,
    HypothesisOutput,
    HypothesisStatus,
    LabelSpace,
)


class DecisionGate:
    """Enforces active-count, consensus, conflict policy, confidence, and margin gates."""

    def __init__(self, gate_config: GateConfig, conflict_config: ConflictConfig) -> None:
        self.gate_config = gate_config
        self.conflict_config = conflict_config

    def _abstain(
        self,
        probabilities: dict[str, float],
        confidence: float,
        reason: str,
        conflict: ConflictReport,
        active_count: int,
        label_space: LabelSpace,
    ) -> Decision:
        return Decision(
            label=label_space.unknown_label,
            confidence=confidence,
            probabilities=probabilities,
            status=DecisionStatus.ABSTAINED,
            reason=reason,
            conflict=conflict,
            active_hypotheses=active_count,
        )

    def decide(
        self,
        proposal: ArbitrationProposal,
        conflict: ConflictReport,
        calibrated: list[CalibratedHypothesisOutput],
        label_space: LabelSpace,
    ) -> Decision:
        """Emit DECIDED when all quality gates pass; otherwise ABSTAINED."""
        active_count = len(calibrated)
        if active_count < self.gate_config.min_active_hypotheses:
            return self._abstain(
                probabilities=proposal.probabilities,
                confidence=proposal.confidence,
                reason=(
                    f"Active hypotheses ({active_count}) below required minimum "
                    f"({self.gate_config.min_active_hypotheses})."
                ),
                conflict=conflict,
                active_count=active_count,
                label_space=label_space,
            )

        if not proposal.has_consensus:
            return self._abstain(
                probabilities=proposal.probabilities,
                confidence=proposal.confidence,
                reason=proposal.reason or "Arbitration did not reach consensus.",
                conflict=conflict,
                active_count=active_count,
                label_space=label_space,
            )

        label = proposal.label
        confidence = proposal.confidence
        probabilities = proposal.probabilities
        margin = proposal.margin
        notes: list[str] = [proposal.reason] if proposal.reason else []

        if conflict.has_conflict:
            policy = self.conflict_config.policy
            if policy == ConflictPolicy.ABSTAIN:
                return self._abstain(
                    probabilities=probabilities,
                    confidence=confidence,
                    reason=f"Abstained due to hypothesis conflict: {conflict.details}",
                    conflict=conflict,
                    active_count=active_count,
                    label_space=label_space,
                )
            if policy == ConflictPolicy.PREFER_HIGHEST_TIER:
                highest_tier = max(int(item.output.tier) for item in calibrated)
                tier_items = [
                    item for item in calibrated if int(item.output.tier) == highest_tier
                ]
                tier_probs, positive, _ = compute_weighted_distribution(tier_items, label_space)
                if positive:
                    label, confidence, margin = top_label_and_margin(tier_probs, label_space)
                    probabilities = tier_probs
                    notes.append(
                        f"Conflict resolved by preferring highest tier {highest_tier}."
                    )
            elif policy == ConflictPolicy.FALLBACK_WEIGHTED:
                notes.append(
                    f"Conflict detected ({conflict.details}); falling back to weighted vote."
                )

        if confidence < self.gate_config.min_confidence:
            return self._abstain(
                probabilities=probabilities,
                confidence=confidence,
                reason=(
                    f"Top confidence {confidence:.4f} below min_confidence="
                    f"{self.gate_config.min_confidence:.4f}."
                ),
                conflict=conflict,
                active_count=active_count,
                label_space=label_space,
            )

        if margin < self.gate_config.min_margin:
            return self._abstain(
                probabilities=probabilities,
                confidence=confidence,
                reason=(
                    f"Top1-top2 margin {margin:.4f} below min_margin="
                    f"{self.gate_config.min_margin:.4f}."
                ),
                conflict=conflict,
                active_count=active_count,
                label_space=label_space,
            )

        return Decision(
            label=label,
            confidence=confidence,
            probabilities=probabilities,
            status=DecisionStatus.DECIDED,
            reason=" ".join(notes),
            conflict=conflict,
            active_hypotheses=active_count,
        )


class ArbitrationStage:
    """Orchestrates score calibration, conflict analysis, aggregation, and gating."""

    def __init__(
        self,
        config: ArbitrationConfig,
        calibrators: dict[str, ScoreCalibrator] | None = None,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.config = config
        self.calibrators: dict[str, ScoreCalibrator] = dict(calibrators) if calibrators else {}
        self.weights: dict[str, float] = dict(weights) if weights else {}
        self._default_calibrator = IdentityCalibrator()
        self.conflict_analyzer = ConflictAnalyzer(config.conflict)
        self.arbitrator = build_arbitrator(config)
        self.gate = DecisionGate(config.gate, config.conflict)

    def calibrate_outputs(
        self, outputs: list[HypothesisOutput], label_space: LabelSpace
    ) -> list[CalibratedHypothesisOutput]:
        """Calibrate active OK hypothesis outputs, skipping inactive or malformed entries."""
        calibrated: list[CalibratedHypothesisOutput] = []
        for output in outputs:
            if output.status != HypothesisStatus.OK or not output.raw_scores:
                continue

            weight = float(self.weights.get(output.name, 1.0))
            if not math.isfinite(weight) or weight <= 0.0:
                continue

            calibrator = self.calibrators.get(output.name, self._default_calibrator)
            try:
                probabilities = calibrator.calibrate(output.raw_scores, label_space)
                label_space.validate_distribution(probabilities)
            except ValueError:
                continue

            top_label, top_confidence, _ = top_label_and_margin(probabilities, label_space)
            calibrated.append(
                CalibratedHypothesisOutput(
                    output=output,
                    probabilities=probabilities,
                    top_label=top_label,
                    top_confidence=top_confidence,
                    weight=weight,
                )
            )
        return calibrated

    def evaluate(
        self, outputs: list[HypothesisOutput], label_space: LabelSpace
    ) -> tuple[Decision, list[CalibratedHypothesisOutput]]:
        """Run full arbitration stage and return (decision, calibrated_outputs)."""
        calibrated = self.calibrate_outputs(outputs, label_space)
        conflict = self.conflict_analyzer.analyze(calibrated, label_space)
        proposal = self.arbitrator.aggregate(calibrated, label_space)
        decision = self.gate.decide(proposal, conflict, calibrated, label_space)
        return decision, calibrated

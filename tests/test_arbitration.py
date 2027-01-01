"""Unit tests for calibration, conflict analysis, arbitration strategies, and decision gating."""

from __future__ import annotations

import math

import pytest

from lob_classifier.arbitration import (
    ArbitrationProposal,
    ArbitrationStage,
    Arbitrator,
    ConfidenceShrinkageCalibrator,
    ConflictAnalyzer,
    ConsensusArbitrator,
    DecisionGate,
    IdentityCalibrator,
    PriorityCascadeArbitrator,
    ScoreCalibrator,
    TemperatureCalibrator,
    WeightedVotingArbitrator,
    build_arbitrator,
    build_calibrator,
)
from lob_classifier.domain import (
    ArbitrationConfig,
    ArbitrationStrategyType,
    CalibratedHypothesisOutput,
    CalibratorConfig,
    CalibratorType,
    ConflictConfig,
    ConflictPolicy,
    ConflictReport,
    DecisionStatus,
    GateConfig,
    HypothesisOutput,
    HypothesisStatus,
    HypothesisTier,
    LabelSpace,
)


def _make_output(
    name: str,
    scores: dict[str, float],
    *,
    tier: HypothesisTier = HypothesisTier.TIER_1_HEURISTIC,
    status: HypothesisStatus = HypothesisStatus.OK,
) -> HypothesisOutput:
    return HypothesisOutput(
        name=name,
        version="1.0.0",
        tier=tier,
        status=status,
        raw_scores=scores,
        confidence=max(scores.values()) if scores else 0.0,
    )


def _make_calibrated(
    name: str,
    probs: dict[str, float],
    *,
    weight: float = 1.0,
    tier: HypothesisTier = HypothesisTier.TIER_1_HEURISTIC,
) -> CalibratedHypothesisOutput:
    top_label = max(probs, key=lambda key: probs[key])
    output = _make_output(name, probs, tier=tier)
    return CalibratedHypothesisOutput(
        output=output,
        probabilities=probs,
        top_label=top_label,
        top_confidence=probs[top_label],
        weight=weight,
    )


class TestCalibration:
    def test_identity_calibrator_normalizes_positive_scores(self) -> None:
        space = LabelSpace()
        calibrator = IdentityCalibrator()
        assert isinstance(calibrator, ScoreCalibrator)

        probs = calibrator.calibrate({"Up": 3.0, "Flat": 1.0, "Down": 0.0}, space)
        space.validate_distribution(probs)
        assert probs["Up"] == pytest.approx(0.75)
        assert probs["Flat"] == pytest.approx(0.25)
        assert probs["Down"] == pytest.approx(0.0)

    def test_identity_calibrator_handles_logits(self) -> None:
        space = LabelSpace()
        probs = IdentityCalibrator().calibrate({"Up": 2.0, "Flat": 0.0, "Down": -1.0}, space)
        space.validate_distribution(probs)
        assert probs["Up"] > probs["Flat"] > probs["Down"]

    def test_temperature_calibrator_sharpens_and_softens_probabilities(self) -> None:
        space = LabelSpace()
        raw = {"Up": 0.6, "Flat": 0.3, "Down": 0.1}

        sharp = TemperatureCalibrator(temperature=0.5).calibrate(raw, space)
        neutral = TemperatureCalibrator(temperature=1.0).calibrate(raw, space)
        soft = TemperatureCalibrator(temperature=2.0).calibrate(raw, space)

        space.validate_distribution(sharp)
        space.validate_distribution(neutral)
        space.validate_distribution(soft)

        assert sharp["Up"] > neutral["Up"] > soft["Up"]
        assert sharp["Down"] < neutral["Down"] < soft["Down"]
        assert neutral["Up"] == pytest.approx(0.6, abs=1e-6)
        assert neutral["Flat"] == pytest.approx(0.3, abs=1e-6)
        assert neutral["Down"] == pytest.approx(0.1, abs=1e-6)

    def test_temperature_calibrator_handles_mixed_negative_logits(self) -> None:
        space = LabelSpace()
        raw = {"Up": 2.0, "Flat": -0.5, "Down": -2.0}

        sharp = TemperatureCalibrator(temperature=0.5).calibrate(raw, space)
        soft = TemperatureCalibrator(temperature=3.0).calibrate(raw, space)

        space.validate_distribution(sharp)
        space.validate_distribution(soft)
        assert sharp["Up"] > soft["Up"]

    def test_temperature_calibrator_handles_all_zero_scores(self) -> None:
        space = LabelSpace()
        probs = TemperatureCalibrator(temperature=0.5).calibrate(
            {"Up": 0.0, "Flat": 0.0, "Down": 0.0}, space
        )
        space.validate_distribution(probs)
        for cls in space.classes:
            assert probs[cls] == pytest.approx(1.0 / 3.0)

    def test_temperature_calibrator_rejects_non_positive_temperature(self) -> None:
        with pytest.raises(ValueError, match="temperature"):
            TemperatureCalibrator(temperature=0.0)
        with pytest.raises(ValueError, match="temperature"):
            TemperatureCalibrator(temperature=-1.0)
        with pytest.raises(ValueError, match="temperature"):
            TemperatureCalibrator(temperature=math.nan)

    def test_temperature_calibrator_rejects_invalid_keys_or_non_finite_scores(self) -> None:
        space = LabelSpace()
        calibrator = TemperatureCalibrator(temperature=1.0)

        with pytest.raises(ValueError):
            calibrator.calibrate({"Up": 1.0, "Flat": 0.0}, space)
        with pytest.raises(ValueError):
            calibrator.calibrate({"Up": math.inf, "Flat": 0.0, "Down": 0.0}, space)

    def test_shrinkage_calibrator_pulls_toward_uniform(self) -> None:
        space = LabelSpace()
        calibrator = ConfidenceShrinkageCalibrator(alpha=0.5)

        probs = calibrator.calibrate({"Up": 1.0, "Flat": 0.0, "Down": 0.0}, space)
        space.validate_distribution(probs)
        assert probs["Up"] == pytest.approx(0.5 * 1.0 + 0.5 / 3.0)
        assert probs["Flat"] == pytest.approx(0.5 / 3.0)
        assert probs["Down"] == pytest.approx(0.5 / 3.0)

    def test_shrinkage_calibrator_validates_alpha_range(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            ConfidenceShrinkageCalibrator(alpha=-0.1)
        with pytest.raises(ValueError, match="alpha"):
            ConfidenceShrinkageCalibrator(alpha=1.1)
        with pytest.raises(ValueError, match="alpha"):
            ConfidenceShrinkageCalibrator(alpha=math.nan)

    def test_build_calibrator_from_config(self) -> None:
        assert isinstance(
            build_calibrator(CalibratorConfig(type=CalibratorType.IDENTITY)),
            IdentityCalibrator,
        )
        temp = build_calibrator(
            CalibratorConfig(type=CalibratorType.TEMPERATURE, temperature=0.7)
        )
        assert isinstance(temp, TemperatureCalibrator)
        assert temp.temperature == pytest.approx(0.7)

        shrink = build_calibrator(
            CalibratorConfig(type=CalibratorType.SHRINKAGE, alpha=0.25)
        )
        assert isinstance(shrink, ConfidenceShrinkageCalibrator)
        assert shrink.alpha == pytest.approx(0.25)


class TestConflictAnalyzer:
    def test_empty_and_single_active_outputs(self) -> None:
        space = LabelSpace()
        analyzer = ConflictAnalyzer(ConflictConfig())

        empty_report = analyzer.analyze([], space)
        assert empty_report.has_conflict is False
        assert empty_report.disagreement_ratio == pytest.approx(0.0)
        assert empty_report.js_divergence == pytest.approx(0.0)
        assert empty_report.top1_top2_margin == pytest.approx(0.0)
        assert empty_report.conflicting_hypotheses == ()

        single = [_make_calibrated("h1", {"Up": 0.7, "Flat": 0.2, "Down": 0.1})]
        single_report = analyzer.analyze(single, space)
        assert single_report.has_conflict is False
        assert single_report.disagreement_ratio == pytest.approx(0.0)
        assert single_report.js_divergence == pytest.approx(0.0)
        assert single_report.top1_top2_margin == pytest.approx(0.5)
        assert single_report.conflicting_hypotheses == ()

    def test_opposing_confident_hypotheses_trigger_conflict(self) -> None:
        space = LabelSpace()
        config = ConflictConfig(max_disagreement_ratio=0.35, max_js_divergence=0.25)
        analyzer = ConflictAnalyzer(config)

        calibrated = [
            _make_calibrated("h_up", {"Up": 0.9, "Flat": 0.05, "Down": 0.05}, weight=1.0),
            _make_calibrated("h_down", {"Up": 0.05, "Flat": 0.05, "Down": 0.9}, weight=1.0),
        ]
        report = analyzer.analyze(calibrated, space)

        assert report.has_conflict is True
        assert report.disagreement_ratio == pytest.approx(0.5)
        assert report.disagreement_ratio > config.max_disagreement_ratio
        assert 0.0 <= report.js_divergence <= 1.0
        assert report.js_divergence > config.max_js_divergence
        assert len(report.conflicting_hypotheses) == 1

    def test_agreeing_hypotheses_produce_no_conflict(self) -> None:
        space = LabelSpace()
        analyzer = ConflictAnalyzer(ConflictConfig())

        calibrated = [
            _make_calibrated("h1", {"Up": 0.85, "Flat": 0.1, "Down": 0.05}),
            _make_calibrated("h2", {"Up": 0.8, "Flat": 0.15, "Down": 0.05}),
            _make_calibrated("h3", {"Up": 0.9, "Flat": 0.05, "Down": 0.05}),
        ]
        report = analyzer.analyze(calibrated, space)

        assert report.has_conflict is False
        assert report.disagreement_ratio == pytest.approx(0.0)
        assert report.js_divergence < 0.02
        assert report.conflicting_hypotheses == ()
        assert report.top1_top2_margin > 0.7

    def test_identical_distributions_have_zero_js_divergence(self) -> None:
        space = LabelSpace()
        analyzer = ConflictAnalyzer(ConflictConfig())
        dist = {"Up": 0.6, "Flat": 0.25, "Down": 0.15}

        report = analyzer.analyze(
            [_make_calibrated("h1", dist), _make_calibrated("h2", dist)], space
        )
        assert report.has_conflict is False
        assert report.js_divergence == pytest.approx(0.0, abs=1e-12)

    def test_single_class_label_space_returns_zero_js_divergence(self) -> None:
        space = LabelSpace(classes=("Only",))
        analyzer = ConflictAnalyzer(ConflictConfig())
        report = analyzer.analyze(
            [
                _make_calibrated("h1", {"Only": 1.0}),
                _make_calibrated("h2", {"Only": 1.0}),
            ],
            space,
        )
        assert report.has_conflict is False
        assert report.js_divergence == pytest.approx(0.0)
        assert report.top1_top2_margin == pytest.approx(1.0)


class TestArbitrationStrategies:
    def test_weighted_voting_favors_higher_weight(self) -> None:
        space = LabelSpace()
        arb = WeightedVotingArbitrator()
        assert isinstance(arb, Arbitrator)

        calibrated = [
            _make_calibrated("a", {"Up": 0.8, "Flat": 0.1, "Down": 0.1}, weight=3.0),
            _make_calibrated("b", {"Up": 0.1, "Flat": 0.1, "Down": 0.8}, weight=1.0),
        ]
        proposal = arb.aggregate(calibrated, space)

        assert proposal.label == "Up"
        assert proposal.confidence == pytest.approx((3 * 0.8 + 0.1) / 4.0)
        assert proposal.probabilities["Down"] == pytest.approx((3 * 0.1 + 0.8) / 4.0)
        expected_margin = proposal.confidence - proposal.probabilities["Down"]
        assert proposal.margin == pytest.approx(expected_margin)
        assert proposal.has_consensus is True

    def test_weighted_voting_empty_input(self) -> None:
        space = LabelSpace()
        proposal = WeightedVotingArbitrator().aggregate([], space)
        assert proposal.label == space.unknown_label
        assert proposal.confidence == pytest.approx(0.0)
        assert proposal.has_consensus is False

    def test_priority_cascade_selects_highest_confident_tier(self) -> None:
        space = LabelSpace()
        arb = PriorityCascadeArbitrator(min_confidence=0.60)

        calibrated = [
            _make_calibrated(
                "t1",
                {"Up": 0.9, "Flat": 0.05, "Down": 0.05},
                tier=HypothesisTier.TIER_1_HEURISTIC,
                weight=5.0,
            ),
            _make_calibrated(
                "t2",
                {"Up": 0.1, "Flat": 0.15, "Down": 0.75},
                tier=HypothesisTier.TIER_2_EMBEDDING_ML,
                weight=1.0,
            ),
        ]
        proposal = arb.aggregate(calibrated, space)

        assert proposal.label == "Down"
        assert proposal.confidence == pytest.approx(0.75)
        assert proposal.has_consensus is True
        assert "tier" in proposal.reason.lower()

    def test_priority_cascade_falls_back_to_global_weighted_vote(self) -> None:
        space = LabelSpace()
        arb = PriorityCascadeArbitrator(min_confidence=0.80)

        calibrated = [
            _make_calibrated(
                "t1",
                {"Up": 0.65, "Flat": 0.25, "Down": 0.10},
                tier=HypothesisTier.TIER_1_HEURISTIC,
                weight=2.0,
            ),
            _make_calibrated(
                "t2",
                {"Up": 0.40, "Flat": 0.35, "Down": 0.25},
                tier=HypothesisTier.TIER_2_EMBEDDING_ML,
                weight=1.0,
            ),
        ]
        proposal = arb.aggregate(calibrated, space)

        expected_up = (2.0 * 0.65 + 0.40) / 3.0
        assert proposal.label == "Up"
        assert proposal.confidence == pytest.approx(expected_up)
        assert "fallback" in proposal.reason.lower()

    def test_consensus_arbitrator_flags_insufficient_agreement(self) -> None:
        space = LabelSpace()
        arb = ConsensusArbitrator(min_agreement=0.60)

        calibrated = [
            _make_calibrated("h1", {"Up": 0.7, "Flat": 0.2, "Down": 0.1}, weight=1.0),
            _make_calibrated("h2", {"Up": 0.1, "Flat": 0.2, "Down": 0.7}, weight=1.0),
        ]
        proposal = arb.aggregate(calibrated, space)

        assert proposal.has_consensus is False
        assert proposal.reason != ""

    def test_consensus_arbitrator_passes_when_agreement_meets_threshold(self) -> None:
        space = LabelSpace()
        arb = ConsensusArbitrator(min_agreement=0.60)

        calibrated = [
            _make_calibrated("h1", {"Up": 0.8, "Flat": 0.1, "Down": 0.1}, weight=2.0),
            _make_calibrated("h2", {"Up": 0.7, "Flat": 0.2, "Down": 0.1}, weight=1.0),
            _make_calibrated("h3", {"Up": 0.1, "Flat": 0.1, "Down": 0.8}, weight=1.0),
        ]
        proposal = arb.aggregate(calibrated, space)

        assert proposal.label == "Up"
        assert proposal.has_consensus is True

    def test_strategy_threshold_validation(self) -> None:
        with pytest.raises(ValueError, match="min_confidence"):
            PriorityCascadeArbitrator(min_confidence=1.5)
        with pytest.raises(ValueError, match="min_agreement"):
            ConsensusArbitrator(min_agreement=-0.2)

    def test_build_arbitrator_from_config(self) -> None:
        assert isinstance(
            build_arbitrator(ArbitrationConfig(strategy=ArbitrationStrategyType.WEIGHTED_VOTING)),
            WeightedVotingArbitrator,
        )
        priority = build_arbitrator(
            ArbitrationConfig(
                strategy=ArbitrationStrategyType.PRIORITY_CASCADE,
                priority_min_confidence=0.72,
            )
        )
        assert isinstance(priority, PriorityCascadeArbitrator)
        assert priority.min_confidence == pytest.approx(0.72)

        consensus = build_arbitrator(
            ArbitrationConfig(
                strategy=ArbitrationStrategyType.CONSENSUS,
                consensus_min_agreement=0.80,
            )
        )
        assert isinstance(consensus, ConsensusArbitrator)
        assert consensus.min_agreement == pytest.approx(0.80)


class TestDecisionGate:
    def test_decided_when_all_criteria_met(self) -> None:
        space = LabelSpace()
        gate = DecisionGate(
            GateConfig(min_confidence=0.5, min_margin=0.15, min_active_hypotheses=1),
            ConflictConfig(),
        )
        calibrated = [_make_calibrated("h1", {"Up": 0.75, "Flat": 0.15, "Down": 0.10})]
        proposal = ArbitrationProposal(
            label="Up",
            confidence=0.75,
            probabilities={"Up": 0.75, "Flat": 0.15, "Down": 0.10},
            margin=0.60,
        )
        conflict = ConflictReport(
            has_conflict=False,
            disagreement_ratio=0.0,
            js_divergence=0.0,
            top1_top2_margin=0.60,
        )

        decision = gate.decide(proposal, conflict, calibrated, space)
        assert decision.status == DecisionStatus.DECIDED
        assert decision.label == "Up"
        assert decision.is_abstained is False
        assert decision.active_hypotheses == 1

    def test_abstains_when_too_few_active_hypotheses(self) -> None:
        space = LabelSpace()
        gate = DecisionGate(GateConfig(min_active_hypotheses=2), ConflictConfig())
        calibrated = [_make_calibrated("h1", {"Up": 0.9, "Flat": 0.05, "Down": 0.05})]
        proposal = ArbitrationProposal(
            label="Up",
            confidence=0.9,
            probabilities={"Up": 0.9, "Flat": 0.05, "Down": 0.05},
            margin=0.85,
        )
        conflict = ConflictReport(False, 0.0, 0.0, 0.85)

        decision = gate.decide(proposal, conflict, calibrated, space)
        assert decision.status == DecisionStatus.ABSTAINED
        assert decision.label == space.unknown_label
        assert decision.is_abstained is True

    def test_abstains_when_low_confidence_or_low_margin(self) -> None:
        space = LabelSpace()
        gate = DecisionGate(
            GateConfig(min_confidence=0.60, min_margin=0.20, min_active_hypotheses=1),
            ConflictConfig(),
        )
        calibrated = [_make_calibrated("h1", {"Up": 0.50, "Flat": 0.30, "Down": 0.20})]
        conflict = ConflictReport(False, 0.0, 0.0, 0.20)

        low_conf = ArbitrationProposal(
            label="Up",
            confidence=0.50,
            probabilities={"Up": 0.50, "Flat": 0.30, "Down": 0.20},
            margin=0.20,
        )
        dec_conf = gate.decide(low_conf, conflict, calibrated, space)
        assert dec_conf.status == DecisionStatus.ABSTAINED
        assert dec_conf.label == space.unknown_label

        low_margin = ArbitrationProposal(
            label="Up",
            confidence=0.52,
            probabilities={"Up": 0.52, "Flat": 0.45, "Down": 0.03},
            margin=0.07,
        )
        gate_margin = DecisionGate(
            GateConfig(min_confidence=0.45, min_margin=0.20, min_active_hypotheses=1),
            ConflictConfig(),
        )
        dec_margin = gate_margin.decide(low_margin, conflict, calibrated, space)
        assert dec_margin.status == DecisionStatus.ABSTAINED
        assert dec_margin.label == space.unknown_label

    def test_abstains_when_no_consensus(self) -> None:
        space = LabelSpace()
        gate = DecisionGate(GateConfig(), ConflictConfig())
        calibrated = [
            _make_calibrated("h1", {"Up": 0.7, "Flat": 0.2, "Down": 0.1}),
            _make_calibrated("h2", {"Up": 0.1, "Flat": 0.2, "Down": 0.7}),
        ]
        proposal = ArbitrationProposal(
            label="Up",
            confidence=0.4,
            probabilities={"Up": 0.4, "Flat": 0.2, "Down": 0.4},
            margin=0.0,
            has_consensus=False,
            reason="Agreement below minimum threshold.",
        )
        conflict = ConflictReport(False, 0.5, 0.1, 0.0)

        decision = gate.decide(proposal, conflict, calibrated, space)
        assert decision.status == DecisionStatus.ABSTAINED
        assert decision.label == space.unknown_label
        assert "agreement" in decision.reason.lower()

    def test_conflict_policy_abstain(self) -> None:
        space = LabelSpace()
        gate = DecisionGate(
            GateConfig(min_confidence=0.4, min_margin=0.05),
            ConflictConfig(policy=ConflictPolicy.ABSTAIN),
        )
        calibrated = [
            _make_calibrated("h1", {"Up": 0.9, "Flat": 0.05, "Down": 0.05}),
            _make_calibrated("h2", {"Up": 0.05, "Flat": 0.05, "Down": 0.9}),
        ]
        proposal = ArbitrationProposal(
            label="Up",
            confidence=0.6,
            probabilities={"Up": 0.6, "Flat": 0.1, "Down": 0.3},
            margin=0.3,
        )
        conflict = ConflictReport(
            has_conflict=True,
            disagreement_ratio=0.5,
            js_divergence=0.42,
            top1_top2_margin=0.3,
            conflicting_hypotheses=("h2",),
            details="Disagreement exceeded threshold.",
        )

        decision = gate.decide(proposal, conflict, calibrated, space)
        assert decision.status == DecisionStatus.ABSTAINED
        assert decision.label == space.unknown_label
        assert "conflict" in decision.reason.lower()
        assert decision.conflict is conflict

    def test_conflict_policy_fallback_weighted(self) -> None:
        space = LabelSpace()
        gate = DecisionGate(
            GateConfig(min_confidence=0.45, min_margin=0.10),
            ConflictConfig(policy=ConflictPolicy.FALLBACK_WEIGHTED),
        )
        calibrated = [
            _make_calibrated("h1", {"Up": 0.8, "Flat": 0.1, "Down": 0.1}, weight=2.0),
            _make_calibrated("h2", {"Up": 0.1, "Flat": 0.1, "Down": 0.8}, weight=1.0),
        ]
        proposal = ArbitrationProposal(
            label="Up",
            confidence=0.5667,
            probabilities={"Up": 0.5667, "Flat": 0.1, "Down": 0.3333},
            margin=0.2334,
        )
        conflict = ConflictReport(True, 0.33, 0.30, 0.2334, ("h2",), "Conflict detected.")

        decision = gate.decide(proposal, conflict, calibrated, space)
        assert decision.status == DecisionStatus.DECIDED
        assert decision.label == "Up"
        assert "conflict" in decision.reason.lower()

    def test_conflict_policy_prefer_highest_tier(self) -> None:
        space = LabelSpace()
        gate = DecisionGate(
            GateConfig(min_confidence=0.55, min_margin=0.20),
            ConflictConfig(policy=ConflictPolicy.PREFER_HIGHEST_TIER),
        )
        calibrated = [
            _make_calibrated(
                "low",
                {"Up": 0.9, "Flat": 0.05, "Down": 0.05},
                tier=HypothesisTier.TIER_1_HEURISTIC,
            ),
            _make_calibrated(
                "high",
                {"Up": 0.05, "Flat": 0.10, "Down": 0.85},
                tier=HypothesisTier.TIER_3_DEEP_CV,
            ),
        ]
        proposal = ArbitrationProposal(
            label="Up",
            confidence=0.475,
            probabilities={"Up": 0.475, "Flat": 0.075, "Down": 0.45},
            margin=0.025,
        )
        conflict = ConflictReport(True, 0.5, 0.42, 0.025, ("high",), "Tier conflict.")

        decision = gate.decide(proposal, conflict, calibrated, space)
        assert decision.status == DecisionStatus.DECIDED
        assert decision.label == "Down"
        assert decision.confidence == pytest.approx(0.85)
        assert "tier" in decision.reason.lower()

    def test_conflict_policy_prefer_highest_tier_still_checks_gate(self) -> None:
        space = LabelSpace()
        gate = DecisionGate(
            GateConfig(min_confidence=0.70, min_margin=0.20),
            ConflictConfig(policy=ConflictPolicy.PREFER_HIGHEST_TIER),
        )
        calibrated = [
            _make_calibrated(
                "low",
                {"Up": 0.9, "Flat": 0.05, "Down": 0.05},
                tier=HypothesisTier.TIER_1_HEURISTIC,
            ),
            _make_calibrated(
                "high",
                {"Up": 0.30, "Flat": 0.30, "Down": 0.40},
                tier=HypothesisTier.TIER_3_DEEP_CV,
            ),
        ]
        proposal = ArbitrationProposal(
            label="Up",
            confidence=0.60,
            probabilities={"Up": 0.60, "Flat": 0.175, "Down": 0.225},
            margin=0.375,
        )
        conflict = ConflictReport(True, 0.5, 0.30, 0.375, ("high",), "Tier conflict.")

        decision = gate.decide(proposal, conflict, calibrated, space)
        assert decision.status == DecisionStatus.ABSTAINED
        assert decision.label == space.unknown_label


class TestArbitrationStage:
    def test_calibrate_outputs_filters_inactive_and_malformed(self) -> None:
        space = LabelSpace()
        stage = ArbitrationStage(
            config=ArbitrationConfig(),
            calibrators={"h_temp": TemperatureCalibrator(temperature=0.5)},
            weights={"h_zero": 0.0, "h_temp": 2.0},
        )
        outputs = [
            _make_output("h_temp", {"Up": 0.6, "Flat": 0.3, "Down": 0.1}),
            _make_output("h_default", {"Up": 0.2, "Flat": 0.6, "Down": 0.2}),
            _make_output("h_zero", {"Up": 0.9, "Flat": 0.05, "Down": 0.05}),
            _make_output(
                "h_abstain",
                {"Up": 0.8, "Flat": 0.1, "Down": 0.1},
                status=HypothesisStatus.ABSTAIN,
            ),
            _make_output("h_empty", {}),
            _make_output("h_bad_keys", {"Up": 1.0, "Flat": 0.0}),
            _make_output("h_nan", {"Up": math.nan, "Flat": 0.5, "Down": 0.5}),
        ]

        calibrated = stage.calibrate_outputs(outputs, space)
        names = [item.output.name for item in calibrated]
        assert names == ["h_temp", "h_default"]
        assert calibrated[0].weight == pytest.approx(2.0)
        assert calibrated[0].top_confidence > 0.6  # sharpened by T=0.5
        assert calibrated[1].weight == pytest.approx(1.0)
        assert calibrated[1].top_label == "Flat"

    def test_evaluate_end_to_end_decides_and_abstains(self) -> None:
        space = LabelSpace()
        stage = ArbitrationStage(
            config=ArbitrationConfig(
                strategy=ArbitrationStrategyType.WEIGHTED_VOTING,
                conflict=ConflictConfig(policy=ConflictPolicy.ABSTAIN),
                gate=GateConfig(min_confidence=0.55, min_margin=0.20, min_active_hypotheses=1),
            ),
            weights={"h1": 1.0, "h2": 1.0},
        )

        agreeing = [
            _make_output("h1", {"Up": 0.8, "Flat": 0.1, "Down": 0.1}),
            _make_output("h2", {"Up": 0.75, "Flat": 0.15, "Down": 0.1}),
        ]
        decision_ok, cal_ok = stage.evaluate(agreeing, space)
        assert len(cal_ok) == 2
        assert decision_ok.status == DecisionStatus.DECIDED
        assert decision_ok.label == "Up"

        conflicting = [
            _make_output("h1", {"Up": 0.9, "Flat": 0.05, "Down": 0.05}),
            _make_output("h2", {"Up": 0.05, "Flat": 0.05, "Down": 0.9}),
        ]
        decision_conflict, cal_conflict = stage.evaluate(conflicting, space)
        assert len(cal_conflict) == 2
        assert decision_conflict.status == DecisionStatus.ABSTAINED
        assert decision_conflict.label == space.unknown_label
        assert decision_conflict.conflict is not None
        assert decision_conflict.conflict.has_conflict is True

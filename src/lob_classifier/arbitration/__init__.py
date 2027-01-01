"""Score calibration, conflict detection, arbitration strategies, and decision gating."""

from lob_classifier.arbitration.calibration import (
    ConfidenceShrinkageCalibrator,
    IdentityCalibrator,
    ScoreCalibrator,
    TemperatureCalibrator,
    build_calibrator,
)
from lob_classifier.arbitration.conflict import ConflictAnalyzer
from lob_classifier.arbitration.gate import ArbitrationStage, DecisionGate
from lob_classifier.arbitration.strategies import (
    ArbitrationProposal,
    Arbitrator,
    ConsensusArbitrator,
    PriorityCascadeArbitrator,
    WeightedVotingArbitrator,
    build_arbitrator,
)

__all__ = [
    "ArbitrationProposal",
    "ArbitrationStage",
    "Arbitrator",
    "ConfidenceShrinkageCalibrator",
    "ConflictAnalyzer",
    "ConsensusArbitrator",
    "DecisionGate",
    "IdentityCalibrator",
    "PriorityCascadeArbitrator",
    "ScoreCalibrator",
    "TemperatureCalibrator",
    "WeightedVotingArbitrator",
    "build_arbitrator",
    "build_calibrator",
]

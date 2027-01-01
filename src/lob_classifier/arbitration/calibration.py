"""Score calibration utilities transforming raw hypothesis outputs into simplices."""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from lob_classifier.domain import CalibratorConfig, CalibratorType, LabelSpace

_PROB_EPSILON = 1e-12


def _stable_softmax(logits: list[float], classes: tuple[str, ...]) -> dict[str, float]:
    max_logit = max(logits)
    exps = [math.exp(value - max_logit) for value in logits]
    exp_sum = sum(exps)
    return {label: exp_val / exp_sum for label, exp_val in zip(classes, exps, strict=True)}


def _validate_raw_scores(raw_scores: dict[str, float], label_space: LabelSpace) -> list[float]:
    expected = set(label_space.classes)
    actual = set(raw_scores.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"raw_scores keys must match LabelSpace classes; missing={missing}, extra={extra}"
        )

    values: list[float] = []
    for label in label_space.classes:
        value = float(raw_scores[label])
        if not math.isfinite(value):
            raise ValueError(f"raw_scores[{label!r}] must be finite, got {value!r}")
        values.append(value)
    return values


@runtime_checkable
class ScoreCalibrator(Protocol):
    """Protocol for mapping raw class scores to a valid probability distribution."""

    def calibrate(
        self, raw_scores: dict[str, float], label_space: LabelSpace
    ) -> dict[str, float]:
        """Calibrate raw class scores into a simplex over label_space."""


class IdentityCalibrator:
    """Pass-through calibrator that only normalizes scores via LabelSpace."""

    def calibrate(
        self, raw_scores: dict[str, float], label_space: LabelSpace
    ) -> dict[str, float]:
        """Normalize raw scores without altering their relative shape."""
        return label_space.normalize_scores(raw_scores)


class TemperatureCalibrator:
    """Temperature-scaling calibrator for both probability-like scores and logits."""

    def __init__(self, temperature: float = 1.0) -> None:
        temp = float(temperature)
        if not math.isfinite(temp) or temp <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
        self.temperature = temp

    def calibrate(
        self, raw_scores: dict[str, float], label_space: LabelSpace
    ) -> dict[str, float]:
        """Apply temperature scaling with stable softmax."""
        values = _validate_raw_scores(raw_scores, label_space)
        if all(v >= 0.0 for v in values):
            total = sum(values)
            if total > 0.0:
                probs = [v / total for v in values]
                logits = [math.log(max(p, _PROB_EPSILON)) / self.temperature for p in probs]
                return _stable_softmax(logits, label_space.classes)

        logits = [v / self.temperature for v in values]
        return _stable_softmax(logits, label_space.classes)


class ConfidenceShrinkageCalibrator:
    """Calibrator that shrinks normalized probabilities toward the uniform simplex."""

    def __init__(self, alpha: float = 0.15) -> None:
        coeff = float(alpha)
        if not math.isfinite(coeff) or not 0.0 <= coeff <= 1.0:
            raise ValueError(f"alpha must be finite and in [0, 1], got {alpha!r}")
        self.alpha = coeff

    def calibrate(
        self, raw_scores: dict[str, float], label_space: LabelSpace
    ) -> dict[str, float]:
        """Blend normalized scores with a uniform distribution using weight alpha."""
        probs = label_space.normalize_scores(raw_scores)
        uniform_prob = 1.0 / label_space.size
        keep = 1.0 - self.alpha
        return {
            label: keep * probs[label] + self.alpha * uniform_prob
            for label in label_space.classes
        }


def build_calibrator(config: CalibratorConfig) -> ScoreCalibrator:
    """Instantiate a ScoreCalibrator matching the given configuration."""
    if config.type == CalibratorType.IDENTITY:
        return IdentityCalibrator()
    if config.type == CalibratorType.TEMPERATURE:
        return TemperatureCalibrator(temperature=config.temperature)
    if config.type == CalibratorType.SHRINKAGE:
        return ConfidenceShrinkageCalibrator(alpha=config.alpha)
    raise ValueError(f"Unsupported calibrator type: {config.type!r}")

"""Configurable class label space with simplex normalization and validation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class LabelSpace:
    """Immutable target class space with a distinct unknown label."""

    classes: tuple[str, ...] = ("Up", "Flat", "Down")
    unknown_label: str = "Unknown"

    def __post_init__(self) -> None:
        normalized_classes = tuple(self.classes)
        object.__setattr__(self, "classes", normalized_classes)

        if not normalized_classes:
            raise ValueError("LabelSpace.classes must not be empty")
        if len(set(normalized_classes)) != len(normalized_classes):
            raise ValueError("LabelSpace.classes must not contain duplicates")
        if self.unknown_label in normalized_classes:
            raise ValueError(
                f"unknown_label {self.unknown_label!r} must not be present in classes"
            )

    @property
    def size(self) -> int:
        """Return the number of target classes."""
        return len(self.classes)

    def index_of(self, label: str) -> int:
        """Return the zero-based index of a class label."""
        try:
            return self.classes.index(label)
        except ValueError as exc:
            raise ValueError(f"Unknown class label: {label!r}") from exc

    def contains(self, label: str) -> bool:
        """Return whether the label belongs to this class space."""
        return label in self.classes

    def uniform_distribution(self) -> dict[str, float]:
        """Return a uniform probability distribution over all target classes."""
        prob = 1.0 / len(self.classes)
        return dict.fromkeys(self.classes, prob)

    def _validate_keys_and_finite(
        self, values: Mapping[str, float], *, name: str
    ) -> dict[str, float]:
        expected = set(self.classes)
        actual = set(values.keys())
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"{name} keys must match LabelSpace classes; missing={missing}, extra={extra}"
            )

        checked: dict[str, float] = {}
        for label in self.classes:
            value = float(values[label])
            if not math.isfinite(value):
                raise ValueError(f"{name}[{label!r}] must be finite, got {value!r}")
            checked[label] = value
        return checked

    def validate_distribution(self, probs: Mapping[str, float], tol: float = 1e-5) -> None:
        """Validate that a mapping is a probability simplex over this class space."""
        checked = self._validate_keys_and_finite(probs, name="probabilities")
        for label, value in checked.items():
            if value < -tol:
                raise ValueError(
                    f"probabilities[{label!r}] must be non-negative, got {value!r}"
                )
        total = sum(checked.values())
        if abs(total - 1.0) > tol:
            raise ValueError(f"probabilities must sum to 1.0 within {tol}, got {total!r}")

    def normalize_scores(self, raw_scores: Mapping[str, float]) -> dict[str, float]:
        """Convert raw class scores into a valid probability simplex.

        Uses sum-normalization when all scores are non-negative with a positive
        sum; otherwise applies a numerically stable softmax.
        """
        checked = self._validate_keys_and_finite(raw_scores, name="raw_scores")
        values = [checked[label] for label in self.classes]

        if all(v >= 0.0 for v in values):
            total = sum(values)
            if total > 0.0:
                return {label: checked[label] / total for label in self.classes}

        max_val = max(values)
        exps = [math.exp(v - max_val) for v in values]
        exp_sum = sum(exps)
        return {label: exp_val / exp_sum for label, exp_val in zip(self.classes, exps, strict=True)}

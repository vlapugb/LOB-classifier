"""Hypothesis scoring Flat vs {Up, Down} from temporal Sobel and boundary activity."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from lob_classifier.domain import HypothesisOutput, HypothesisTier, LabelSpace
from lob_classifier.features import FeatureContext
from lob_classifier.hypotheses.base import BaseHypothesis, abstain_output, ok_output
from lob_classifier.hypotheses.registry import register_hypothesis


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _sigmoid_vec(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    out: np.ndarray = 1.0 / (1.0 + np.exp(-clipped))
    return out


def extract_flat_activity_features(
    hm_features: Mapping[str, Any],
) -> tuple[float, float, float, float]:
    """Return ``(sobel_x_mean, mid_vertical_range, mid_polyline_length, excess_length)``."""
    sobel = float(hm_features["sobel_x_mean"])
    vrange = float(hm_features["mid_vertical_range"])
    length = float(hm_features["mid_polyline_length"])
    mid_row = hm_features.get("mid_row")
    baseline_len = float(len(mid_row) - 1) if mid_row is not None and len(mid_row) >= 2 else 0.0
    excess = max(0.0, length - baseline_len)
    return (sobel, vrange, length, excess)


@register_hypothesis("flat_activity")
class FlatActivityHypothesis(BaseHypothesis):
    """Score Flat vs {Up, Down} using horizontal Sobel gradient and bid/ask curve geometry.

    The hypothesis intentionally avoids fabricating any directional preference between
    ``Up`` and ``Down``: non-Flat probability mass is split evenly across all non-Flat classes.
    """

    name = "flat_activity"
    version = "1.0.0"
    tier = HypothesisTier.TIER_1_HEURISTIC
    required_features = ("lob_heatmap",)

    def __init__(
        self,
        name: str | None = None,
        *,
        sobel_ref: float = 0.015,
        range_ref: float = 4.0,
        excess_length_ref: float = 4.0,
        w_sobel: float = 0.50,
        w_range: float = 0.25,
        w_length: float = 0.25,
        abstain_when_active: bool = False,
        weights_path: str | Path | None = None,
        **params: Any,
    ) -> None:
        super().__init__(
            name=name,
            sobel_ref=sobel_ref,
            range_ref=range_ref,
            excess_length_ref=excess_length_ref,
            w_sobel=w_sobel,
            w_range=w_range,
            w_length=w_length,
            abstain_when_active=abstain_when_active,
            **params,
        )
        if sobel_ref <= 0.0 or range_ref <= 0.0 or excess_length_ref <= 0.0:
            raise ValueError("Reference scales must be strictly positive")
        self.sobel_ref = float(sobel_ref)
        self.range_ref = float(range_ref)
        self.excess_length_ref = float(excess_length_ref)
        self.w_sobel = float(w_sobel)
        self.w_range = float(w_range)
        self.w_length = float(w_length)
        self.abstain_when_active = bool(abstain_when_active)

        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._bias: float = 0.0

        if weights_path is not None:
            path = Path(weights_path)
            if path.exists():
                self.load_weights(path)

    @property
    def is_fitted(self) -> bool:
        """Whether logistic calibration weights have been fitted or loaded."""
        return (
            self._weights is not None
            and self._mean is not None
            and self._std is not None
        )

    @staticmethod
    def extract_feature_triple(hm_features: Mapping[str, Any]) -> np.ndarray:
        """Build the 3D vector ``[sobel_x_mean, mid_vertical_range, excess_polyline_length]``."""
        sobel, vrange, _length, excess = extract_flat_activity_features(hm_features)
        return np.array([sobel, vrange, excess], dtype=np.float64)

    def fit(
        self,
        X: np.ndarray,
        is_flat: np.ndarray,
        *,
        lr: float = 0.2,
        epochs: int = 400,
        l2_reg: float = 1e-2,
    ) -> FlatActivityHypothesis:
        """Fit standardized binary logistic regression predicting ``P(Flat | activity)``."""
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(is_flat, dtype=np.float64).ravel()
        if x_arr.ndim != 2 or x_arr.shape[1] != 3:
            raise ValueError(f"Expected X shape (N, 3), got {x_arr.shape}")
        if x_arr.shape[0] != y_arr.shape[0] or x_arr.shape[0] == 0:
            raise ValueError("X and is_flat must have the same non-zero length")

        mean = x_arr.mean(axis=0)
        std = x_arr.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        z = (x_arr - mean) / std

        w = np.zeros(3, dtype=np.float64)
        b = 0.0
        n = float(x_arr.shape[0])

        for _ in range(epochs):
            logits = z @ w + b
            preds = _sigmoid_vec(logits)
            err = preds - y_arr
            grad_w = (z.T @ err) / n + l2_reg * w
            grad_b = float(err.mean())
            w -= lr * grad_w
            b -= lr * grad_b

        self._mean = mean
        self._std = std
        self._weights = w
        self._bias = float(b)
        return self

    def predict_flat_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated ``P(Flat)`` for a batch ``(N, 3)`` using fitted weights."""
        if not self.is_fitted or self._weights is None or self._mean is None or self._std is None:
            raise RuntimeError(
                "FlatActivityHypothesis must be fitted before calling matrix predict"
            )
        x_arr = np.asarray(X, dtype=np.float64)
        z = (x_arr - self._mean) / self._std
        return _sigmoid_vec(z @ self._weights + self._bias)

    def save_weights(self, path: str | Path) -> None:
        """Persist fitted logistic weights and standardization stats to a ``.npz`` file."""
        if not self.is_fitted or self._weights is None or self._mean is None or self._std is None:
            raise RuntimeError("Cannot save weights for an unfitted FlatActivityHypothesis")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            mean=self._mean,
            std=self._std,
            weights=self._weights,
            bias=np.array([self._bias], dtype=np.float64),
        )

    def load_weights(self, path: str | Path) -> FlatActivityHypothesis:
        """Load fitted logistic weights and standardization stats from a ``.npz`` file."""
        data = np.load(Path(path))
        self._mean = np.asarray(data["mean"], dtype=np.float64)
        self._std = np.asarray(data["std"], dtype=np.float64)
        self._weights = np.asarray(data["weights"], dtype=np.float64)
        self._bias = float(np.asarray(data["bias"], dtype=np.float64).ravel()[0])
        return self

    def _score_triple(self, sobel: float, vrange: float, excess: float) -> tuple[float, float]:
        if (
            self.is_fitted
            and self._weights is not None
            and self._mean is not None
            and self._std is not None
        ):
            x = np.array([sobel, vrange, excess], dtype=np.float64)
            z = (x - self._mean) / self._std
            logit_flat = float(np.dot(self._weights, z) + self._bias)
            p_flat = _sigmoid(logit_flat)
            activity_score = -logit_flat
            return (float(np.clip(p_flat, 0.001, 0.999)), float(activity_score))

        activity_score = (
            self.w_sobel * (sobel / self.sobel_ref)
            + self.w_range * (vrange / self.range_ref)
            + self.w_length * (excess / self.excess_length_ref)
        )
        p_flat = _sigmoid(2.0 * (1.0 - activity_score))
        return (float(np.clip(p_flat, 0.02, 0.98)), float(activity_score))

    def predict(self, ctx: FeatureContext, label_space: LabelSpace) -> HypothesisOutput:
        """Score ``Flat`` versus non-Flat classes from temporal Sobel and boundary features."""
        hm = ctx.get("lob_heatmap")
        sobel, vrange, length, excess = extract_flat_activity_features(hm)
        p_flat, activity_score = self._score_triple(sobel, vrange, excess)

        signals: dict[str, Any] = {
            "sobel_x_mean": sobel,
            "mid_vertical_range": vrange,
            "mid_polyline_length": length,
            "excess_polyline_length": excess,
            "activity_score": activity_score,
            "p_flat": p_flat,
            "is_fitted": self.is_fitted,
        }

        if self.abstain_when_active and p_flat < 0.5:
            return abstain_output(
                self,
                reason="high temporal activity; abstaining on directional classes",
                signals=signals,
            )

        if label_space.contains("Flat"):
            other_classes = [c for c in label_space.classes if c != "Flat"]
            raw_scores: dict[str, float] = {}
            other_share = (1.0 - p_flat) / len(other_classes) if other_classes else 0.0
            for cls in label_space.classes:
                raw_scores[cls] = p_flat if cls == "Flat" else other_share
        else:
            raw_scores = label_space.uniform_distribution()

        confidence = float(max(raw_scores.values()))
        reason = (
            "calm book favors Flat"
            if p_flat >= 0.5
            else "active book lowers Flat probability"
        )
        return ok_output(
            self,
            raw_scores=raw_scores,
            confidence=confidence,
            signals=signals,
            reason=reason,
        )

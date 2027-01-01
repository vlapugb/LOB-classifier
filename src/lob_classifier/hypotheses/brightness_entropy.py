"""Hypothesis testing Shannon entropy of nonzero R/G pixel intensity histograms."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from lob_classifier.domain import HypothesisOutput, HypothesisTier, LabelSpace
from lob_classifier.features import FeatureContext
from lob_classifier.hypotheses.base import BaseHypothesis, ok_output
from lob_classifier.hypotheses.registry import register_hypothesis


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    out: np.ndarray = exp / np.sum(exp, axis=-1, keepdims=True)
    return out


def extract_brightness_entropy_vector(hm_features: Mapping[str, Any]) -> np.ndarray:
    """Return 4D vector ``[H(I), H(G), H(R), H(G) - H(R)]``."""
    return np.array(
        [
            float(hm_features["entropy_combined"]),
            float(hm_features["entropy_bid"]),
            float(hm_features["entropy_ask"]),
            float(hm_features["entropy_diff_bid_ask"]),
        ],
        dtype=np.float64,
    )


@register_hypothesis("brightness_entropy")
class BrightnessEntropyHypothesis(BaseHypothesis):
    """Score ``Up``/``Flat``/``Down`` from nonzero R/G histogram Shannon entropy.

    With positive polarities:
    - Higher combined entropy ``H(I)`` favors ``Flat`` (more uniform depth distribution).
    - Positive ``H(G) - H(R)`` favors ``Up`` over ``Down``.
    """

    name = "brightness_entropy"
    version = "1.0.0"
    tier = HypothesisTier.TIER_1_HEURISTIC
    required_features = ("lob_heatmap",)

    def __init__(
        self,
        name: str | None = None,
        *,
        entropy_ref: float = 3.5,
        entropy_scale: float = 0.8,
        diff_scale: float = 0.5,
        flat_polarity: float = 1.0,
        diff_polarity: float = 1.0,
        weights_path: str | Path | None = None,
        **params: Any,
    ) -> None:
        super().__init__(
            name=name,
            entropy_ref=entropy_ref,
            entropy_scale=entropy_scale,
            diff_scale=diff_scale,
            flat_polarity=flat_polarity,
            diff_polarity=diff_polarity,
            **params,
        )
        if entropy_scale <= 0.0 or diff_scale <= 0.0:
            raise ValueError("entropy_scale and diff_scale must be strictly positive")
        self.entropy_ref = float(entropy_ref)
        self.entropy_scale = float(entropy_scale)
        self.diff_scale = float(diff_scale)
        self.flat_polarity = float(flat_polarity)
        self.diff_polarity = float(diff_polarity)

        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._bias: np.ndarray | None = None
        self._classes: tuple[str, ...] | None = None

        if weights_path is not None:
            path = Path(weights_path)
            if path.exists():
                self.load_weights(path)

    @property
    def is_fitted(self) -> bool:
        """Whether multinomial logistic weights have been fitted or loaded."""
        return (
            self._weights is not None
            and self._bias is not None
            and self._mean is not None
            and self._std is not None
            and self._classes is not None
        )

    def fit(
        self,
        X: np.ndarray,
        y_indices: np.ndarray,
        label_space: LabelSpace,
        *,
        lr: float = 0.25,
        epochs: int = 400,
        l2_reg: float = 1e-2,
    ) -> BrightnessEntropyHypothesis:
        """Fit standardized L2-regularized multinomial logistic regression on 4 entropy features."""
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_indices, dtype=np.int64).ravel()
        if x_arr.ndim != 2 or x_arr.shape[1] != 4:
            raise ValueError(f"Expected X shape (N, 4), got {x_arr.shape}")
        if x_arr.shape[0] != y_arr.shape[0] or x_arr.shape[0] == 0:
            raise ValueError("X and y_indices must have the same non-zero length")

        n_samples = x_arr.shape[0]
        n_classes = label_space.size
        mean = x_arr.mean(axis=0)
        std = x_arr.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        z = (x_arr - mean) / std

        y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
        y_onehot[np.arange(n_samples), y_arr] = 1.0

        w = np.zeros((4, n_classes), dtype=np.float64)
        b = np.zeros(n_classes, dtype=np.float64)
        inv_n = 1.0 / float(n_samples)

        for _ in range(epochs):
            probs = _softmax(z @ w + b)
            diff = probs - y_onehot
            grad_w = (z.T @ diff) * inv_n + l2_reg * w
            grad_b = diff.mean(axis=0)
            w -= lr * grad_w
            b -= lr * grad_b

        self._mean = mean
        self._std = std
        self._weights = w
        self._bias = b
        self._classes = label_space.classes
        return self

    def predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for a batch ``(N, 4)`` using fitted weights."""
        if (
            not self.is_fitted
            or self._weights is None
            or self._bias is None
            or self._mean is None
            or self._std is None
        ):
            raise RuntimeError("BrightnessEntropyHypothesis must be fitted before prediction")
        x_arr = np.asarray(X, dtype=np.float64)
        z = (x_arr - self._mean) / self._std
        return _softmax(z @ self._weights + self._bias)

    def save_weights(self, path: str | Path) -> None:
        """Persist fitted weights to ``.npz`` and class metadata to sibling ``.json``."""
        if (
            not self.is_fitted
            or self._weights is None
            or self._bias is None
            or self._mean is None
            or self._std is None
            or self._classes is None
        ):
            raise RuntimeError("Cannot save weights for an unfitted BrightnessEntropyHypothesis")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            mean=self._mean,
            std=self._std,
            weights=self._weights,
            bias=self._bias,
        )
        target.with_suffix(".json").write_text(
            json.dumps({"classes": list(self._classes)}),
            encoding="utf-8",
        )

    def load_weights(self, path: str | Path) -> BrightnessEntropyHypothesis:
        """Load fitted weights from ``.npz`` and class metadata from sibling ``.json``."""
        target = Path(path)
        data = np.load(target)
        meta = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
        self._mean = np.asarray(data["mean"], dtype=np.float64)
        self._std = np.asarray(data["std"], dtype=np.float64)
        self._weights = np.asarray(data["weights"], dtype=np.float64)
        self._bias = np.asarray(data["bias"], dtype=np.float64)
        self._classes = tuple(str(c) for c in meta["classes"])
        return self

    def predict(self, ctx: FeatureContext, label_space: LabelSpace) -> HypothesisOutput:
        """Predict class distribution from R/G nonzero pixel histogram entropy."""
        hm = ctx.get("lob_heatmap")
        h_i = float(hm["entropy_combined"])
        h_g = float(hm["entropy_bid"])
        h_r = float(hm["entropy_ask"])
        h_diff = float(hm["entropy_diff_bid_ask"])

        signals: dict[str, Any] = {
            "entropy_combined": h_i,
            "entropy_bid": h_g,
            "entropy_ask": h_r,
            "entropy_diff_bid_ask": h_diff,
            "is_fitted": self.is_fitted,
        }

        if (
            self.is_fitted
            and self._classes is not None
            and self._classes == label_space.classes
        ):
            vec = extract_brightness_entropy_vector(hm)[None, :]
            probs = self.predict_proba_matrix(vec)[0]
            raw_scores = {cls: float(probs[i]) for i, cls in enumerate(label_space.classes)}
            return ok_output(
                self,
                raw_scores=raw_scores,
                confidence=float(np.max(probs)),
                signals=signals,
                reason="fitted brightness entropy model",
            )

        logit_flat = self.flat_polarity * ((h_i - self.entropy_ref) / self.entropy_scale)
        diff_term = self.diff_polarity * (h_diff / self.diff_scale)
        logits_map = {
            "Up": diff_term,
            "Flat": logit_flat,
            "Down": -diff_term,
        }
        logits = np.array([logits_map.get(cls, 0.0) for cls in label_space.classes])
        probs = _softmax(logits)
        raw_scores = {cls: float(probs[i]) for i, cls in enumerate(label_space.classes)}
        top_label = max(raw_scores.items(), key=lambda item: item[1])[0]

        return ok_output(
            self,
            raw_scores=raw_scores,
            confidence=float(np.max(probs)),
            signals=signals,
            reason=f"entropy favors {top_label}",
        )

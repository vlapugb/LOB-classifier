"""Hypothesis testing horizontal liquidity walls in Ask (R) and Bid (G) channels."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from lob_classifier.domain import HypothesisOutput, HypothesisTier, LabelSpace
from lob_classifier.features import FeatureContext
from lob_classifier.hypotheses.base import BaseHypothesis, abstain_output, ok_output
from lob_classifier.hypotheses.registry import register_hypothesis


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    out: np.ndarray = exp / np.sum(exp, axis=-1, keepdims=True)
    return out


def extract_liquidity_wall_vector(hm_features: Mapping[str, Any]) -> np.ndarray:
    """Return 6D vector ``[ask_w, ask_a, has_ask, bid_w, bid_a, has_bid]``."""
    return np.array(
        [
            float(hm_features["ask_cc_max_width"]),
            float(hm_features["ask_cc_max_area"]),
            1.0 if bool(hm_features["has_ask_wall"]) else 0.0,
            float(hm_features["bid_cc_max_width"]),
            float(hm_features["bid_cc_max_area"]),
            1.0 if bool(hm_features["has_bid_wall"]) else 0.0,
        ],
        dtype=np.float64,
    )


@register_hypothesis("liquidity_wall")
class LiquidityWallHypothesis(BaseHypothesis):
    """Score ``Up``/``Flat``/``Down`` from connected-component horizontal R/G liquidity walls.

    With ``polarity > 0`` (support/resistance hypothesis):
    - A Bid (`G`) wall lowers ``Down`` probability.
    - An Ask (`R`) wall lowers ``Up`` probability.
    With ``polarity < 0`` (spoofing hypothesis), the directional signs reverse.
    """

    name = "liquidity_wall"
    version = "1.0.0"
    tier = HypothesisTier.TIER_1_HEURISTIC
    required_features = ("lob_heatmap",)

    def __init__(
        self,
        name: str | None = None,
        *,
        width_scale: float = 48.0,
        area_scale: float = 120.0,
        effect_strength: float = 1.4,
        polarity: float = 1.0,
        abstain_when_no_wall: bool = True,
        weights_path: str | Path | None = None,
        **params: Any,
    ) -> None:
        super().__init__(
            name=name,
            width_scale=width_scale,
            area_scale=area_scale,
            effect_strength=effect_strength,
            polarity=polarity,
            abstain_when_no_wall=abstain_when_no_wall,
            **params,
        )
        if width_scale <= 0.0 or area_scale <= 0.0:
            raise ValueError("width_scale and area_scale must be strictly positive")
        self.width_scale = float(width_scale)
        self.area_scale = float(area_scale)
        self.effect_strength = float(effect_strength)
        self.polarity = float(polarity)
        self.abstain_when_no_wall = bool(abstain_when_no_wall)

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
    ) -> LiquidityWallHypothesis:
        """Fit standardized L2-regularized multinomial logistic regression on 6 wall features."""
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_indices, dtype=np.int64).ravel()
        if x_arr.ndim != 2 or x_arr.shape[1] != 6:
            raise ValueError(f"Expected X shape (N, 6), got {x_arr.shape}")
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

        w = np.zeros((6, n_classes), dtype=np.float64)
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
        """Predict class probabilities for a batch ``(N, 6)`` using fitted weights."""
        if (
            not self.is_fitted
            or self._weights is None
            or self._bias is None
            or self._mean is None
            or self._std is None
        ):
            raise RuntimeError("LiquidityWallHypothesis must be fitted before matrix prediction")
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
            raise RuntimeError("Cannot save weights for an unfitted LiquidityWallHypothesis")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            mean=self._mean,
            std=self._std,
            weights=self._weights,
            bias=self._bias,
        )
        meta_path = target.with_suffix(".json")
        meta_path.write_text(json.dumps({"classes": list(self._classes)}), encoding="utf-8")

    def load_weights(self, path: str | Path) -> LiquidityWallHypothesis:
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
        """Predict class distribution from detected horizontal Ask/Bid liquidity walls."""
        hm = ctx.get("lob_heatmap")
        ask_w = float(hm["ask_cc_max_width"])
        ask_a = float(hm["ask_cc_max_area"])
        has_ask = bool(hm["has_ask_wall"])
        bid_w = float(hm["bid_cc_max_width"])
        bid_a = float(hm["bid_cc_max_area"])
        has_bid = bool(hm["has_bid_wall"])

        signals: dict[str, Any] = {
            "ask_cc_max_width": ask_w,
            "ask_cc_max_area": ask_a,
            "has_ask_wall": has_ask,
            "bid_cc_max_width": bid_w,
            "bid_cc_max_area": bid_a,
            "has_bid_wall": has_bid,
            "is_fitted": self.is_fitted,
        }

        if (
            self.is_fitted
            and self._classes is not None
            and self._classes == label_space.classes
        ):
            vec = extract_liquidity_wall_vector(hm)[None, :]
            probs = self.predict_proba_matrix(vec)[0]
            raw_scores = {cls: float(probs[i]) for i, cls in enumerate(label_space.classes)}
            return ok_output(
                self,
                raw_scores=raw_scores,
                confidence=float(np.max(probs)),
                signals=signals,
                reason="fitted liquidity wall model",
            )

        if not has_ask and not has_bid and self.abstain_when_no_wall:
            return abstain_output(
                self,
                reason="no horizontal liquidity wall detected in ask or bid channel",
                signals=signals,
            )

        ask_s = (
            float(np.clip(0.6 * (ask_w / self.width_scale) + 0.4 * (ask_a / self.area_scale), 0, 1))
            if has_ask
            else 0.0
        )
        bid_s = (
            float(np.clip(0.6 * (bid_w / self.width_scale) + 0.4 * (bid_a / self.area_scale), 0, 1))
            if has_bid
            else 0.0
        )
        eff = self.effect_strength * self.polarity

        logits_map = {
            "Up": -eff * ask_s + 0.3 * eff * bid_s,
            "Flat": 0.0,
            "Down": -eff * bid_s + 0.3 * eff * ask_s,
        }
        logits = np.array([logits_map.get(cls, 0.0) for cls in label_space.classes])
        probs = _softmax(logits)
        raw_scores = {cls: float(probs[i]) for i, cls in enumerate(label_space.classes)}

        if has_ask and has_bid:
            reason = "both ask and bid walls detected"
        elif has_bid:
            reason = "bid wall detected"
        elif has_ask:
            reason = "ask wall detected"
        else:
            reason = "no wall detected"

        return ok_output(
            self,
            raw_scores=raw_scores,
            confidence=float(np.max(probs)),
            signals=signals,
            reason=reason,
        )

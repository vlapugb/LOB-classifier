"""Quality gating tailored for sparse LOB heatmap images."""

from __future__ import annotations

import numpy as np

from lob_classifier.domain.config import QualityConfig
from lob_classifier.domain.models import QualityReport


class QualityGate:
    """Validates frame geometry, sparsity, side presence, edge activity, and saturation."""

    def __init__(self, config: QualityConfig) -> None:
        self._config = config

    @property
    def config(self) -> QualityConfig:
        """Return the quality gate configuration."""
        return self._config

    def evaluate(
        self,
        rgb: np.ndarray,
        ask_channel: int = 0,
        bid_channel: int = 1,
    ) -> QualityReport:
        """Evaluate an ``(H, W, 3)`` RGB heatmap against configured quality thresholds."""
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB array, got shape {rgb.shape}")
        if ask_channel not in (0, 1, 2) or bid_channel not in (0, 1, 2):
            raise ValueError(
                f"Channel indices must be in {{0, 1, 2}}, got ask={ask_channel}, bid={bid_channel}"
            )
        if ask_channel == bid_channel:
            raise ValueError("ask_channel and bid_channel must be different")

        cfg = self._config
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        total_pixels = width * height
        reasons: list[str] = []

        if cfg.expected_width is not None and width != cfg.expected_width:
            reasons.append(f"unexpected width: expected {cfg.expected_width}, got {width}")
        if cfg.expected_height is not None and height != cfg.expected_height:
            reasons.append(f"unexpected height: expected {cfg.expected_height}, got {height}")

        if width < cfg.min_width:
            reasons.append(f"width {width} is below minimum {cfg.min_width}")
        if height < cfg.min_height:
            reasons.append(f"height {height} is below minimum {cfg.min_height}")

        ask = rgb[:, :, ask_channel]
        bid = rgb[:, :, bid_channel]
        occupied = (ask > 0) | (bid > 0)
        occupied_count = int(occupied.sum())
        occupied_ratio = occupied_count / total_pixels if total_pixels > 0 else 0.0

        if occupied_ratio < cfg.min_occupied_ratio:
            reasons.append(
                f"occupied ratio {occupied_ratio:.4f} is below minimum {cfg.min_occupied_ratio:.4f}"
            )
        if occupied_ratio > cfg.max_occupied_ratio:
            reasons.append(
                f"occupied ratio {occupied_ratio:.4f} exceeds maximum {cfg.max_occupied_ratio:.4f}"
            )

        ask_pixels = int((ask > 0).sum())
        bid_pixels = int((bid > 0).sum())
        if cfg.require_both_sides:
            if ask_pixels == 0:
                reasons.append("missing ask-side pixels")
            if bid_pixels == 0:
                reasons.append("missing bid-side pixels")

        right_cols = min(cfg.right_edge_cols, width)
        right_edge_occupied_pixels = (
            int(occupied[:, width - right_cols :].sum()) if right_cols > 0 else 0
        )
        if right_edge_occupied_pixels < cfg.min_right_edge_occupied_pixels:
            reasons.append(
                f"insufficient right-edge activity: {right_edge_occupied_pixels} "
                f"< {cfg.min_right_edge_occupied_pixels} in last {right_cols} columns"
            )

        saturated_mask = occupied & ((ask == 255) | (bid == 255))
        saturated_ratio = int(saturated_mask.sum()) / occupied_count if occupied_count > 0 else 0.0
        if saturated_ratio > cfg.max_saturated_ratio:
            reasons.append(
                f"saturated ratio {saturated_ratio:.4f} exceeds maximum "
                f"{cfg.max_saturated_ratio:.4f}"
            )

        unused_channel = next(iter({0, 1, 2} - {ask_channel, bid_channel}))
        unused_channel_mean = float(rgb[:, :, unused_channel].mean()) if total_pixels > 0 else 0.0
        if cfg.check_blue_channel_empty and unused_channel_mean > cfg.max_blue_mean:
            reasons.append(
                f"unused channel {unused_channel} mean {unused_channel_mean:.2f} "
                f"exceeds maximum {cfg.max_blue_mean:.2f}"
            )

        metrics: dict[str, float] = {
            "width": float(width),
            "height": float(height),
            "occupied_ratio": float(occupied_ratio),
            "ask_pixels": float(ask_pixels),
            "bid_pixels": float(bid_pixels),
            "right_edge_occupied_pixels": float(right_edge_occupied_pixels),
            "saturated_ratio": float(saturated_ratio),
            "unused_channel_mean": unused_channel_mean,
        }
        return QualityReport(
            passed=len(reasons) == 0,
            reasons=tuple(reasons),
            metrics=metrics,
        )

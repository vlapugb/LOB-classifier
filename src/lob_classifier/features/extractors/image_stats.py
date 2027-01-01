"""Basic RGB image statistics extractor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from lob_classifier.domain import NormalizedImage

if TYPE_CHECKING:
    from lob_classifier.features.context import FeatureContext


class ImageStatsExtractor:
    """Extract basic occupancy, channel moment, and gradient energy statistics."""

    def __init__(self, name: str = "image_stats", version: str = "1.0.0") -> None:
        self._name = name
        self._version = version

    @property
    def name(self) -> str:
        """Registered feature name."""
        return self._name

    @property
    def version(self) -> str:
        """Extractor version string."""
        return self._version

    def compute(self, image: NormalizedImage, ctx: FeatureContext) -> dict[str, Any]:
        """Compute summary image statistics for ``image``."""
        rgb = image.rgb
        height, width, _ = rgb.shape
        rgb_f = rgb.astype(np.float32)

        occupied_mask = np.any(rgb > 0, axis=2)
        r_ch = rgb_f[:, :, 0]
        g_ch = rgb_f[:, :, 1]
        b_ch = rgb_f[:, :, 2]

        gray = rgb_f.mean(axis=2)
        gx_energy = float(np.mean(np.diff(gray, axis=1) ** 2)) if width > 1 else 0.0
        gy_energy = float(np.mean(np.diff(gray, axis=0) ** 2)) if height > 1 else 0.0

        return {
            "height": int(height),
            "width": int(width),
            "occupied_ratio": float(occupied_mask.mean()),
            "r_mean": float(r_ch.mean()),
            "g_mean": float(g_ch.mean()),
            "b_mean": float(b_ch.mean()),
            "r_std": float(r_ch.std()),
            "g_std": float(g_ch.std()),
            "b_std": float(b_ch.std()),
            "r_occupied_ratio": float((rgb[:, :, 0] > 0).mean()),
            "g_occupied_ratio": float((rgb[:, :, 1] > 0).mean()),
            "gradient_energy": gx_energy + gy_energy,
        }

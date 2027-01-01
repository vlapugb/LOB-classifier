"""Shared pytest fixtures for LOB-classifier tests."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def sample_lob_rgb() -> np.ndarray:
    """Create a deterministic valid 128x128 RGB LOB heatmap (R=Ask, G=Bid, B=0)."""
    grid = np.zeros((128, 64, 3), dtype=np.uint8)
    for t in range(64):
        mid = 64 - (t // 16)
        grid[mid - 10 : mid, t, 0] = 140  # Ask volume (red) above mid
        grid[mid + 1 : mid + 11, t, 1] = 160  # Bid volume (green) below mid
    return np.repeat(grid, 2, axis=1)

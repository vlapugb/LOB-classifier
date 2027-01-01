"""ROI cropping and read-only array utilities for ingestion."""

from __future__ import annotations

import numpy as np

from lob_classifier.domain.config import ROIConfig


def make_readonly(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous read-only numpy array, copying if writeable or non-contiguous."""
    result = arr.copy(order="C") if (arr.flags.writeable or not arr.flags.c_contiguous) else arr
    result.setflags(write=False)
    return result


def apply_roi_crop(rgb: np.ndarray, roi: ROIConfig | None) -> tuple[np.ndarray, bool]:
    """Apply an optional ROI crop to an RGB array and return ``(readonly_rgb, roi_applied)``."""
    if roi is None:
        return make_readonly(rgb), False

    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    if roi.relative:
        x0 = round(roi.left * width)
        y0 = round(roi.top * height)
        x1 = round(roi.right * width)
        y1 = round(roi.bottom * height)
    else:
        x0 = round(roi.left)
        y0 = round(roi.top)
        x1 = round(roi.right)
        y1 = round(roi.bottom)

    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))

    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"ROI crop produces an empty region for image size ({width}, {height}): "
            f"x=[{x0}, {x1}), y=[{y0}, {y1})"
        )

    cropped = rgb[y0:y1, x0:x1, :]
    return make_readonly(cropped), True

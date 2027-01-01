"""Spatial patch histogram embeddings and pluggable vision embedding extractor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from lob_classifier.domain import NormalizedImage

if TYPE_CHECKING:
    from lob_classifier.features.context import FeatureContext


def _l2_normalize_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Embedding must be a 1D vector, got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros(arr.shape, dtype=np.float32)
    out: np.ndarray = np.ascontiguousarray(arr / norm, dtype=np.float32)
    return out


@runtime_checkable
class VisionEmbeddingBackend(Protocol):
    """Protocol for pluggable image embedding backends (patch, CLIP, DINOv2, etc.)."""

    @property
    def name(self) -> str:
        """Backend identifier."""
        ...

    @property
    def version(self) -> str:
        """Backend version string used for cache keying."""
        ...

    def embed(self, image: NormalizedImage) -> np.ndarray:
        """Produce a 1D embedding vector for ``image``."""
        ...


class PatchHistogramEmbeddingBackend:
    """Deterministic L2-normalized spatial patch histogram over R/G tick grids."""

    def __init__(
        self,
        grid_rows: int = 8,
        grid_cols: int = 8,
        horizontal_stride: int = 2,
        ask_channel: int = 0,
        bid_channel: int = 1,
        name: str = "patch_histogram",
        version: str = "1.0.0",
    ) -> None:
        if grid_rows < 1 or grid_cols < 1:
            raise ValueError(
                f"grid_rows and grid_cols must be >= 1, got ({grid_rows}, {grid_cols})"
            )
        if horizontal_stride < 1:
            raise ValueError(f"horizontal_stride must be >= 1, got {horizontal_stride}")
        if not (0 <= ask_channel <= 2 and 0 <= bid_channel <= 2):
            raise ValueError("ask_channel and bid_channel must be in {0, 1, 2}")
        if ask_channel == bid_channel:
            raise ValueError("ask_channel and bid_channel must be different")

        self._grid_rows = grid_rows
        self._grid_cols = grid_cols
        self._horizontal_stride = horizontal_stride
        self._ask_channel = ask_channel
        self._bid_channel = bid_channel
        self._name = name
        self._version = version

    @property
    def name(self) -> str:
        """Backend name."""
        return self._name

    @property
    def version(self) -> str:
        """Backend version."""
        return self._version

    def embed(self, image: NormalizedImage) -> np.ndarray:
        """Compute L2-normalized patch statistics and global row/col profiles."""
        grid = image.get_tick_grid(self._horizontal_stride)
        height, width, _ = grid.shape
        ask = grid[:, :, self._ask_channel].astype(np.float32) / 255.0
        bid = grid[:, :, self._bid_channel].astype(np.float32) / 255.0

        row_chunks = np.array_split(np.arange(height), self._grid_rows)
        col_chunks = np.array_split(np.arange(width), self._grid_cols)

        parts: list[float] = []
        for r_idx in row_chunks:
            for c_idx in col_chunks:
                if r_idx.size == 0 or c_idx.size == 0:
                    parts.extend((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                    continue
                ask_patch = ask[np.ix_(r_idx, c_idx)]
                bid_patch = bid[np.ix_(r_idx, c_idx)]
                parts.extend(
                    (
                        float(ask_patch.mean()),
                        float((ask_patch > 0.0).mean()),
                        float(np.max(ask_patch)),
                        float(bid_patch.mean()),
                        float((bid_patch > 0.0).mean()),
                        float(np.max(bid_patch)),
                    )
                )

        # Global row profiles (price distribution).
        for r_idx in row_chunks:
            if r_idx.size == 0:
                parts.extend((0.0, 0.0))
            else:
                parts.append(float(ask[r_idx, :].mean()))
                parts.append(float(bid[r_idx, :].mean()))

        # Global column profiles (time distribution).
        for c_idx in col_chunks:
            if c_idx.size == 0:
                parts.extend((0.0, 0.0))
            else:
                parts.append(float(ask[:, c_idx].mean()))
                parts.append(float(bid[:, c_idx].mean()))

        raw = np.asarray(parts, dtype=np.float32)
        return _l2_normalize_vector(raw)


class VisionEmbeddingExtractor:
    """FeatureExtractor wrapper delegating to a VisionEmbeddingBackend."""

    def __init__(
        self,
        backend: VisionEmbeddingBackend | None = None,
        name: str = "vision_embedding",
    ) -> None:
        self._backend: VisionEmbeddingBackend = (
            backend if backend is not None else PatchHistogramEmbeddingBackend()
        )
        self._name = name

    @property
    def name(self) -> str:
        """Registered feature name."""
        return self._name

    @property
    def version(self) -> str:
        """Mirror the underlying backend version for cache keying."""
        return self._backend.version

    @property
    def backend(self) -> VisionEmbeddingBackend:
        """Underlying embedding backend instance."""
        return self._backend

    def compute(self, image: NormalizedImage, ctx: FeatureContext) -> np.ndarray:
        """Compute and L2-normalize an embedding vector for ``image``."""
        raw = self._backend.embed(image)
        return _l2_normalize_vector(raw)

"""Deterministic synthetic LOB heatmap generator matching the dataset pixel format."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from lob_classifier.domain.models import RawImagePayload, SampleMetadata
from lob_classifier.evaluation.dataset import DatasetSample, TargetInfo

_HEIGHT = 128
_TICKS = 64
_LEVELS = 10
_SUPPORTED_LABELS = ("Up", "Flat", "Down")


class SyntheticLOBHeatmapGenerator:
    """Generates reproducible 128x128 uint8 RGB LOB heatmaps (R=Ask, G=Bid, B=0)."""

    def __init__(
        self,
        seed: int = 42,
        center_row: int = 64,
        intensity_min: float = 25.0,
        intensity_span: float = 230.0,
    ) -> None:
        self.seed = seed
        self.center_row = center_row
        self.intensity_min = intensity_min
        self.intensity_span = intensity_span
        self._rng = np.random.default_rng(seed)

    def _encode_intensity(self, norm_volume: np.ndarray) -> np.ndarray:
        clipped = np.clip(norm_volume, 0.0, 1.0)
        encoded = np.rint(self.intensity_min + self.intensity_span * clipped)
        result: np.ndarray = np.clip(encoded, 0.0, 255.0).astype(np.uint8)
        return result

    def generate_heatmap(self, label: str) -> np.ndarray:
        """Generate a single 128x128x3 uint8 RGB heatmap for ``Up``, ``Flat``, or ``Down``."""
        if label not in _SUPPORTED_LABELS:
            raise ValueError(
                f"Unsupported label {label!r}; expected one of {_SUPPORTED_LABELS}"
            )

        grid = np.zeros((_HEIGHT, _TICKS, 3), dtype=np.uint8)
        time_axis = np.linspace(0.0, 1.0, _TICKS)
        noise = self._rng.uniform(-0.8, 0.8, size=_TICKS)

        if label == "Up":
            # Price rises -> mid_row decreases in image coordinates.
            mid_curve = self.center_row + 3.0 - 7.0 * time_axis + noise
            ask_low, ask_high = 0.18, 0.42
            bid_low, bid_high = 0.58, 0.90
        elif label == "Down":
            # Price falls -> mid_row increases in image coordinates.
            mid_curve = self.center_row - 3.0 + 7.0 * time_axis + noise
            ask_low, ask_high = 0.58, 0.90
            bid_low, bid_high = 0.18, 0.42
        else:
            mid_curve = self.center_row + np.sin(time_axis * 2.0 * np.pi) + 0.5 * noise
            ask_low, ask_high = 0.35, 0.62
            bid_low, bid_high = 0.35, 0.62

        # Slight depth decay further away from the touch.
        decay = np.linspace(1.0, 0.65, _LEVELS)
        for t in range(_TICKS):
            mid = int(np.clip(round(float(mid_curve[t])), _LEVELS, _HEIGHT - _LEVELS - 1))
            ask_raw = self._rng.uniform(ask_low, ask_high, size=_LEVELS) * decay
            bid_raw = self._rng.uniform(bid_low, bid_high, size=_LEVELS) * decay

            grid[mid - _LEVELS : mid, t, 0] = self._encode_intensity(ask_raw[::-1])
            grid[mid + 1 : mid + 1 + _LEVELS, t, 1] = self._encode_intensity(bid_raw)

        # Stretch horizontally by 2x to match the 64-tick -> 128-pixel dataset layout.
        return np.repeat(grid, 2, axis=1)

    def generate_dataset(
        self,
        samples_per_class: int = 20,
        *,
        start_timestamp: datetime | None = None,
        step_seconds: float = 50.0,
        symbol: str = "SYNTH",
    ) -> list[DatasetSample]:
        """Generate a chronologically ordered balanced synthetic dataset."""
        if samples_per_class < 0:
            raise ValueError(f"samples_per_class must be non-negative, got {samples_per_class}")

        base_ts = (
            start_timestamp
            if start_timestamp is not None
            else datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        )
        samples: list[DatasetSample] = []
        idx = 0
        for _ in range(samples_per_class):
            for label in _SUPPORTED_LABELS:
                rgb = self.generate_heatmap(label)
                ts = base_ts + timedelta(seconds=idx * step_seconds)
                jitter = float(self._rng.normal(0.0, 2.0))
                if label == "Up":
                    ret_k40 = 8.0 + jitter
                elif label == "Down":
                    ret_k40 = -8.0 + jitter
                else:
                    ret_k40 = jitter

                metadata = SampleMetadata(
                    sample_id=f"synth_{idx:05d}",
                    timestamp=ts,
                    symbol=symbol,
                    source="synthetic",
                    extra={},
                )
                target = TargetInfo(
                    true_label=label,
                    ret_k40_bps=ret_k40,
                    ret_k20_bps=0.5 * ret_k40,
                    split="synthetic",
                )
                samples.append(
                    DatasetSample(
                        payload=RawImagePayload(array=rgb, metadata=metadata),
                        target=target,
                    )
                )
                idx += 1
        return samples

    @staticmethod
    def make_blank_image() -> np.ndarray:
        """Return an all-zero 128x128x3 uint8 image for quality-gate testing."""
        return np.zeros((_HEIGHT, _TICKS * 2, 3), dtype=np.uint8)

    @staticmethod
    def make_corrupt_bytes() -> bytes:
        """Return invalid PNG bytes for ingestion error-handling tests."""
        return b"not-a-valid-png-image"

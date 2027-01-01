"""Ingestion stage orchestration producing NormalizedImage instances."""

from __future__ import annotations

from lob_classifier.domain.config import IngestionConfig
from lob_classifier.domain.models import NormalizedImage, RawImagePayload
from lob_classifier.ingestion.hashing import compute_content_hash, compute_dhash
from lob_classifier.ingestion.loader import load_rgb_array
from lob_classifier.ingestion.preprocessing import apply_roi_crop
from lob_classifier.ingestion.quality import QualityGate


class IngestionStage:
    """Executes load -> ROI crop -> quality gate -> content/perceptual hashing."""

    def __init__(
        self,
        config: IngestionConfig,
        ask_channel: int = 0,
        bid_channel: int = 1,
    ) -> None:
        self._config = config
        self._ask_channel = ask_channel
        self._bid_channel = bid_channel
        self._quality_gate = QualityGate(config.quality)

    @property
    def config(self) -> IngestionConfig:
        """Return the ingestion configuration."""
        return self._config

    def run(self, payload: RawImagePayload) -> NormalizedImage:
        """Normalize a raw image payload into an immutable NormalizedImage."""
        raw_rgb = load_rgb_array(
            payload,
            max_file_bytes=self._config.max_file_bytes,
            max_pixels=self._config.max_pixels,
        )
        original_size = (int(raw_rgb.shape[1]), int(raw_rgb.shape[0]))

        cropped_rgb, roi_applied = apply_roi_crop(raw_rgb, self._config.roi)
        cropped_size = (int(cropped_rgb.shape[1]), int(cropped_rgb.shape[0]))

        quality_report = self._quality_gate.evaluate(
            cropped_rgb,
            ask_channel=self._ask_channel,
            bid_channel=self._bid_channel,
        )
        content_hash = compute_content_hash(cropped_rgb)
        phash = compute_dhash(cropped_rgb, hash_size=self._config.dhash_size)

        return NormalizedImage(
            rgb=cropped_rgb,
            original_size=original_size,
            cropped_size=cropped_size,
            roi_applied=roi_applied,
            content_hash=content_hash,
            phash=phash,
            quality_report=quality_report,
            metadata=payload.metadata,
        )

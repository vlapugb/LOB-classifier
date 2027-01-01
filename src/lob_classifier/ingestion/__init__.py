"""Ingestion stage: safe image loading, ROI cropping, quality gating, and hashing."""

from lob_classifier.ingestion.hashing import (
    compute_content_hash,
    compute_dhash,
    hamming_distance,
)
from lob_classifier.ingestion.loader import IngestionError, load_rgb_array
from lob_classifier.ingestion.pipeline import IngestionStage
from lob_classifier.ingestion.preprocessing import apply_roi_crop, make_readonly
from lob_classifier.ingestion.quality import QualityGate

__all__ = [
    "IngestionError",
    "IngestionStage",
    "QualityGate",
    "apply_roi_crop",
    "compute_content_hash",
    "compute_dhash",
    "hamming_distance",
    "load_rgb_array",
    "make_readonly",
]

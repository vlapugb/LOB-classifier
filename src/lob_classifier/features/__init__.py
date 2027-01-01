"""Lazy single-flight feature extraction, caching, causal indexes, and extractors."""

from lob_classifier.features.base import FeatureExtractor, FeatureRegistry
from lob_classifier.features.cache import (
    FeatureCache,
    FeatureCacheKey,
    InMemoryLRUCache,
    NullCache,
)
from lob_classifier.features.context import FeatureContext
from lob_classifier.features.extractors import (
    ImageStatsExtractor,
    LOBHeatmapExtractor,
    PatchHistogramEmbeddingBackend,
    VisionEmbeddingBackend,
    VisionEmbeddingExtractor,
)
from lob_classifier.features.similarity import (
    DuplicateCache,
    DuplicateEntry,
    DuplicateMatch,
    SimilarityEntry,
    SimilarityIndex,
    SimilarityMatch,
)

__all__ = [
    "DuplicateCache",
    "DuplicateEntry",
    "DuplicateMatch",
    "FeatureCache",
    "FeatureCacheKey",
    "FeatureContext",
    "FeatureExtractor",
    "FeatureRegistry",
    "ImageStatsExtractor",
    "InMemoryLRUCache",
    "LOBHeatmapExtractor",
    "NullCache",
    "PatchHistogramEmbeddingBackend",
    "SimilarityEntry",
    "SimilarityIndex",
    "SimilarityMatch",
    "VisionEmbeddingBackend",
    "VisionEmbeddingExtractor",
]

"""Lazy, memoized, single-flight feature context."""

from __future__ import annotations

import threading
import time
from typing import Any

from lob_classifier.domain import FeatureEvent, NormalizedImage
from lob_classifier.features.base import FeatureRegistry
from lob_classifier.features.cache import FeatureCache
from lob_classifier.features.similarity import DuplicateCache, SimilarityIndex

_MISSING = object()


class FeatureContext:
    """Per-request lazy feature accessor with single-flight execution."""

    def __init__(
        self,
        image: NormalizedImage,
        registry: FeatureRegistry,
        cache: FeatureCache | None = None,
        similarity_index: SimilarityIndex | None = None,
        duplicate_cache: DuplicateCache | None = None,
        causal_embargo_seconds: float = 30.0,
        allow_cache_lookup: bool = True,
    ) -> None:
        self._image = image
        self._registry = registry
        self._cache = cache
        self._similarity_index = similarity_index
        self._duplicate_cache = duplicate_cache
        self._causal_embargo_seconds = causal_embargo_seconds
        self._allow_cache_lookup = allow_cache_lookup

        self._memo: dict[str, Any] = {}
        self._key_locks: dict[str, threading.Lock] = {}
        self._events: list[FeatureEvent] = []
        self._state_lock = threading.Lock()

    @property
    def image(self) -> NormalizedImage:
        """The normalized input image for this request."""
        return self._image

    @property
    def similarity_index(self) -> SimilarityIndex | None:
        """Optional causal cosine similarity index."""
        return self._similarity_index

    @property
    def duplicate_cache(self) -> DuplicateCache | None:
        """Optional causal exact/dHash duplicate cache."""
        return self._duplicate_cache

    @property
    def causal_embargo_seconds(self) -> float:
        """Embargo window in seconds for causal lookups."""
        return self._causal_embargo_seconds

    @property
    def allow_cache_lookup(self) -> bool:
        """Whether external cache lookups are enabled for this context."""
        return self._allow_cache_lookup

    @property
    def events(self) -> list[FeatureEvent]:
        """Return a shallow copy of recorded FeatureEvent telemetry entries."""
        with self._state_lock:
            return list(self._events)

    def get(self, feature_name: str) -> Any:
        """Return a feature value, computing it at most once across concurrent callers."""
        with self._state_lock:
            memoized = self._memo.get(feature_name, _MISSING)
            if memoized is not _MISSING:
                return memoized
            extractor = self._registry.get(feature_name)
            key_lock = self._key_locks.setdefault(feature_name, threading.Lock())

        with key_lock:
            with self._state_lock:
                memoized = self._memo.get(feature_name, _MISSING)
                if memoized is not _MISSING:
                    return memoized

            t0 = time.perf_counter()
            cache_key = (self._image.content_hash, feature_name, extractor.version)

            if self._allow_cache_lookup and self._cache is not None:
                hit, cached_value = self._cache.get(cache_key)
                if hit:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    with self._state_lock:
                        self._memo[feature_name] = cached_value
                        self._events.append(
                            FeatureEvent(
                                name=feature_name,
                                version=extractor.version,
                                cache_hit=True,
                                latency_ms=latency_ms,
                                error=None,
                            )
                        )
                    return cached_value

            try:
                value = extractor.compute(self._image, self)
            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                with self._state_lock:
                    self._events.append(
                        FeatureEvent(
                            name=feature_name,
                            version=extractor.version,
                            cache_hit=False,
                            latency_ms=latency_ms,
                            error=str(exc),
                        )
                    )
                raise

            latency_ms = (time.perf_counter() - t0) * 1000.0
            if self._allow_cache_lookup and self._cache is not None:
                self._cache.set(cache_key, value)

            with self._state_lock:
                self._memo[feature_name] = value
                self._events.append(
                    FeatureEvent(
                        name=feature_name,
                        version=extractor.version,
                        cache_hit=False,
                        latency_ms=latency_ms,
                        error=None,
                    )
                )
            return value

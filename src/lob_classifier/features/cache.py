"""Thread-safe feature caches."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Protocol, runtime_checkable

FeatureCacheKey = tuple[str, str, str]


@runtime_checkable
class FeatureCache(Protocol):
    """Protocol for external feature result caches."""

    def get(self, key: FeatureCacheKey) -> tuple[bool, Any]:
        """Return ``(hit, value)`` for ``key``."""
        ...

    def set(self, key: FeatureCacheKey, value: Any) -> None:
        """Store ``value`` under ``key``."""
        ...

    def clear(self) -> None:
        """Remove all cached entries."""
        ...

    def __len__(self) -> int:
        """Return the current number of cached entries."""
        ...


class InMemoryLRUCache:
    """Thread-safe bounded LRU cache backed by an OrderedDict."""

    def __init__(self, max_size: int = 512) -> None:
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        self._max_size = max_size
        self._entries: OrderedDict[FeatureCacheKey, Any] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def max_size(self) -> int:
        """Maximum number of entries retained in the cache."""
        return self._max_size

    def get(self, key: FeatureCacheKey) -> tuple[bool, Any]:
        """Look up ``key``, promoting it to most-recently-used on hit."""
        with self._lock:
            if key not in self._entries:
                return (False, None)
            self._entries.move_to_end(key)
            return (True, self._entries[key])

    def set(self, key: FeatureCacheKey, value: Any) -> None:
        """Insert or update ``key``, evicting the least-recently-used entry if full."""
        with self._lock:
            if key in self._entries:
                self._entries[key] = value
                self._entries.move_to_end(key)
                return
            self._entries[key] = value
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Remove all entries from the cache."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        """Return the current number of cached entries."""
        with self._lock:
            return len(self._entries)


class NullCache:
    """No-op cache implementation that always misses."""

    def get(self, key: FeatureCacheKey) -> tuple[bool, Any]:
        """Always return a cache miss."""
        return (False, None)

    def set(self, key: FeatureCacheKey, value: Any) -> None:
        """Discard the value without storing it."""

    def clear(self) -> None:
        """No-op clear."""

    def __len__(self) -> int:
        """Always report zero cached entries."""
        return 0

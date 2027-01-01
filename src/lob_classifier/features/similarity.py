"""Causal similarity and duplicate lookup indexes."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SimilarityEntry:
    """Indexed embedding vector with metadata for causal kNN search."""

    item_id: str
    vector: np.ndarray
    label: str
    timestamp: datetime | None = None
    symbol: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimilarityMatch:
    """Cosine similarity search match."""

    entry: SimilarityEntry
    score: float


@dataclass(frozen=True)
class DuplicateEntry:
    """Indexed image fingerprint for exact SHA-256 and dHash lookup."""

    item_id: str
    content_hash: str
    phash: str
    label: str
    timestamp: datetime | None = None
    symbol: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DuplicateMatch:
    """Exact or near-duplicate lookup match."""

    entry: DuplicateEntry
    exact: bool
    distance: int


def _hamming_distance(a: str, b: str) -> int:
    """Compute bit-level Hamming distance between two equal-length hex digests."""
    if not a or not b:
        raise ValueError("Hex hash strings must be non-empty")
    if len(a) != len(b):
        raise ValueError(f"Hex hash lengths must match, got {len(a)} and {len(b)}")
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _normalize_timestamp_pair(
    candidate_ts: datetime, query_ts: datetime
) -> tuple[datetime, datetime]:
    """Normalize a candidate/query timestamp pair so both share awareness."""
    cand_aware = candidate_ts.tzinfo is not None and candidate_ts.utcoffset() is not None
    query_aware = query_ts.tzinfo is not None and query_ts.utcoffset() is not None
    if cand_aware and query_aware:
        return (candidate_ts.astimezone(UTC), query_ts.astimezone(UTC))
    if not cand_aware and not query_aware:
        return (candidate_ts, query_ts)
    if cand_aware:
        return (candidate_ts.astimezone(UTC), query_ts.replace(tzinfo=UTC))
    return (candidate_ts.replace(tzinfo=UTC), query_ts.astimezone(UTC))


def _is_causal(
    candidate_ts: datetime | None,
    query_ts: datetime | None,
    embargo_seconds: float,
    symbol_filter: str | None,
    candidate_symbol: str | None = None,
) -> bool:
    """Return True if a candidate satisfies symbol and causal embargo constraints."""
    if (
        symbol_filter is not None
        and candidate_symbol is not None
        and candidate_symbol != symbol_filter
    ):
        return False
    if query_ts is not None and candidate_ts is not None:
        c_ts, q_ts = _normalize_timestamp_pair(candidate_ts, query_ts)
        cutoff = q_ts - timedelta(seconds=embargo_seconds)
        if c_ts > cutoff:
            return False
    return True


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Convert a 1D vector to a contiguous L2-normalized float32 copy."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-12:
        return np.zeros(arr.shape, dtype=np.float32)
    out: np.ndarray = (arr / norm).astype(np.float32, copy=False)
    return out


class SimilarityIndex:
    """Thread-safe cosine similarity index with causal embargo filtering."""

    def __init__(self) -> None:
        self._entries: list[SimilarityEntry] = []
        self._dim: int | None = None
        self._lock = threading.Lock()

    def _append_locked(
        self,
        item_id: str,
        vector: np.ndarray,
        label: str,
        timestamp: datetime | None,
        symbol: str | None,
        extra: dict[str, Any] | None,
    ) -> None:
        norm_vec = _l2_normalize(vector)
        norm_vec.setflags(write=False)
        if self._dim is None:
            self._dim = int(norm_vec.shape[0])
        elif int(norm_vec.shape[0]) != self._dim:
            raise ValueError(
                f"Vector dimension mismatch: expected {self._dim}, got {norm_vec.shape[0]}"
            )
        self._entries.append(
            SimilarityEntry(
                item_id=item_id,
                vector=norm_vec,
                label=label,
                timestamp=timestamp,
                symbol=symbol,
                extra=dict(extra) if extra is not None else {},
            )
        )

    def add(
        self,
        item_id: str,
        vector: np.ndarray,
        label: str,
        timestamp: datetime | None = None,
        symbol: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Add a single vector to the index (L2-normalized internally)."""
        with self._lock:
            self._append_locked(item_id, vector, label, timestamp, symbol, extra)

    def add_many(self, entries: Iterable[SimilarityEntry]) -> None:
        """Add multiple SimilarityEntry instances atomically."""
        with self._lock:
            for entry in entries:
                self._append_locked(
                    item_id=entry.item_id,
                    vector=entry.vector,
                    label=entry.label,
                    timestamp=entry.timestamp,
                    symbol=entry.symbol,
                    extra=entry.extra,
                )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        min_score: float = 0.0,
        query_timestamp: datetime | None = None,
        embargo_seconds: float = 0.0,
        symbol: str | None = None,
    ) -> list[SimilarityMatch]:
        """Search for the top-k causal cosine similarity matches."""
        if embargo_seconds < 0.0:
            raise ValueError(f"embargo_seconds must be >= 0, got {embargo_seconds}")
        if top_k <= 0:
            return []

        q_vec = _l2_normalize(query_vector)
        with self._lock:
            if not self._entries:
                return []
            if self._dim is not None and int(q_vec.shape[0]) != self._dim:
                raise ValueError(
                    f"Query dimension mismatch: expected {self._dim}, got {q_vec.shape[0]}"
                )
            snapshot = list(self._entries)

        matches: list[SimilarityMatch] = []
        for entry in snapshot:
            if not _is_causal(
                entry.timestamp,
                query_timestamp,
                embargo_seconds,
                symbol,
                candidate_symbol=entry.symbol,
            ):
                continue
            score = float(np.dot(entry.vector, q_vec))
            if score >= min_score:
                matches.append(SimilarityMatch(entry=entry, score=score))

        matches.sort(key=lambda m: (-m.score, m.entry.item_id))
        return matches[:top_k]

    def clear(self) -> None:
        """Remove all indexed entries and reset vector dimension."""
        with self._lock:
            self._entries.clear()
            self._dim = None

    def __len__(self) -> int:
        """Return the number of indexed entries."""
        with self._lock:
            return len(self._entries)


class DuplicateCache:
    """Thread-safe exact SHA-256 and perceptual dHash duplicate lookup cache."""

    def __init__(self) -> None:
        self._entries: list[DuplicateEntry] = []
        self._by_hash: dict[str, list[DuplicateEntry]] = {}
        self._lock = threading.Lock()

    def add(
        self,
        item_id: str,
        content_hash: str,
        phash: str,
        label: str,
        timestamp: datetime | None = None,
        symbol: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Add an image fingerprint entry to the cache."""
        entry = DuplicateEntry(
            item_id=item_id,
            content_hash=content_hash,
            phash=phash,
            label=label,
            timestamp=timestamp,
            symbol=symbol,
            extra=dict(extra) if extra is not None else {},
        )
        with self._lock:
            self._entries.append(entry)
            self._by_hash.setdefault(content_hash, []).append(entry)

    def lookup(
        self,
        content_hash: str,
        phash: str,
        max_hamming_distance: int = 6,
        query_timestamp: datetime | None = None,
        embargo_seconds: float = 0.0,
        symbol: str | None = None,
    ) -> DuplicateMatch | None:
        """Find a causal exact SHA-256 match or nearest dHash match within threshold."""
        if embargo_seconds < 0.0:
            raise ValueError(f"embargo_seconds must be >= 0, got {embargo_seconds}")
        if max_hamming_distance < 0:
            raise ValueError(
                f"max_hamming_distance must be >= 0, got {max_hamming_distance}"
            )

        with self._lock:
            exact_candidates = list(self._by_hash.get(content_hash, ()))
            all_candidates = list(self._entries)

        for entry in reversed(exact_candidates):
            if _is_causal(
                entry.timestamp,
                query_timestamp,
                embargo_seconds,
                symbol,
                candidate_symbol=entry.symbol,
            ):
                return DuplicateMatch(entry=entry, exact=True, distance=0)

        if not phash:
            return None

        best_entry: DuplicateEntry | None = None
        best_distance = max_hamming_distance + 1
        for entry in all_candidates:
            if not entry.phash or len(entry.phash) != len(phash):
                continue
            if not _is_causal(
                entry.timestamp,
                query_timestamp,
                embargo_seconds,
                symbol,
                candidate_symbol=entry.symbol,
            ):
                continue
            distance = _hamming_distance(entry.phash, phash)
            if distance <= max_hamming_distance and distance < best_distance:
                best_distance = distance
                best_entry = entry

        if best_entry is None:
            return None
        return DuplicateMatch(entry=best_entry, exact=False, distance=best_distance)

    def clear(self) -> None:
        """Remove all stored duplicate entries."""
        with self._lock:
            self._entries.clear()
            self._by_hash.clear()

    def __len__(self) -> int:
        """Return the number of stored duplicate entries."""
        with self._lock:
            return len(self._entries)

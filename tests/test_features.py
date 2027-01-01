"""Unit tests for the features module."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from lob_classifier.domain import (
    LOBHeatmapFeatureConfig,
    NormalizedImage,
    QualityReport,
    SampleMetadata,
)
from lob_classifier.features import (
    DuplicateCache,
    DuplicateEntry,
    DuplicateMatch,
    FeatureCache,
    FeatureContext,
    FeatureExtractor,
    FeatureRegistry,
    ImageStatsExtractor,
    InMemoryLRUCache,
    LOBHeatmapExtractor,
    NullCache,
    PatchHistogramEmbeddingBackend,
    SimilarityEntry,
    SimilarityIndex,
    SimilarityMatch,
    VisionEmbeddingBackend,
    VisionEmbeddingExtractor,
)


def _make_normalized_image(
    rgb: np.ndarray,
    *,
    content_hash: str = "a" * 64,
    phash: str = "0f0f0f0f0f0f0f0f",
    timestamp: datetime | None = None,
    symbol: str | None = "BTCUSDT",
) -> NormalizedImage:
    h, w, _ = rgb.shape
    return NormalizedImage(
        rgb=rgb,
        original_size=(w, h),
        cropped_size=(w, h),
        roi_applied=False,
        content_hash=content_hash,
        phash=phash,
        quality_report=QualityReport(passed=True),
        metadata=SampleMetadata(sample_id="s1", timestamp=timestamp, symbol=symbol),
    )


def _build_lob_heatmap(
    *,
    mid_start: int = 64,
    mid_end: int = 64,
    ask_intensity: int = 140,
    bid_intensity: int = 160,
    ask_depth: int = 10,
    bid_depth: int = 10,
    half_spread: int = 1,
    wall_channel: int | None = None,
    wall_row: int | None = None,
    wall_intensity: int = 230,
    wall_col_slice: slice | None = None,
    height: int = 128,
    ticks: int = 64,
    stride: int = 2,
) -> np.ndarray:
    grid = np.zeros((height, ticks, 3), dtype=np.uint8)
    for t in range(ticks):
        frac = t / max(ticks - 1, 1)
        mid = round(mid_start + (mid_end - mid_start) * frac)
        ask_low = max(0, mid - half_spread - ask_depth + 1)
        ask_high = max(0, mid - half_spread + 1)
        bid_low = min(height, mid + half_spread)
        bid_high = min(height, mid + half_spread + bid_depth)
        if ask_intensity > 0 and ask_high > ask_low:
            grid[ask_low:ask_high, t, 0] = ask_intensity
        if bid_intensity > 0 and bid_high > bid_low:
            grid[bid_low:bid_high, t, 1] = bid_intensity
    if wall_channel is not None and wall_row is not None:
        cols = wall_col_slice if wall_col_slice is not None else slice(None)
        grid[wall_row, cols, wall_channel] = wall_intensity
    return np.repeat(grid, stride, axis=1)


class _CountingExtractor:
    def __init__(
        self,
        name: str,
        version: str = "1.0.0",
        delay_s: float = 0.0,
        value: Any = 42,
        fail: bool = False,
    ) -> None:
        self.name = name
        self.version = version
        self._delay_s = delay_s
        self._value = value
        self._fail = fail
        self.calls = 0
        self._lock = threading.Lock()

    def compute(self, image: NormalizedImage, ctx: FeatureContext) -> Any:
        with self._lock:
            self.calls += 1
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if self._fail:
            raise RuntimeError(f"{self.name} exploded")
        return self._value


class TestFeatureRegistry:
    def test_register_get_names_contains(self) -> None:
        reg = FeatureRegistry()
        ext = _CountingExtractor("alpha", "1.0.0")
        assert isinstance(ext, FeatureExtractor)
        assert not reg.contains("alpha")
        assert reg.names() == ()

        reg.register(ext)
        assert reg.contains("alpha")
        assert reg.names() == ("alpha",)
        assert reg.get("alpha") is ext

    def test_rejects_duplicate_registration(self) -> None:
        reg = FeatureRegistry()
        reg.register(_CountingExtractor("dup"))
        with pytest.raises(ValueError, match="already registered"):
            reg.register(_CountingExtractor("dup"))

    def test_missing_extractor_raises_key_error(self) -> None:
        reg = FeatureRegistry()
        with pytest.raises(KeyError):
            reg.get("missing")


class TestCaches:
    def test_lru_evicts_oldest_accessed_entry(self) -> None:
        cache = InMemoryLRUCache(max_size=2)
        assert isinstance(cache, FeatureCache)
        k_a = ("h", "A", "1")
        k_b = ("h", "B", "1")
        k_c = ("h", "C", "1")

        cache.set(k_a, 1)
        cache.set(k_b, 2)
        assert len(cache) == 2

        hit_a, val_a = cache.get(k_a)
        assert (hit_a, val_a) == (True, 1)

        cache.set(k_c, 3)
        assert len(cache) == 2
        assert cache.get(k_b) == (False, None)
        assert cache.get(k_a) == (True, 1)
        assert cache.get(k_c) == (True, 3)

    def test_lru_overwrite_refreshes_recency(self) -> None:
        cache = InMemoryLRUCache(max_size=2)
        k_a = ("h", "A", "1")
        k_b = ("h", "B", "1")
        k_c = ("h", "C", "1")
        cache.set(k_a, 1)
        cache.set(k_b, 2)
        cache.set(k_a, 10)
        cache.set(k_c, 3)
        assert cache.get(k_b) == (False, None)
        assert cache.get(k_a) == (True, 10)

    def test_lru_clear_and_invalid_size(self) -> None:
        with pytest.raises(ValueError):
            InMemoryLRUCache(max_size=0)
        with pytest.raises(ValueError):
            InMemoryLRUCache(max_size=-5)

        cache = InMemoryLRUCache(max_size=4)
        cache.set(("h", "A", "1"), 1)
        cache.clear()
        assert len(cache) == 0
        assert cache.get(("h", "A", "1")) == (False, None)

    def test_lru_thread_safety(self) -> None:
        cache = InMemoryLRUCache(max_size=32)
        errors: list[Exception] = []

        def worker(tid: int) -> None:
            try:
                for i in range(100):
                    key = (f"h{tid}", f"f{i % 20}", "1")
                    cache.set(key, i)
                    cache.get(key)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert len(cache) <= 32

    def test_null_cache_always_misses(self) -> None:
        cache = NullCache()
        assert isinstance(cache, FeatureCache)
        key = ("h", "A", "1")
        cache.set(key, 123)
        assert len(cache) == 0
        assert cache.get(key) == (False, None)
        cache.clear()
        assert len(cache) == 0


class TestFeatureContext:
    def test_lazy_unrequested_extractor_never_executes(self, sample_lob_rgb: np.ndarray) -> None:
        reg = FeatureRegistry()
        stats_ext = ImageStatsExtractor()
        emb_ext = _CountingExtractor("vision_embedding", value=np.zeros(4, dtype=np.float32))
        reg.register(stats_ext)
        reg.register(emb_ext)

        img = _make_normalized_image(sample_lob_rgb)
        ctx = FeatureContext(img, reg)
        stats = ctx.get("image_stats")

        assert stats["height"] == 128
        assert stats["width"] == 128
        assert emb_ext.calls == 0
        assert [e.name for e in ctx.events] == ["image_stats"]
        assert ctx.events[0].cache_hit is False
        assert ctx.events[0].error is None

    def test_concurrent_requests_execute_extractor_once(self, sample_lob_rgb: np.ndarray) -> None:
        reg = FeatureRegistry()
        sentinel = object()
        slow = _CountingExtractor("slow_feature", delay_s=0.05, value=sentinel)
        reg.register(slow)

        ctx = FeatureContext(_make_normalized_image(sample_lob_rgb), reg)
        barrier = threading.Barrier(6)
        results: list[Any] = []
        results_lock = threading.Lock()

        def worker() -> None:
            barrier.wait()
            val = ctx.get("slow_feature")
            with results_lock:
                results.append(val)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert slow.calls == 1
        assert len(results) == 6
        assert all(r is sentinel for r in results)
        assert len(ctx.events) == 1

    def test_external_cache_hit_and_version_invalidation(self, sample_lob_rgb: np.ndarray) -> None:
        cache = InMemoryLRUCache(max_size=16)
        img = _make_normalized_image(sample_lob_rgb, content_hash="same_hash")

        reg_v1 = FeatureRegistry()
        ext_v1 = _CountingExtractor("feat", version="1.0.0", value={"v": 1})
        reg_v1.register(ext_v1)

        ctx1 = FeatureContext(img, reg_v1, cache=cache)
        assert ctx1.get("feat") == {"v": 1}
        assert ext_v1.calls == 1
        assert ctx1.events[0].cache_hit is False

        # Second context sharing cache hits without recomputing
        ctx2 = FeatureContext(img, reg_v1, cache=cache)
        assert ctx2.get("feat") == {"v": 1}
        assert ext_v1.calls == 1
        assert ctx2.events[0].cache_hit is True
        assert ctx2.events[0].version == "1.0.0"

        # Different extractor version misses cache
        reg_v2 = FeatureRegistry()
        ext_v2 = _CountingExtractor("feat", version="2.0.0", value={"v": 2})
        reg_v2.register(ext_v2)

        ctx3 = FeatureContext(img, reg_v2, cache=cache)
        assert ctx3.get("feat") == {"v": 2}
        assert ext_v2.calls == 1
        assert ctx3.events[0].cache_hit is False

        # allow_cache_lookup=False bypasses populated external cache
        ctx4 = FeatureContext(img, reg_v1, cache=cache, allow_cache_lookup=False)
        assert ctx4.get("feat") == {"v": 1}
        assert ext_v1.calls == 2
        assert ctx4.events[0].cache_hit is False

    def test_exception_records_error_and_does_not_cache(self, sample_lob_rgb: np.ndarray) -> None:
        cache = InMemoryLRUCache(max_size=8)
        reg = FeatureRegistry()
        failing = _CountingExtractor("boom", version="1.0.0", fail=True)
        reg.register(failing)

        ctx = FeatureContext(_make_normalized_image(sample_lob_rgb), reg, cache=cache)
        with pytest.raises(RuntimeError, match="boom exploded"):
            ctx.get("boom")

        assert len(cache) == 0
        assert len(ctx.events) == 1
        assert ctx.events[0].error == "boom exploded"
        assert ctx.events[0].cache_hit is False

    def test_events_returns_defensive_copy_and_properties(self, sample_lob_rgb: np.ndarray) -> None:
        reg = FeatureRegistry()
        sim = SimilarityIndex()
        dup = DuplicateCache()
        img = _make_normalized_image(sample_lob_rgb)
        ctx = FeatureContext(
            img,
            reg,
            similarity_index=sim,
            duplicate_cache=dup,
            causal_embargo_seconds=45.0,
            allow_cache_lookup=False,
        )
        assert ctx.image is img
        assert ctx.similarity_index is sim
        assert ctx.duplicate_cache is dup
        assert ctx.causal_embargo_seconds == 45.0
        assert ctx.allow_cache_lookup is False

        events = ctx.events
        events.append(object())  # type: ignore[arg-type]
        assert ctx.events == []


class TestSimilarityIndex:
    def test_causal_embargo_filters_future_and_embargo_window(self) -> None:
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        idx = SimilarityIndex()
        vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        idx.add("t60", vec, "Up", timestamp=base + timedelta(seconds=60))
        idx.add("t80", vec, "Flat", timestamp=base + timedelta(seconds=80))
        idx.add("t110", vec, "Down", timestamp=base + timedelta(seconds=110))

        assert len(idx) == 3
        matches = idx.search(
            vec,
            top_k=5,
            min_score=0.5,
            query_timestamp=base + timedelta(seconds=100),
            embargo_seconds=30.0,
        )
        assert len(matches) == 1
        assert isinstance(matches[0], SimilarityMatch)
        assert matches[0].entry.item_id == "t60"
        assert matches[0].score == pytest.approx(1.0, abs=1e-5)

    def test_cosine_ranking_symbol_filter_and_clear(self) -> None:
        idx = SimilarityIndex()
        idx.add("btc_best", np.array([2.0, 0.0], dtype=np.float32), "Up", symbol="BTCUSDT")
        idx.add("btc_mid", np.array([1.0, 1.0], dtype=np.float32), "Flat", symbol="BTCUSDT")
        idx.add("eth_best", np.array([3.0, 0.0], dtype=np.float32), "Down", symbol="ETHUSDT")

        matches = idx.search(
            np.array([1.0, 0.0], dtype=np.float32),
            top_k=5,
            min_score=0.5,
            symbol="BTCUSDT",
        )
        assert [m.entry.item_id for m in matches] == ["btc_best", "btc_mid"]
        assert matches[0].score == pytest.approx(1.0, abs=1e-5)
        assert matches[1].score == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-5)

        idx.clear()
        assert len(idx) == 0

    def test_add_many_and_mixed_timezone_awareness(self) -> None:
        idx = SimilarityIndex()
        t_naive = datetime(2026, 1, 1, 0, 1, 0)
        t_query_aware = datetime(2026, 1, 1, 0, 1, 40, tzinfo=UTC)
        entries = [
            SimilarityEntry(
                item_id="old",
                vector=np.array([1.0, 0.0], dtype=np.float32),
                label="Up",
                timestamp=t_naive,
            ),
            SimilarityEntry(
                item_id="recent",
                vector=np.array([1.0, 0.0], dtype=np.float32),
                label="Down",
                timestamp=datetime(2026, 1, 1, 0, 1, 20),
            ),
        ]
        idx.add_many(entries)
        matches = idx.search(
            np.array([1.0, 0.0], dtype=np.float32),
            query_timestamp=t_query_aware,
            embargo_seconds=30.0,
        )
        assert [m.entry.item_id for m in matches] == ["old"]


class TestDuplicateCache:
    def test_exact_match_and_near_duplicate_dhash(self) -> None:
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        cache = DuplicateCache()
        cache.add(
            "img_exact",
            content_hash="abc123",
            phash="ff00000000000000",
            label="Up",
            timestamp=base + timedelta(seconds=10),
            symbol="BTCUSDT",
        )
        cache.add(
            "img_near",
            content_hash="def456",
            phash="000000000000000f",  # 4 bits set
            label="Down",
            timestamp=base + timedelta(seconds=20),
            symbol="BTCUSDT",
        )

        exact = cache.lookup(
            content_hash="abc123",
            phash="ffffffffffffffff",
            query_timestamp=base + timedelta(seconds=100),
            embargo_seconds=30.0,
            symbol="BTCUSDT",
        )
        assert isinstance(exact, DuplicateMatch)
        assert isinstance(exact.entry, DuplicateEntry)
        assert exact.exact is True
        assert exact.distance == 0
        assert exact.entry.item_id == "img_exact"

        near = cache.lookup(
            content_hash="unknown",
            phash="0000000000000003",  # Hamming distance 2 from ...000f
            max_hamming_distance=4,
            query_timestamp=base + timedelta(seconds=100),
            embargo_seconds=30.0,
            symbol="BTCUSDT",
        )
        assert near is not None
        assert near.exact is False
        assert near.distance == 2
        assert near.entry.item_id == "img_near"

        too_far = cache.lookup(
            content_hash="unknown",
            phash="0000000000000003",
            max_hamming_distance=1,
            query_timestamp=base + timedelta(seconds=100),
            embargo_seconds=30.0,
        )
        assert too_far is None

    def test_causal_embargo_excludes_non_causal_exact_duplicate(self) -> None:
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        cache = DuplicateCache()
        cache.add(
            "t60",
            content_hash="same",
            phash="0000000000000000",
            label="Up",
            timestamp=base + timedelta(seconds=60),
        )
        cache.add(
            "t80",
            content_hash="same",
            phash="0000000000000000",
            label="Down",
            timestamp=base + timedelta(seconds=80),
        )
        match = cache.lookup(
            content_hash="same",
            phash="0000000000000000",
            query_timestamp=base + timedelta(seconds=100),
            embargo_seconds=30.0,
        )
        assert match is not None
        assert match.entry.item_id == "t60"

        blocked = cache.lookup(
            content_hash="same",
            phash="0000000000000000",
            query_timestamp=base + timedelta(seconds=85),
            embargo_seconds=30.0,
        )
        assert blocked is None

        cache.clear()
        assert len(cache) == 0


class TestImageStatsExtractor:
    def test_returns_expected_stats(self, sample_lob_rgb: np.ndarray) -> None:
        reg = FeatureRegistry()
        ext = ImageStatsExtractor()
        reg.register(ext)
        ctx = FeatureContext(_make_normalized_image(sample_lob_rgb), reg)

        stats = ext.compute(ctx.image, ctx)
        expected_keys = {
            "height",
            "width",
            "occupied_ratio",
            "r_mean",
            "g_mean",
            "b_mean",
            "r_std",
            "g_std",
            "b_std",
            "r_occupied_ratio",
            "g_occupied_ratio",
            "gradient_energy",
        }
        assert set(stats.keys()) == expected_keys
        assert stats["height"] == 128
        assert stats["width"] == 128
        assert 0.0 < stats["occupied_ratio"] < 1.0
        assert stats["b_mean"] == 0.0
        assert stats["b_std"] == 0.0
        assert stats["r_occupied_ratio"] > 0.0
        assert stats["g_occupied_ratio"] > 0.0
        assert stats["gradient_energy"] > 0.0


class TestLOBHeatmapExtractor:
    def test_price_rise_yields_positive_price_change_sign(self) -> None:
        rgb = _build_lob_heatmap(mid_start=72, mid_end=56, half_spread=1)
        img = _make_normalized_image(rgb)
        ext = LOBHeatmapExtractor()
        ctx = FeatureContext(img, FeatureRegistry())

        feats = ext.compute(img, ctx)
        assert feats["price_change_ticks"] > 0.0
        assert feats["recent_price_change_ticks"] > 0.0
        assert feats["price_slope_recent"] > 0.0
        assert feats["mid_row"].shape == (64,)
        assert feats["spread_ticks"].shape == (64,)
        assert feats["ask_vol"].shape == (128, 64)
        assert feats["bid_vol"].shape == (128, 64)
        assert feats["mean_spread_ticks"] > 0.0
        assert feats["end_spread_ticks"] > 0.0

    def test_price_drop_yields_negative_price_change_sign(self) -> None:
        rgb = _build_lob_heatmap(mid_start=56, mid_end=72, half_spread=1)
        img = _make_normalized_image(rgb)
        ext = LOBHeatmapExtractor()
        ctx = FeatureContext(img, FeatureRegistry())

        feats = ext.compute(img, ctx)
        assert feats["price_change_ticks"] < 0.0
        assert feats["recent_price_change_ticks"] < 0.0
        assert feats["price_slope_recent"] < 0.0

    def test_stronger_bid_volume_yields_positive_imbalance(self) -> None:
        rgb = _build_lob_heatmap(ask_intensity=80, bid_intensity=220)
        img = _make_normalized_image(rgb)
        ext = LOBHeatmapExtractor()
        ctx = FeatureContext(img, FeatureRegistry())

        feats = ext.compute(img, ctx)
        assert 0.0 < feats["obi_overall"] <= 1.0
        assert 0.0 < feats["obi_recent"] <= 1.0
        assert 0.0 < feats["obi_near_touch"] <= 1.0

    def test_feature_vector_is_18d_finite_float32_and_wall_detection(self) -> None:
        rgb = _build_lob_heatmap(
            mid_start=64,
            mid_end=64,
            ask_intensity=100,
            bid_intensity=100,
            wall_channel=1,  # bid wall
            wall_row=68,
            wall_intensity=240,
            wall_col_slice=slice(16, 64),
        )
        img = _make_normalized_image(rgb)
        ext = LOBHeatmapExtractor(LOBHeatmapFeatureConfig())
        ctx = FeatureContext(img, FeatureRegistry())

        feats = ext.compute(img, ctx)
        vec = feats["feature_vector"]
        assert isinstance(vec, np.ndarray)
        assert vec.dtype == np.float32
        assert vec.shape == (18,)
        assert np.all(np.isfinite(vec))

        assert feats["bid_wall_strength"] > 0.0
        assert feats["ask_wall_strength"] == 0.0
        assert feats["bid_wall_distance_ticks"] > 0.0
        assert feats["bid_wall_delta"] >= 0.0

    def test_empty_image_and_single_side_handled_gracefully(self) -> None:
        empty = np.zeros((128, 128, 3), dtype=np.uint8)
        ext = LOBHeatmapExtractor()
        ctx = FeatureContext(_make_normalized_image(empty), FeatureRegistry())
        feats = ext.compute(ctx.image, ctx)
        assert np.all(np.isfinite(feats["feature_vector"]))
        assert feats["obi_overall"] == 0.0
        assert feats["price_change_ticks"] == 0.0

        only_ask = _build_lob_heatmap(ask_intensity=150, bid_intensity=0)
        img_ask = _make_normalized_image(only_ask)
        feats_ask = ext.compute(img_ask, FeatureContext(img_ask, FeatureRegistry()))
        assert np.all(np.isfinite(feats_ask["feature_vector"]))
        assert feats_ask["obi_overall"] < 0.0


class TestEmbeddings:
    def test_embedding_is_l2_normalized_and_deterministic(self, sample_lob_rgb: np.ndarray) -> None:
        backend = PatchHistogramEmbeddingBackend(grid_rows=8, grid_cols=8)
        assert isinstance(backend, VisionEmbeddingBackend)
        ext = VisionEmbeddingExtractor(backend=backend)
        assert ext.version == backend.version

        img = _make_normalized_image(sample_lob_rgb)
        ctx = FeatureContext(img, FeatureRegistry())
        v1 = ext.compute(img, ctx)
        v2 = ext.compute(img, ctx)

        assert v1.dtype == np.float32
        assert v1.ndim == 1
        assert np.allclose(v1, v2)
        assert float(np.linalg.norm(v1)) == pytest.approx(1.0, abs=1e-5)

    def test_embedding_distinguishes_channel_identity_and_layout(self) -> None:
        rgb_a = _build_lob_heatmap(mid_start=64, mid_end=64, ask_intensity=180, bid_intensity=80)
        # Swap R and G channels
        rgb_swapped = rgb_a[:, :, [1, 0, 2]].copy()
        # Shift vertically
        rgb_shifted = _build_lob_heatmap(
            mid_start=40, mid_end=40, ask_intensity=180, bid_intensity=80
        )

        ext = VisionEmbeddingExtractor()
        img_a = _make_normalized_image(rgb_a)
        img_s = _make_normalized_image(rgb_swapped)
        img_l = _make_normalized_image(rgb_shifted)
        va = ext.compute(img_a, FeatureContext(img_a, FeatureRegistry()))
        vs = ext.compute(img_s, FeatureContext(img_s, FeatureRegistry()))
        vl = ext.compute(img_l, FeatureContext(img_l, FeatureRegistry()))

        assert float(np.dot(va, vs)) < 0.99
        assert float(np.dot(va, vl)) < 0.99

    def test_all_zero_image_returns_zero_vector(self) -> None:
        zeros = np.zeros((128, 128, 3), dtype=np.uint8)
        img = _make_normalized_image(zeros)
        ext = VisionEmbeddingExtractor()
        vec = ext.compute(img, FeatureContext(img, FeatureRegistry()))
        assert vec.dtype == np.float32
        assert np.all(vec == 0.0)

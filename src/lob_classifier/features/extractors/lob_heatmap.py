"""Exact R/G LOB heatmap feature extractor."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any

import numpy as np

from lob_classifier.domain import LOBHeatmapFeatureConfig, NormalizedImage

if TYPE_CHECKING:
    from lob_classifier.features.context import FeatureContext

_EPS = 1e-8


def _weighted_centroid(rows: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total > _EPS:
        return float(np.dot(rows.astype(np.float64), weights.astype(np.float64)) / total)
    return float(rows.mean())


def _fill_missing(series: np.ndarray, fallback: float) -> np.ndarray:
    out = series.copy()
    valid = np.isfinite(out)
    if not np.any(valid):
        out.fill(fallback)
        return out
    indices = np.arange(len(out))
    first_valid = int(indices[valid][0])
    out[:first_valid] = out[first_valid]
    for i in range(first_valid + 1, len(out)):
        if not np.isfinite(out[i]):
            out[i] = out[i - 1]
    return out


def _linear_slope(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_mean = float(x.mean())
    y_mean = float(values.mean())
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= _EPS:
        return 0.0
    return float(np.sum((x - x_mean) * (values - y_mean)) / denom)


def _extract_horizontal_wall_components(
    channel: np.ndarray,
    *,
    brightness_threshold: int,
    min_aspect_ratio: float,
    min_width_ticks: int,
) -> tuple[float, float, float, int, bool]:
    """Extract 4-connected horizontal bright bands from a single channel tick grid."""
    ys, xs = np.nonzero(channel >= float(brightness_threshold))
    if ys.size == 0:
        return (0.0, 0.0, 0.0, 0, False)

    points = set(zip(ys.tolist(), xs.tolist(), strict=True))
    max_width = 0
    max_area = 0
    total_area = 0
    band_count = 0

    while points:
        sy, sx = points.pop()
        queue: deque[tuple[int, int]] = deque([(sy, sx)])
        min_y = max_y = sy
        min_x = max_x = sx
        area = 0
        while queue:
            y, x = queue.popleft()
            area += 1
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (ny, nx) in points:
                    points.remove((ny, nx))
                    queue.append((ny, nx))

        width = max_x - min_x + 1
        height = max_y - min_y + 1
        if width / height >= min_aspect_ratio:
            band_count += 1
            total_area += area
            if width > max_width:
                max_width = width
            if area > max_area:
                max_area = area

    has_wall = max_width >= min_width_ticks
    return (float(max_width), float(max_area), float(total_area), band_count, has_wall)


def _detect_wall(
    norm_intensity: np.ndarray,
    vol: np.ndarray,
    mid_end: float,
    threshold: float,
    min_persistence: float,
) -> tuple[float, float]:
    """Detect the strongest persistent liquidity wall and its distance from mid_end."""
    if norm_intensity.size == 0 or norm_intensity.shape[1] == 0:
        return (0.0, 0.0)
    mask = norm_intensity >= threshold
    persistence = mask.mean(axis=1)
    wall_rows = np.where(persistence >= min_persistence)[0]
    if wall_rows.size == 0:
        return (0.0, 0.0)

    best_row = int(wall_rows[0])
    best_score = -1.0
    for r_val in wall_rows:
        r = int(r_val)
        score = float(persistence[r]) * float(np.mean(vol[r, :]))
        if score > best_score:
            best_score = score
            best_row = r

    active_vals = norm_intensity[best_row, mask[best_row]]
    mean_active = float(active_vals.mean()) if active_vals.size > 0 else 0.0
    strength = float(np.clip(float(persistence[best_row]) * mean_active, 0.0, 1.0))
    distance = float(abs(best_row - mid_end))
    return (strength, distance)


class LOBHeatmapExtractor:
    """Decode lossless R/G LOB tick grids into structured features and a 18D vector."""

    def __init__(
        self,
        config: LOBHeatmapFeatureConfig | None = None,
        name: str = "lob_heatmap",
        version: str = "1.0.0",
    ) -> None:
        self._config = config if config is not None else LOBHeatmapFeatureConfig()
        self._name = name
        self._version = version

    @property
    def name(self) -> str:
        """Registered feature name."""
        return self._name

    @property
    def version(self) -> str:
        """Extractor version string."""
        return self._version

    @property
    def config(self) -> LOBHeatmapFeatureConfig:
        """Feature extraction configuration."""
        return self._config

    def _degamma(self, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self._config
        occupied = intensity > 0.0
        norm = np.where(
            occupied,
            np.clip((intensity - cfg.intensity_min) / cfg.intensity_span, 0.0, 1.0),
            0.0,
        ).astype(np.float32)
        vol = np.where(
            occupied,
            np.power(norm, 1.0 / cfg.gamma),
            0.0,
        ).astype(np.float32)
        return (norm, vol)

    def compute(self, image: NormalizedImage, ctx: FeatureContext) -> dict[str, Any]:
        """Extract exact LOB volume, trajectory, imbalance, spread, and wall features."""
        cfg = self._config
        grid = image.get_tick_grid(cfg.horizontal_stride)
        height, ticks, _ = grid.shape

        ask_int = grid[:, :, cfg.ask_channel].astype(np.float32)
        bid_int = grid[:, :, cfg.bid_channel].astype(np.float32)

        ask_norm, ask_vol = self._degamma(ask_int)
        bid_norm, bid_vol = self._degamma(bid_int)

        mid_raw = np.full(ticks, np.nan, dtype=np.float32)
        spread_raw = np.full(ticks, np.nan, dtype=np.float32)

        for t in range(ticks):
            ask_rows = np.where(ask_int[:, t] > 0.0)[0]
            bid_rows = np.where(bid_int[:, t] > 0.0)[0]
            has_ask = ask_rows.size > 0
            has_bid = bid_rows.size > 0

            if has_ask and has_bid:
                # Row 0 is top (highest price): best ask is lowest ask price (largest row index),
                # best bid is highest bid price (smallest row index).
                best_ask = float(np.max(ask_rows))
                best_bid = float(np.min(bid_rows))
                mid_raw[t] = 0.5 * (best_ask + best_bid)
                spread_raw[t] = max(0.0, best_bid - best_ask)
            elif has_ask:
                mid_raw[t] = _weighted_centroid(ask_rows, ask_vol[ask_rows, t])
                spread_raw[t] = 0.0
            elif has_bid:
                mid_raw[t] = _weighted_centroid(bid_rows, bid_vol[bid_rows, t])
                spread_raw[t] = 0.0

        fallback_mid = float(min(max(cfg.center_row, 0), max(height - 1, 0)))
        mid_row = _fill_missing(mid_raw, fallback_mid)
        spread_ticks = _fill_missing(spread_raw, 0.0)

        recent_start = max(0, ticks - cfg.recent_ticks)

        # Row 0 = TOP (highest price), so a price rise decreases mid_row.
        price_change_ticks = float(mid_row[0] - mid_row[-1]) if ticks > 0 else 0.0
        recent_price_change_ticks = (
            float(mid_row[recent_start] - mid_row[-1]) if ticks > 0 else 0.0
        )
        recent_mid = mid_row[recent_start:]
        price_slope_recent = _linear_slope(-recent_mid.astype(np.float64))

        price_range_ticks = float(mid_row.max() - mid_row.min()) if ticks > 0 else 0.0
        recent_price_range_ticks = (
            float(recent_mid.max() - recent_mid.min()) if recent_mid.size > 0 else 0.0
        )
        price_volatility = float(np.std(np.diff(mid_row))) if ticks >= 2 else 0.0
        mean_spread_ticks = float(np.mean(spread_ticks)) if ticks > 0 else 0.0
        end_spread_ticks = float(spread_ticks[-1]) if ticks > 0 else 0.0

        # Order Book Imbalance in [-1, 1].
        ask_total = float(ask_vol.sum())
        bid_total = float(bid_vol.sum())
        obi_overall = (bid_total - ask_total) / (bid_total + ask_total + _EPS)

        ask_recent = float(ask_vol[:, recent_start:].sum())
        bid_recent = float(bid_vol[:, recent_start:].sum())
        obi_recent = (bid_recent - ask_recent) / (bid_recent + ask_recent + _EPS)

        if recent_start > 0:
            ask_early = float(ask_vol[:, :recent_start].sum())
            bid_early = float(bid_vol[:, :recent_start].sum())
            obi_early = (bid_early - ask_early) / (bid_early + ask_early + _EPS)
        else:
            obi_early = obi_recent
        obi_delta = obi_recent - obi_early

        # Near-touch imbalance in the recent window.
        near_ask = 0.0
        near_bid = 0.0
        for t in range(recent_start, ticks):
            r_center = float(mid_row[t])
            r_lo = max(0, int(np.floor(r_center - cfg.near_touch_ticks)))
            r_hi = min(height, int(np.ceil(r_center + cfg.near_touch_ticks)) + 1)
            near_ask += float(ask_vol[r_lo:r_hi, t].sum())
            near_bid += float(bid_vol[r_lo:r_hi, t].sum())
        obi_near_touch = (near_bid - near_ask) / (near_bid + near_ask + _EPS)

        # Persistent liquidity walls on ask and bid sides separately.
        mid_end = float(mid_row[-1]) if ticks > 0 else fallback_mid
        ask_wall_strength, ask_wall_distance_ticks = _detect_wall(
            ask_norm,
            ask_vol,
            mid_end,
            cfg.wall_intensity_threshold,
            cfg.wall_min_persistence_ratio,
        )
        bid_wall_strength, bid_wall_distance_ticks = _detect_wall(
            bid_norm,
            bid_vol,
            mid_end,
            cfg.wall_intensity_threshold,
            cfg.wall_min_persistence_ratio,
        )

        if recent_start > 0:
            ask_wall_recent, _ = _detect_wall(
                ask_norm[:, recent_start:],
                ask_vol[:, recent_start:],
                mid_end,
                cfg.wall_intensity_threshold,
                cfg.wall_min_persistence_ratio,
            )
            ask_wall_early, _ = _detect_wall(
                ask_norm[:, :recent_start],
                ask_vol[:, :recent_start],
                mid_end,
                cfg.wall_intensity_threshold,
                cfg.wall_min_persistence_ratio,
            )
            bid_wall_recent, _ = _detect_wall(
                bid_norm[:, recent_start:],
                bid_vol[:, recent_start:],
                mid_end,
                cfg.wall_intensity_threshold,
                cfg.wall_min_persistence_ratio,
            )
            bid_wall_early, _ = _detect_wall(
                bid_norm[:, :recent_start],
                bid_vol[:, :recent_start],
                mid_end,
                cfg.wall_intensity_threshold,
                cfg.wall_min_persistence_ratio,
            )
            ask_wall_delta = ask_wall_recent - ask_wall_early
            bid_wall_delta = bid_wall_recent - bid_wall_early
        else:
            ask_wall_delta = 0.0
            bid_wall_delta = 0.0

        (
            ask_cc_max_width,
            ask_cc_max_area,
            ask_cc_total_area,
            ask_cc_band_count,
            has_ask_wall,
        ) = _extract_horizontal_wall_components(
            ask_int,
            brightness_threshold=cfg.wall_brightness_threshold,
            min_aspect_ratio=cfg.wall_min_aspect_ratio,
            min_width_ticks=cfg.wall_min_width_ticks,
        )
        (
            bid_cc_max_width,
            bid_cc_max_area,
            bid_cc_total_area,
            bid_cc_band_count,
            has_bid_wall,
        ) = _extract_horizontal_wall_components(
            bid_int,
            brightness_threshold=cfg.wall_brightness_threshold,
            min_aspect_ratio=cfg.wall_min_aspect_ratio,
            min_width_ticks=cfg.wall_min_width_ticks,
        )

        h_scale = float(max(height, 1))
        raw_vector = np.array(
            [
                obi_overall,
                obi_recent,
                obi_near_touch,
                obi_delta,
                price_change_ticks / h_scale,
                recent_price_change_ticks / h_scale,
                float(np.clip(price_slope_recent, -10.0, 10.0)) / 10.0,
                price_range_ticks / h_scale,
                recent_price_range_ticks / h_scale,
                float(np.clip(price_volatility / h_scale, 0.0, 1.0)),
                mean_spread_ticks / h_scale,
                end_spread_ticks / h_scale,
                ask_wall_strength,
                bid_wall_strength,
                ask_wall_distance_ticks / h_scale,
                bid_wall_distance_ticks / h_scale,
                ask_wall_delta,
                bid_wall_delta,
            ],
            dtype=np.float32,
        )
        feature_vector = np.nan_to_num(
            raw_vector, nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32, copy=False)

        return {
            "ask_vol": ask_vol,
            "bid_vol": bid_vol,
            "mid_row": mid_row,
            "spread_ticks": spread_ticks,
            "obi_overall": float(obi_overall),
            "obi_recent": float(obi_recent),
            "obi_near_touch": float(obi_near_touch),
            "obi_delta": float(obi_delta),
            "price_change_ticks": float(price_change_ticks),
            "recent_price_change_ticks": float(recent_price_change_ticks),
            "price_slope_recent": float(price_slope_recent),
            "price_range_ticks": float(price_range_ticks),
            "recent_price_range_ticks": float(recent_price_range_ticks),
            "price_volatility": float(price_volatility),
            "mean_spread_ticks": float(mean_spread_ticks),
            "end_spread_ticks": float(end_spread_ticks),
            "ask_wall_strength": float(ask_wall_strength),
            "bid_wall_strength": float(bid_wall_strength),
            "ask_wall_distance_ticks": float(ask_wall_distance_ticks),
            "bid_wall_distance_ticks": float(bid_wall_distance_ticks),
            "ask_wall_delta": float(ask_wall_delta),
            "bid_wall_delta": float(bid_wall_delta),
            "ask_cc_max_width": float(ask_cc_max_width),
            "ask_cc_max_area": float(ask_cc_max_area),
            "ask_cc_total_area": float(ask_cc_total_area),
            "ask_cc_band_count": int(ask_cc_band_count),
            "has_ask_wall": bool(has_ask_wall),
            "bid_cc_max_width": float(bid_cc_max_width),
            "bid_cc_max_area": float(bid_cc_max_area),
            "bid_cc_total_area": float(bid_cc_total_area),
            "bid_cc_band_count": int(bid_cc_band_count),
            "has_bid_wall": bool(has_bid_wall),
            "feature_vector": feature_vector,
        }

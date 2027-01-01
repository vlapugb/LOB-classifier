"""Core domain enums and dataclasses shared across all pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class ExecutionMode(StrEnum):
    """Pipeline execution strategy."""

    CASCADE = "cascade"
    FULL_EVAL = "full_eval"


class HypothesisTier(IntEnum):
    """Ordered execution tiers from cheapest to most expensive."""

    TIER_0_CACHE = 0
    TIER_1_HEURISTIC = 1
    TIER_2_EMBEDDING_ML = 2
    TIER_3_DEEP_CV = 3
    TIER_4_EXTERNAL = 4


class HypothesisStatus(StrEnum):
    """Execution outcome of an individual hypothesis."""

    OK = "ok"
    ABSTAIN = "abstain"
    SKIPPED = "skipped"
    ERROR = "error"
    TIMEOUT = "timeout"


class DecisionStatus(StrEnum):
    """Final classification decision status."""

    DECIDED = "decided"
    ABSTAINED = "abstained"
    REJECTED_QUALITY = "rejected_quality"
    ERROR = "error"


class ConflictPolicy(StrEnum):
    """Policy applied when active hypotheses disagree beyond thresholds."""

    ABSTAIN = "abstain"
    FALLBACK_WEIGHTED = "fallback_weighted"
    PREFER_HIGHEST_TIER = "prefer_highest_tier"


class ArbitrationStrategyType(StrEnum):
    """Strategy used to aggregate calibrated hypothesis outputs."""

    WEIGHTED_VOTING = "weighted_voting"
    PRIORITY_CASCADE = "priority_cascade"
    CONSENSUS = "consensus"


class CalibratorType(StrEnum):
    """Score calibration method applied to hypothesis outputs."""

    IDENTITY = "identity"
    TEMPERATURE = "temperature"
    SHRINKAGE = "shrinkage"


_RESAMPLING_MAP: dict[str, Image.Resampling] = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


@dataclass
class SampleMetadata:
    """Optional contextual metadata attached to an input sample."""

    sample_id: str | None = None
    timestamp: datetime | None = None
    symbol: str | None = None
    timeframe: str | None = None
    source: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RawImagePayload:
    """Input image container requiring exactly one source."""

    image_path: Path | str | None = None
    image_bytes: bytes | None = None
    pil_image: Any | None = None
    array: np.ndarray | None = None
    metadata: SampleMetadata = field(default_factory=SampleMetadata)

    def __post_init__(self) -> None:
        sources = (self.image_path, self.image_bytes, self.pil_image, self.array)
        provided = sum(1 for source in sources if source is not None)
        if provided != 1:
            raise ValueError(
                f"RawImagePayload requires exactly one image source, got {provided}"
            )


@dataclass
class QualityReport:
    """Outcome and metrics from ingestion quality gating."""

    passed: bool
    reasons: tuple[str, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class NormalizedImage:
    """Immutable uint8 RGB image with memoized resized and tick-grid views."""

    rgb: np.ndarray
    original_size: tuple[int, int]
    cropped_size: tuple[int, int]
    roi_applied: bool
    content_hash: str
    phash: str
    quality_report: QualityReport
    metadata: SampleMetadata = field(default_factory=SampleMetadata)
    _resized_cache: dict[tuple[int, int, str], np.ndarray] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _tick_grid_cache: dict[int, np.ndarray] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        arr = np.asarray(self.rgb)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(
                "NormalizedImage.rgb must have shape (H, W, 3) and dtype uint8, "
                f"got shape={arr.shape}, dtype={arr.dtype}"
            )
        if arr.flags.writeable:
            arr = arr.copy()
        arr.setflags(write=False)
        object.__setattr__(self, "rgb", arr)

    def get_resized(
        self, width: int, height: int, resampling: str = "nearest"
    ) -> np.ndarray:
        """Return a memoized read-only resized RGB array of shape (height, width, 3)."""
        if width <= 0 or height <= 0:
            raise ValueError(f"width and height must be positive, got ({width}, {height})")
        key = resampling.lower()
        resample_filter = _RESAMPLING_MAP.get(key)
        if resample_filter is None:
            supported = ", ".join(sorted(_RESAMPLING_MAP))
            raise ValueError(
                f"Unsupported resampling {resampling!r}; expected one of: {supported}"
            )

        cache_key = (width, height, key)
        cached = self._resized_cache.get(cache_key)
        if cached is not None:
            return cached

        pil_img = Image.fromarray(self.rgb, mode="RGB")
        resized_img = pil_img.resize((width, height), resample=resample_filter)
        resized_arr = np.array(resized_img, dtype=np.uint8, copy=True)
        resized_arr.setflags(write=False)
        self._resized_cache[cache_key] = resized_arr
        return resized_arr

    def get_tick_grid(self, horizontal_stride: int = 2) -> np.ndarray:
        """Return a memoized read-only horizontally strided copy of the RGB image."""
        if horizontal_stride < 1:
            raise ValueError(
                f"horizontal_stride must be >= 1, got {horizontal_stride}"
            )

        cached = self._tick_grid_cache.get(horizontal_stride)
        if cached is not None:
            return cached

        grid = np.array(self.rgb[:, ::horizontal_stride, :], dtype=np.uint8, copy=True)
        grid.setflags(write=False)
        self._tick_grid_cache[horizontal_stride] = grid
        return grid


@dataclass
class FeatureEvent:
    """Telemetry record for a single feature lookup or computation."""

    name: str
    version: str
    cache_hit: bool
    latency_ms: float
    error: str | None = None


@dataclass
class HypothesisOutput:
    """Raw uncalibrated output emitted by a hypothesis."""

    name: str
    version: str
    tier: HypothesisTier
    status: HypothesisStatus
    raw_scores: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    latency_ms: float = 0.0
    signals: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    error: str | None = None


@dataclass
class CalibratedHypothesisOutput:
    """Hypothesis output paired with calibrated simplex probabilities."""

    output: HypothesisOutput
    probabilities: dict[str, float]
    top_label: str
    top_confidence: float
    weight: float = 1.0


@dataclass
class ConflictReport:
    """Disagreement metrics computed across active calibrated hypotheses."""

    has_conflict: bool
    disagreement_ratio: float
    js_divergence: float
    top1_top2_margin: float
    conflicting_hypotheses: tuple[str, ...] = ()
    details: str = ""


@dataclass
class Decision:
    """Final pipeline decision with probability distribution and status."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    status: DecisionStatus
    reason: str = ""
    conflict: ConflictReport | None = None
    active_hypotheses: int = 0

    @property
    def is_abstained(self) -> bool:
        """Return True when no definitive class prediction was issued."""
        return self.status in (
            DecisionStatus.ABSTAINED,
            DecisionStatus.REJECTED_QUALITY,
            DecisionStatus.ERROR,
        )


@dataclass
class EarlyExitInfo:
    """Metadata describing whether cascade early exit fired."""

    triggered: bool
    after_tier: int | None = None
    reason: str = ""


@dataclass
class ExecutionTrace:
    """Full structured trace of a single classification execution."""

    sample_id: str | None
    pipeline_version: str
    config_hash: str
    mode: ExecutionMode
    content_hash: str = ""
    phash: str = ""
    quality_report: QualityReport | None = None
    feature_events: list[FeatureEvent] = field(default_factory=list)
    hypothesis_outputs: list[HypothesisOutput] = field(default_factory=list)
    calibrated_outputs: list[CalibratedHypothesisOutput] = field(default_factory=list)
    early_exit: EarlyExitInfo = field(default_factory=lambda: EarlyExitInfo(triggered=False))
    stage_latencies_ms: dict[str, float] = field(default_factory=dict)
    total_latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClassificationResult:
    """Top-level return value containing the decision and its execution trace."""

    decision: Decision
    trace: ExecutionTrace

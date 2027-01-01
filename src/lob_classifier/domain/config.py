"""Pydantic v2 configuration models for the LOB classifier pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lob_classifier.domain.labels import LabelSpace
from lob_classifier.domain.models import (
    ArbitrationStrategyType,
    CalibratorType,
    ConflictPolicy,
    ExecutionMode,
)


class _StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ROIConfig(_StrictConfig):
    """Region-of-interest crop box in relative [0, 1] or absolute pixel coordinates."""

    left: float
    top: float
    right: float
    bottom: float
    relative: bool = True

    @model_validator(mode="after")
    def _validate_bounds(self) -> ROIConfig:
        if self.right <= self.left:
            raise ValueError("right must be greater than left")
        if self.bottom <= self.top:
            raise ValueError("bottom must be greater than top")
        if self.relative:
            for field_name, value in (
                ("left", self.left),
                ("top", self.top),
                ("right", self.right),
                ("bottom", self.bottom),
            ):
                if not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"relative ROI coordinate {field_name!r} must be in [0, 1], got {value}"
                    )
        return self


class QualityConfig(_StrictConfig):
    """Image quality gating thresholds tailored for sparse LOB heatmaps."""

    expected_width: int | None = Field(default=128, gt=0)
    expected_height: int | None = Field(default=128, gt=0)
    min_width: int = Field(default=32, gt=0)
    min_height: int = Field(default=32, gt=0)
    min_occupied_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    max_occupied_ratio: float = Field(default=0.99, ge=0.0, le=1.0)
    require_both_sides: bool = True
    min_right_edge_occupied_pixels: int = Field(default=2, ge=0)
    right_edge_cols: int = Field(default=4, gt=0)
    max_saturated_ratio: float = Field(default=0.8, ge=0.0, le=1.0)
    check_blue_channel_empty: bool = False
    max_blue_mean: float = Field(default=5.0, ge=0.0, le=255.0)

    @model_validator(mode="after")
    def _validate_occupied_range(self) -> QualityConfig:
        if self.min_occupied_ratio > self.max_occupied_ratio:
            raise ValueError("min_occupied_ratio must be <= max_occupied_ratio")
        return self


class IngestionConfig(_StrictConfig):
    """Configuration for image decoding, ROI cropping, hashing, and quality checks."""

    max_file_bytes: int = Field(default=20_000_000, gt=0)
    max_pixels: int = Field(default=25_000_000, gt=0)
    roi: ROIConfig | None = None
    quality: QualityConfig = Field(default_factory=QualityConfig)
    dhash_size: int = Field(default=8, ge=2, le=32)


class LOBHeatmapFeatureConfig(_StrictConfig):
    """Parameters describing the LOB heatmap pixel encoding and extraction windows."""

    ask_channel: int = Field(default=0, ge=0, le=2)
    bid_channel: int = Field(default=1, ge=0, le=2)
    horizontal_stride: int = Field(default=2, ge=1)
    center_row: int = Field(default=64, ge=0)
    intensity_min: float = Field(default=25.0, ge=0.0, le=255.0)
    intensity_span: float = Field(default=230.0, gt=0.0)
    gamma: float = Field(default=0.7, gt=0.0)
    recent_ticks: int = Field(default=16, ge=1)
    near_touch_ticks: int = Field(default=5, ge=1)
    wall_intensity_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    wall_min_persistence_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    wall_brightness_threshold: int = Field(default=220, ge=1, le=255)
    wall_min_aspect_ratio: float = Field(default=3.0, gt=0.0)
    wall_min_width_ticks: int = Field(default=24, ge=1)

    @model_validator(mode="after")
    def _validate_distinct_channels(self) -> LOBHeatmapFeatureConfig:
        if self.ask_channel == self.bid_channel:
            raise ValueError("ask_channel and bid_channel must be different")
        return self


class FeaturesConfig(_StrictConfig):
    """Configuration for feature caching, causal embargo, and extractors."""

    cache_max_size: int = Field(default=512, ge=0)
    causal_embargo_seconds: float = Field(default=30.0, ge=0.0)
    lob_heatmap: LOBHeatmapFeatureConfig = Field(default_factory=LOBHeatmapFeatureConfig)
    embedding_grid_rows: int = Field(default=8, ge=1)
    embedding_grid_cols: int = Field(default=8, ge=1)


class CalibratorConfig(_StrictConfig):
    """Configuration for hypothesis score calibration."""

    type: CalibratorType = CalibratorType.IDENTITY
    temperature: float = Field(default=1.0, gt=0.0)
    alpha: float = Field(default=0.15, ge=0.0, le=1.0)


class HypothesisSpecConfig(_StrictConfig):
    """Specification for instantiating and weighting a single hypothesis."""

    name: str = Field(min_length=1)
    key: str = Field(min_length=1)
    enabled: bool = True
    weight: float = Field(default=1.0, ge=0.0)
    timeout_ms: float | None = Field(default=5000.0, gt=0.0)
    params: dict[str, Any] = Field(default_factory=dict)
    calibrator: CalibratorConfig = Field(default_factory=CalibratorConfig)


class EarlyExitConfig(_StrictConfig):
    """Thresholds controlling cascade early exit between tiers."""

    enabled: bool = True
    min_tier: int = Field(default=0, ge=0)
    min_active_hypotheses: int = Field(default=1, ge=1)
    min_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    min_margin: float = Field(default=0.40, ge=0.0, le=1.0)
    block_on_conflict: bool = True


class ExecutionConfig(_StrictConfig):
    """Execution mode and concurrency controls for hypothesis evaluation."""

    mode: ExecutionMode = ExecutionMode.CASCADE
    allow_cache_lookup: bool = True
    parallel_within_tier: bool = False
    early_exit: EarlyExitConfig = Field(default_factory=EarlyExitConfig)


class ConflictConfig(_StrictConfig):
    """Thresholds and resolution policy for hypothesis disagreement."""

    max_disagreement_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    max_js_divergence: float = Field(default=0.25, ge=0.0, le=1.0)
    policy: ConflictPolicy = ConflictPolicy.ABSTAIN


class GateConfig(_StrictConfig):
    """Minimum quality criteria required to emit a non-abstained decision."""

    min_confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    min_margin: float = Field(default=0.10, ge=0.0, le=1.0)
    min_active_hypotheses: int = Field(default=1, ge=1)


class ArbitrationConfig(_StrictConfig):
    """Configuration for aggregating hypothesis outputs and gating decisions."""

    strategy: ArbitrationStrategyType = ArbitrationStrategyType.WEIGHTED_VOTING
    priority_min_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    consensus_min_agreement: float = Field(default=0.60, ge=0.0, le=1.0)
    conflict: ConflictConfig = Field(default_factory=ConflictConfig)
    gate: GateConfig = Field(default_factory=GateConfig)


class TelemetryConfig(_StrictConfig):
    """Configuration for trace persistence sinks."""

    sink: Literal["memory", "jsonl", "none"] = "memory"
    jsonl_path: str | None = None


class PipelineConfig(_StrictConfig):
    """Root configuration for the 5-stage LOB classifier pipeline."""

    pipeline_version: str = "0.1.0"
    classes: tuple[str, ...] = ("Up", "Flat", "Down")
    unknown_label: str = "Unknown"
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    hypotheses: list[HypothesisSpecConfig] = Field(default_factory=list)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    arbitration: ArbitrationConfig = Field(default_factory=ArbitrationConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)

    @model_validator(mode="after")
    def _validate_label_space(self) -> PipelineConfig:
        LabelSpace(classes=self.classes, unknown_label=self.unknown_label)
        return self

    def to_label_space(self) -> LabelSpace:
        """Construct the validated LabelSpace for this pipeline configuration."""
        return LabelSpace(classes=self.classes, unknown_label=self.unknown_label)

    def config_hash(self) -> str:
        """Return a deterministic SHA-256 hex digest of the serialized config."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        """Load and validate a PipelineConfig from a YAML file."""
        yaml_path = Path(path)
        with yaml_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}")
        return cls.model_validate(raw)

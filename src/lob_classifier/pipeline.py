"""End-to-end 5-stage LOB heatmap classifier facade."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from lob_classifier.arbitration import (
    ArbitrationStage,
    IdentityCalibrator,
    ScoreCalibrator,
    build_calibrator,
)
from lob_classifier.domain import (
    ClassificationResult,
    Decision,
    DecisionStatus,
    ExecutionMode,
    LabelSpace,
    PipelineConfig,
    RawImagePayload,
)
from lob_classifier.features import (
    DuplicateCache,
    FeatureCache,
    FeatureContext,
    FeatureRegistry,
    ImageStatsExtractor,
    InMemoryLRUCache,
    LOBHeatmapExtractor,
    NullCache,
    PatchHistogramEmbeddingBackend,
    SimilarityIndex,
    VisionEmbeddingBackend,
    VisionEmbeddingExtractor,
)
from lob_classifier.hypotheses import (
    BaseHypothesis,
    HypothesisRegistry,
    StageExecutor,
    default_registry,
)
from lob_classifier.ingestion import IngestionError, IngestionStage
from lob_classifier.telemetry import (
    InMemoryTelemetrySink,
    JsonlTelemetrySink,
    NullTelemetrySink,
    TelemetrySink,
    TraceBuilder,
)


def _build_telemetry_sink(config: PipelineConfig) -> TelemetrySink:
    sink_type = config.telemetry.sink
    if sink_type == "memory":
        return InMemoryTelemetrySink()
    if sink_type == "jsonl":
        if not config.telemetry.jsonl_path:
            raise ValueError("telemetry.jsonl_path must be set when telemetry.sink == 'jsonl'")
        return JsonlTelemetrySink(config.telemetry.jsonl_path)
    return NullTelemetrySink()


def _build_feature_registry(
    config: PipelineConfig,
    embedding_backend: VisionEmbeddingBackend | None = None,
) -> FeatureRegistry:
    registry = FeatureRegistry()
    hm_cfg = config.features.lob_heatmap
    registry.register(ImageStatsExtractor())
    registry.register(LOBHeatmapExtractor(config=hm_cfg))
    backend = embedding_backend or PatchHistogramEmbeddingBackend(
        grid_rows=config.features.embedding_grid_rows,
        grid_cols=config.features.embedding_grid_cols,
        horizontal_stride=hm_cfg.horizontal_stride,
        ask_channel=hm_cfg.ask_channel,
        bid_channel=hm_cfg.bid_channel,
    )
    registry.register(VisionEmbeddingExtractor(backend=backend))
    return registry


class LOBClassifierPipeline:
    """Facade wiring Ingestion, Lazy Features, Hypotheses, Arbitration, and Telemetry."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        hypothesis_registry: HypothesisRegistry | None = None,
        feature_registry: FeatureRegistry | None = None,
        embedding_backend: VisionEmbeddingBackend | None = None,
        feature_cache: FeatureCache | None = None,
        similarity_index: SimilarityIndex | None = None,
        duplicate_cache: DuplicateCache | None = None,
        telemetry_sink: TelemetrySink | None = None,
        extra_hypotheses: Sequence[BaseHypothesis] | None = None,
    ) -> None:
        self.config = config
        self._config_hash = config.config_hash()
        self.label_space: LabelSpace = config.to_label_space()

        hm_cfg = config.features.lob_heatmap
        self.ingestion = IngestionStage(
            config=config.ingestion,
            ask_channel=hm_cfg.ask_channel,
            bid_channel=hm_cfg.bid_channel,
        )

        self.feature_registry = feature_registry or _build_feature_registry(
            config,
            embedding_backend=embedding_backend,
        )
        if feature_cache is not None:
            self.feature_cache: FeatureCache = feature_cache
        elif config.features.cache_max_size > 0:
            self.feature_cache = InMemoryLRUCache(max_size=config.features.cache_max_size)
        else:
            self.feature_cache = NullCache()

        self.similarity_index = similarity_index or SimilarityIndex()
        self.duplicate_cache = duplicate_cache or DuplicateCache()
        self.telemetry_sink: TelemetrySink = telemetry_sink or _build_telemetry_sink(config)

        registry = hypothesis_registry or default_registry
        hypotheses: list[BaseHypothesis] = []
        calibrators: dict[str, ScoreCalibrator] = {}
        weights: dict[str, float] = {}
        timeouts_ms: dict[str, float | None] = {}

        for spec in config.hypotheses:
            if not spec.enabled:
                continue
            instance = registry.create(spec)
            hypotheses.append(instance)
            calibrators[spec.name] = build_calibrator(spec.calibrator)
            weights[spec.name] = spec.weight
            timeouts_ms[spec.name] = spec.timeout_ms

        if extra_hypotheses:
            for instance in extra_hypotheses:
                hypotheses.append(instance)
                calibrators.setdefault(instance.name, IdentityCalibrator())
                weights.setdefault(instance.name, 1.0)
                timeouts_ms.setdefault(instance.name, 5000.0)

        self._hypotheses: list[BaseHypothesis] = hypotheses
        self._hypotheses_by_name: dict[str, BaseHypothesis] = {h.name: h for h in hypotheses}

        self.arbitration = ArbitrationStage(
            config=config.arbitration,
            calibrators=calibrators,
            weights=weights,
        )
        self.executor = StageExecutor(
            hypotheses=hypotheses,
            execution_config=config.execution,
            weights=weights,
            timeouts_ms=timeouts_ms,
            arbitration_stage=self.arbitration,
        )

    @classmethod
    def from_config(
        cls,
        config: PipelineConfig,
        *,
        hypothesis_registry: HypothesisRegistry | None = None,
        feature_registry: FeatureRegistry | None = None,
        embedding_backend: VisionEmbeddingBackend | None = None,
        feature_cache: FeatureCache | None = None,
        similarity_index: SimilarityIndex | None = None,
        duplicate_cache: DuplicateCache | None = None,
        telemetry_sink: TelemetrySink | None = None,
        extra_hypotheses: Sequence[BaseHypothesis] | None = None,
    ) -> LOBClassifierPipeline:
        """Build a pipeline instance from a validated ``PipelineConfig``."""
        return cls(
            config,
            hypothesis_registry=hypothesis_registry,
            feature_registry=feature_registry,
            embedding_backend=embedding_backend,
            feature_cache=feature_cache,
            similarity_index=similarity_index,
            duplicate_cache=duplicate_cache,
            telemetry_sink=telemetry_sink,
            extra_hypotheses=extra_hypotheses,
        )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        hypothesis_registry: HypothesisRegistry | None = None,
        feature_registry: FeatureRegistry | None = None,
        embedding_backend: VisionEmbeddingBackend | None = None,
        feature_cache: FeatureCache | None = None,
        similarity_index: SimilarityIndex | None = None,
        duplicate_cache: DuplicateCache | None = None,
        telemetry_sink: TelemetrySink | None = None,
        extra_hypotheses: Sequence[BaseHypothesis] | None = None,
    ) -> LOBClassifierPipeline:
        """Load a ``PipelineConfig`` from YAML and construct the pipeline."""
        return cls.from_config(
            PipelineConfig.from_yaml(path),
            hypothesis_registry=hypothesis_registry,
            feature_registry=feature_registry,
            embedding_backend=embedding_backend,
            feature_cache=feature_cache,
            similarity_index=similarity_index,
            duplicate_cache=duplicate_cache,
            telemetry_sink=telemetry_sink,
            extra_hypotheses=extra_hypotheses,
        )

    @property
    def hypotheses(self) -> tuple[BaseHypothesis, ...]:
        """Return all enabled hypotheses in registration order."""
        return tuple(self._hypotheses)

    def get_hypothesis(self, name: str) -> BaseHypothesis:
        """Return an enabled hypothesis instance by configured name."""
        if name not in self._hypotheses_by_name:
            raise KeyError(f"Unknown hypothesis: {name!r}")
        return self._hypotheses_by_name[name]

    def build_context(
        self,
        payload: RawImagePayload,
        *,
        allow_cache_lookup: bool | None = None,
    ) -> tuple[FeatureContext, ClassificationResult | None]:
        """Run Stage 1 and construct a lazy ``FeatureContext`` for a payload."""
        t0 = time.perf_counter()
        use_cache = (
            self.config.execution.allow_cache_lookup
            if allow_cache_lookup is None
            else allow_cache_lookup
        )
        image = self.ingestion.run(payload)
        if not image.quality_report.passed:
            builder = TraceBuilder(
                sample_id=payload.metadata.sample_id,
                pipeline_version=self.config.pipeline_version,
                config_hash=self._config_hash,
                mode=self.config.execution.mode,
                metadata={"symbol": payload.metadata.symbol, "source": payload.metadata.source},
            )
            builder.set_hashes(image.content_hash, image.phash)
            builder.set_quality(image.quality_report)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            builder.add_stage_latency("ingestion", elapsed_ms)
            decision = Decision(
                label=self.label_space.unknown_label,
                confidence=0.0,
                probabilities=self.label_space.uniform_distribution(),
                status=DecisionStatus.REJECTED_QUALITY,
                reason="; ".join(image.quality_report.reasons) or "quality gate rejected image",
            )
            trace = builder.build(total_latency_ms=elapsed_ms)
            self.telemetry_sink.emit(trace)
            return (
                FeatureContext(image=image, registry=self.feature_registry),
                ClassificationResult(decision=decision, trace=trace),
            )

        ctx = FeatureContext(
            image=image,
            registry=self.feature_registry,
            cache=self.feature_cache,
            similarity_index=self.similarity_index,
            duplicate_cache=self.duplicate_cache,
            causal_embargo_seconds=self.config.features.causal_embargo_seconds,
            allow_cache_lookup=use_cache,
        )
        return ctx, None

    def classify(
        self,
        payload: RawImagePayload,
        *,
        mode: ExecutionMode | None = None,
        allow_cache_lookup: bool | None = None,
    ) -> ClassificationResult:
        """Classify a single image payload through all 5 stages."""
        t_start = time.perf_counter()
        active_mode = self.config.execution.mode if mode is None else mode
        use_cache = (
            self.config.execution.allow_cache_lookup
            if allow_cache_lookup is None
            else allow_cache_lookup
        )

        builder = TraceBuilder(
            sample_id=payload.metadata.sample_id,
            pipeline_version=self.config.pipeline_version,
            config_hash=self._config_hash,
            mode=active_mode,
            metadata={
                "symbol": payload.metadata.symbol,
                "timeframe": payload.metadata.timeframe,
                "source": payload.metadata.source,
            },
        )

        # Stage 1: Ingestion, optional ROI, Quality Gate, and Hashing.
        t_ing = time.perf_counter()
        try:
            image = self.ingestion.run(payload)
        except IngestionError as exc:
            ing_ms = (time.perf_counter() - t_ing) * 1000.0
            total_ms = (time.perf_counter() - t_start) * 1000.0
            builder.add_stage_latency("ingestion", ing_ms)
            decision = Decision(
                label=self.label_space.unknown_label,
                confidence=0.0,
                probabilities=self.label_space.uniform_distribution(),
                status=DecisionStatus.ERROR,
                reason=f"IngestionError: {exc}",
            )
            trace = builder.build(total_latency_ms=total_ms)
            self.telemetry_sink.emit(trace)
            return ClassificationResult(decision=decision, trace=trace)

        builder.set_hashes(image.content_hash, image.phash)
        builder.set_quality(image.quality_report)
        builder.add_stage_latency("ingestion", (time.perf_counter() - t_ing) * 1000.0)

        if not image.quality_report.passed:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            decision = Decision(
                label=self.label_space.unknown_label,
                confidence=0.0,
                probabilities=self.label_space.uniform_distribution(),
                status=DecisionStatus.REJECTED_QUALITY,
                reason="; ".join(image.quality_report.reasons) or "quality gate rejected image",
            )
            trace = builder.build(total_latency_ms=total_ms)
            self.telemetry_sink.emit(trace)
            return ClassificationResult(decision=decision, trace=trace)

        # Stage 2: Lazy Feature Context.
        t_ctx = time.perf_counter()
        ctx = FeatureContext(
            image=image,
            registry=self.feature_registry,
            cache=self.feature_cache,
            similarity_index=self.similarity_index,
            duplicate_cache=self.duplicate_cache,
            causal_embargo_seconds=self.config.features.causal_embargo_seconds,
            allow_cache_lookup=use_cache,
        )
        builder.add_stage_latency("context_init", (time.perf_counter() - t_ctx) * 1000.0)

        # Stage 3: Tiered Hypothesis Execution.
        t_hyp = time.perf_counter()
        outputs, early_exit = self.executor.execute(ctx, self.label_space, mode=active_mode)
        builder.add_stage_latency("hypotheses", (time.perf_counter() - t_hyp) * 1000.0)
        builder.set_feature_events(ctx.events)
        builder.set_hypothesis_outputs(outputs)
        builder.set_early_exit(early_exit)

        # Stage 4: Calibration, Conflict Analysis, Arbitration & Gating.
        t_arb = time.perf_counter()
        decision, calibrated = self.arbitration.evaluate(outputs, self.label_space)
        builder.add_stage_latency("arbitration", (time.perf_counter() - t_arb) * 1000.0)
        builder.set_calibrated_outputs(calibrated)

        # Stage 5: Telemetry Emission.
        total_ms = (time.perf_counter() - t_start) * 1000.0
        trace = builder.build(total_latency_ms=total_ms)
        self.telemetry_sink.emit(trace)
        return ClassificationResult(decision=decision, trace=trace)

    def classify_batch(
        self,
        payloads: Sequence[RawImagePayload],
        *,
        mode: ExecutionMode | None = None,
        allow_cache_lookup: bool | None = None,
    ) -> list[ClassificationResult]:
        """Classify a sequence of payloads in order."""
        return [
            self.classify(payload, mode=mode, allow_cache_lookup=allow_cache_lookup)
            for payload in payloads
        ]

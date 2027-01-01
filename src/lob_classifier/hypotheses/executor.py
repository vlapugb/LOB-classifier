"""Tiered cascade and full-evaluation executor with fault and timeout isolation."""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import replace

from lob_classifier.arbitration import ArbitrationStage, ConflictAnalyzer
from lob_classifier.arbitration.conflict import (
    compute_weighted_distribution,
    top_label_and_margin,
)
from lob_classifier.domain import (
    ArbitrationConfig,
    CalibratedHypothesisOutput,
    ConflictConfig,
    EarlyExitConfig,
    EarlyExitInfo,
    ExecutionConfig,
    ExecutionMode,
    HypothesisOutput,
    HypothesisStatus,
    LabelSpace,
)
from lob_classifier.features import FeatureContext
from lob_classifier.hypotheses.base import BaseHypothesis


class EarlyExitPolicy:
    """Evaluates whether cascade execution may stop after the current tier."""

    def __init__(
        self,
        config: EarlyExitConfig,
        arbitration_stage: ArbitrationStage | None = None,
    ) -> None:
        self.config = config
        self.arbitration_stage = arbitration_stage
        self._fallback_conflict = ConflictAnalyzer(ConflictConfig())

    def should_exit(
        self,
        current_tier: int,
        outputs_so_far: list[HypothesisOutput],
        label_space: LabelSpace,
    ) -> EarlyExitInfo:
        """Return EarlyExitInfo indicating whether remaining tiers can be skipped."""
        if not self.config.enabled or current_tier < self.config.min_tier:
            return EarlyExitInfo(triggered=False)

        ok_outputs = [
            output
            for output in outputs_so_far
            if output.status == HypothesisStatus.OK and output.raw_scores
        ]
        if len(ok_outputs) < self.config.min_active_hypotheses:
            return EarlyExitInfo(triggered=False)

        if self.arbitration_stage is not None:
            calibrated = self.arbitration_stage.calibrate_outputs(ok_outputs, label_space)
            if len(calibrated) < self.config.min_active_hypotheses:
                return EarlyExitInfo(triggered=False)
            conflict = self.arbitration_stage.conflict_analyzer.analyze(calibrated, label_space)
        else:
            calibrated = []
            for output in ok_outputs:
                try:
                    probs = label_space.normalize_scores(output.raw_scores)
                except ValueError:
                    continue
                top_label, top_conf, _ = top_label_and_margin(probs, label_space)
                calibrated.append(
                    CalibratedHypothesisOutput(
                        output=output,
                        probabilities=probs,
                        top_label=top_label,
                        top_confidence=top_conf,
                        weight=1.0,
                    )
                )
            if len(calibrated) < self.config.min_active_hypotheses:
                return EarlyExitInfo(triggered=False)
            conflict = self._fallback_conflict.analyze(calibrated, label_space)

        avg_probs, positive, _ = compute_weighted_distribution(calibrated, label_space)
        if not positive:
            return EarlyExitInfo(triggered=False)

        top_label, top_confidence, margin = top_label_and_margin(avg_probs, label_space)
        if top_confidence < self.config.min_confidence:
            return EarlyExitInfo(triggered=False)
        if margin < self.config.min_margin:
            return EarlyExitInfo(triggered=False)
        if self.config.block_on_conflict and conflict.has_conflict:
            return EarlyExitInfo(triggered=False)

        return EarlyExitInfo(
            triggered=True,
            after_tier=current_tier,
            reason=(
                f"Early exit after tier {current_tier}: label={top_label}, "
                f"confidence={top_confidence:.4f}, margin={margin:.4f}"
            ),
        )


class StageExecutor:
    """Executes hypotheses tier-by-tier with optional cascade early exit and isolation."""

    def __init__(
        self,
        hypotheses: Sequence[BaseHypothesis],
        execution_config: ExecutionConfig,
        weights: dict[str, float] | None = None,
        timeouts_ms: dict[str, float | None] | None = None,
        arbitration_stage: ArbitrationStage | None = None,
    ) -> None:
        self.hypotheses: list[BaseHypothesis] = list(hypotheses)
        self.execution_config = execution_config
        self.weights: dict[str, float] = dict(weights) if weights else {}
        self.timeouts_ms: dict[str, float | None] = dict(timeouts_ms) if timeouts_ms else {}
        self.arbitration_stage = arbitration_stage

        policy_stage = arbitration_stage
        if policy_stage is None and self.weights:
            policy_stage = ArbitrationStage(ArbitrationConfig(), weights=self.weights)
        self._early_exit_policy = EarlyExitPolicy(
            execution_config.early_exit,
            arbitration_stage=policy_stage,
        )

        grouped: dict[int, list[BaseHypothesis]] = {}
        for hypothesis in self.hypotheses:
            grouped.setdefault(int(hypothesis.tier), []).append(hypothesis)
        self._tiers: list[tuple[int, list[BaseHypothesis]]] = sorted(
            grouped.items(), key=lambda pair: pair[0]
        )

    def _run_one(
        self,
        hypothesis: BaseHypothesis,
        ctx: FeatureContext,
        label_space: LabelSpace,
    ) -> HypothesisOutput:
        timeout_ms = self.timeouts_ms.get(hypothesis.name)
        t0 = time.perf_counter()

        if timeout_ms is not None and timeout_ms > 0.0:
            pool = ThreadPoolExecutor(max_workers=1)
            timed_out = False
            try:
                future = pool.submit(hypothesis.predict, ctx, label_space)
                output = future.result(timeout=timeout_ms / 1000.0)
            except FutureTimeoutError:
                timed_out = True
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return HypothesisOutput(
                    name=hypothesis.name,
                    version=hypothesis.version,
                    tier=hypothesis.tier,
                    status=HypothesisStatus.TIMEOUT,
                    latency_ms=elapsed_ms,
                    error=f"Timed out after {timeout_ms:.1f} ms",
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return HypothesisOutput(
                    name=hypothesis.name,
                    version=hypothesis.version,
                    tier=hypothesis.tier,
                    status=HypothesisStatus.ERROR,
                    latency_ms=elapsed_ms,
                    error=f"{type(exc).__name__}: {exc}",
                )
            finally:
                pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
        else:
            try:
                output = hypothesis.predict(ctx, label_space)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return HypothesisOutput(
                    name=hypothesis.name,
                    version=hypothesis.version,
                    tier=hypothesis.tier,
                    status=HypothesisStatus.ERROR,
                    latency_ms=elapsed_ms,
                    error=f"{type(exc).__name__}: {exc}",
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if output.latency_ms <= 0.0:
            return replace(output, latency_ms=elapsed_ms)
        return output

    def _run_tier(
        self,
        tier_hypotheses: list[BaseHypothesis],
        ctx: FeatureContext,
        label_space: LabelSpace,
    ) -> list[HypothesisOutput]:
        if self.execution_config.parallel_within_tier and len(tier_hypotheses) > 1:
            with ThreadPoolExecutor(max_workers=len(tier_hypotheses)) as pool:
                futures = [
                    pool.submit(self._run_one, hyp, ctx, label_space)
                    for hyp in tier_hypotheses
                ]
                return [future.result() for future in futures]
        return [self._run_one(hyp, ctx, label_space) for hyp in tier_hypotheses]

    def execute(
        self,
        ctx: FeatureContext,
        label_space: LabelSpace,
        mode: ExecutionMode | None = None,
    ) -> tuple[list[HypothesisOutput], EarlyExitInfo]:
        """Run hypotheses according to CASCADE or FULL_EVAL mode."""
        effective_mode = mode if mode is not None else self.execution_config.mode
        outputs: list[HypothesisOutput] = []

        for idx, (tier, tier_hypotheses) in enumerate(self._tiers):
            outputs.extend(self._run_tier(tier_hypotheses, ctx, label_space))
            if effective_mode == ExecutionMode.CASCADE and idx < len(self._tiers) - 1:
                early_exit = self._early_exit_policy.should_exit(tier, outputs, label_space)
                if early_exit.triggered:
                    skip_reason = f"early_exit_after_tier_{tier}"
                    for _, remaining_hyps in self._tiers[idx + 1 :]:
                        for hyp in remaining_hyps:
                            outputs.append(
                                HypothesisOutput(
                                    name=hyp.name,
                                    version=hyp.version,
                                    tier=hyp.tier,
                                    status=HypothesisStatus.SKIPPED,
                                    reason=skip_reason,
                                )
                            )
                    return outputs, early_exit

        return outputs, EarlyExitInfo(triggered=False)

"""Run the LOB-classifier pipeline on a real btc-lob-heatmaps dataset."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from lob_classifier import DecisionStatus, LOBClassifierPipeline
from lob_classifier.evaluation import EvaluationRunner, ManifestDatasetLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default_pipeline.yaml"
DEFAULT_DATASET = REPO_ROOT / "data" / "processed" / "btc-lob-heatmaps"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LOB-classifier on btc-lob-heatmaps.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Number of samples to evaluate (0 = full split).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loader = ManifestDatasetLoader(args.dataset)
    limit = None if args.limit <= 0 else args.limit

    t0 = time.perf_counter()
    samples = loader.load(args.split, limit=limit, balanced=False)
    print(f"Loaded {args.split}={len(samples)} in {time.perf_counter() - t0:.2f}s")

    pipeline = LOBClassifierPipeline.from_yaml(args.config)
    print(f"Configured hypotheses: {len(pipeline.hypotheses)}")
    if not pipeline.hypotheses:
        print(
            "Note: 0 hypotheses are currently registered in the config. "
            "Add your own hypotheses via @register_hypothesis(...) to evaluate predictions."
        )

    # Run evaluation with duplicate cache lookup disabled for clean benchmarking.
    t_eval = time.perf_counter()
    runner = EvaluationRunner(pipeline)
    report = runner.evaluate(samples, compare_cascade=True, allow_cache_lookup=False)

    rejected_quality = sum(
        1
        for sample in samples
        if pipeline.classify(sample.payload, allow_cache_lookup=False).decision.status
        == DecisionStatus.REJECTED_QUALITY
    )
    passed_quality = len(samples) - rejected_quality
    print(
        f"Quality gate: passed={passed_quality}, rejected={rejected_quality} | "
        f"Evaluated {args.split} in {time.perf_counter() - t_eval:.2f}s\n"
    )
    print(report.to_markdown())


if __name__ == "__main__":
    main()

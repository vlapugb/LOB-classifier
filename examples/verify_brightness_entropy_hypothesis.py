"""Run all 3 statistical verification checks for BrightnessEntropyHypothesis on BTC LOB data."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from lob_classifier import LOBClassifierPipeline
from lob_classifier.evaluation import (
    EvaluationRunner,
    ManifestDatasetLoader,
    verify_brightness_entropy_hypothesis,
)
from lob_classifier.hypotheses import (
    BrightnessEntropyHypothesis,
    extract_brightness_entropy_vector,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default_pipeline.yaml"
DEFAULT_DATASET = REPO_ROOT / "data" / "processed" / "btc-lob-heatmaps"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify BrightnessEntropyHypothesis on btc-lob-heatmaps."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Fit multinomial logistic BrightnessEntropyHypothesis on train before evaluation.",
    )
    parser.add_argument("--train-limit", type=int, default=0, help="0 = full train split.")
    parser.add_argument("--eval-limit", type=int, default=0, help="0 = full eval split.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loader = ManifestDatasetLoader(args.dataset)
    pipeline = LOBClassifierPipeline.from_yaml(args.config)

    if args.fit:
        train_limit = None if args.train_limit <= 0 else args.train_limit
        t_fit = time.perf_counter()
        train_samples = loader.load("train", limit=train_limit)
        x_rows: list[np.ndarray] = []
        y_rows: list[int] = []
        for sample in train_samples:
            ctx, rejected = pipeline.build_context(sample.payload, allow_cache_lookup=False)
            if rejected is not None:
                continue
            hm = ctx.get("lob_heatmap")
            x_rows.append(extract_brightness_entropy_vector(hm))
            y_rows.append(pipeline.label_space.index_of(sample.target.true_label))

        hyp = pipeline.get_hypothesis("brightness_entropy")
        if isinstance(hyp, BrightnessEntropyHypothesis) and x_rows:
            hyp.fit(
                np.vstack(x_rows),
                np.asarray(y_rows, dtype=np.int64),
                pipeline.label_space,
                lr=0.25,
                epochs=400,
                l2_reg=1e-2,
            )
            print(
                f"Fitted BrightnessEntropyHypothesis on {len(x_rows)} train samples "
                f"in {time.perf_counter() - t_fit:.2f}s"
            )

    eval_limit = None if args.eval_limit <= 0 else args.eval_limit
    t_eval = time.perf_counter()
    eval_samples = loader.load(args.split, limit=eval_limit)
    val_report = verify_brightness_entropy_hypothesis(
        pipeline,
        eval_samples,
        allow_cache_lookup=False,
    )
    print(
        f"Verified {args.split} ({val_report.num_samples} valid / {len(eval_samples)} total) "
        f"in {time.perf_counter() - t_eval:.2f}s\n"
    )
    print(val_report.to_markdown())

    print("\n")
    clf_report = EvaluationRunner(pipeline).evaluate(
        eval_samples,
        compare_cascade=False,
        allow_cache_lookup=False,
    )
    print(clf_report.to_markdown())


if __name__ == "__main__":
    main()

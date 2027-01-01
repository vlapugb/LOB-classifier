"""Offline runnable demo on synthetic 128x128 R/G LOB heatmaps."""

from __future__ import annotations

import json
from pathlib import Path

from lob_classifier import LOBClassifierPipeline
from lob_classifier.evaluation import EvaluationRunner, SyntheticLOBHeatmapGenerator
from lob_classifier.telemetry import result_to_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "default_pipeline.yaml"


def main() -> None:
    pipeline = LOBClassifierPipeline.from_yaml(CONFIG_PATH)
    gen = SyntheticLOBHeatmapGenerator(seed=42)
    samples = gen.generate_dataset(samples_per_class=20)

    print(f"Loaded pipeline with {len(pipeline.hypotheses)} registered hypotheses.")
    if not pipeline.hypotheses:
        print(
            "No hypotheses are configured yet. Register custom hypotheses with "
            "@register_hypothesis(...) and add them to configs/default_pipeline.yaml."
        )

    runner = EvaluationRunner(pipeline)
    report = runner.evaluate(samples, compare_cascade=True, allow_cache_lookup=False)
    print("\n" + report.to_markdown())

    # Show extracted LOB heatmap summary features for the first sample.
    ctx, rejected = pipeline.build_context(samples[0].payload, allow_cache_lookup=False)
    if rejected is None:
        hm = ctx.get("lob_heatmap")
        summary = {
            k: round(float(v), 4)
            for k, v in hm.items()
            if isinstance(v, (int, float))
        }
        print("\n## Sample LOB Heatmap Features\n")
        print(json.dumps(summary, indent=2))

    # Show a sanitized trace snippet for the first sample.
    sample_result = pipeline.classify(samples[0].payload, allow_cache_lookup=False)
    trace_dict = result_to_dict(sample_result)
    print("\n## Sample Sanitized Trace\n")
    print(json.dumps(trace_dict, indent=2)[:1500])


if __name__ == "__main__":
    main()

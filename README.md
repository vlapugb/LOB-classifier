# LOB-classifier

Modular 5-stage image-based **Limit Order Book (LOB) heatmap** classifier and hypothesis-testing framework.

The pipeline classifies `128x128` RGB order-book heatmaps (`R = Ask`, `G = Bid`, `B = 0`, 2x horizontal repeat) into configurable classes (default: `Up`, `Flat`, `Down`, plus `Unknown` abstention) while keeping temporal anti-leakage controls built in.

On `main`, the default hypothesis registry starts **empty** (`hypotheses: []`) so individual hypotheses can be developed, tested, and reviewed in isolated pull requests.

## Architecture Overview

1. **Stage 1 — Ingestion & Quality Gate (`lob_classifier.ingestion`):** Safe decoding (`Path`, `bytes`, `PIL.Image`, `np.ndarray`), decompression-bomb protection, no EXIF rotation, optional ROI crop, sparse LOB heatmap quality checks, SHA-256 + 64-bit `dHash`.
2. **Stage 2 — Lazy Feature Context (`lob_classifier.features`):** On-demand per-request memoization, thread-safe single-flight locking, bounded LRU cache keyed by `(content_hash, feature_name, version)`, causal embargo on similarity and duplicate lookups, lossless `128x64` R/G LOB heatmap extraction, and spatial patch embeddings.
3. **Stage 3 — Tiered Hypothesis Layer (`lob_classifier.hypotheses`):** Empty `default_registry` (`@register_hypothesis`), `BaseHypothesis`, `EarlyExitPolicy`, and `StageExecutor` supporting `CASCADE` early exit and `FULL_EVAL` benchmarking with error/timeout isolation.
4. **Stage 4 — Calibration & Arbitration (`lob_classifier.arbitration`):** Score calibration (`identity`, `temperature`, `shrinkage`), conflict analysis (disagreement ratio, normalized JS divergence, margin), pluggable strategies (`weighted_voting`, `priority_cascade`, `consensus`), and abstention gating.
5. **Stage 5 — Telemetry & Evaluation (`lob_classifier.telemetry`, `lob_classifier.evaluation`):** Sanitized JSONL/in-memory traces (never logging raw image bytes), anti-leakage `ManifestDatasetLoader`, pure-NumPy statistical primitives (`mann_whitney_u`, `spearman_correlation`, `chi_square_2x2`, `chi_square_contingency`, `conditional_probability_comparison`, `kruskal_wallis`, `holm_bonferroni`), per-hypothesis vs ensemble metrics, and `CASCADE` vs `FULL_EVAL` comparison.

See [docs/architecture.md](docs/architecture.md) for the full design specification and Mermaid diagram.

## Quickstart

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check src tests examples scripts
uv run mypy src
```

### Run the Offline Synthetic Demo

```bash
uv run python examples/run_hypothesis_demo.py
```

### Verify `brightness_entropy` Statistically

```bash
uv run python examples/verify_brightness_entropy_hypothesis.py --split val
```

### Run on the Included Dataset

The processed dataset lives at `data/processed/btc-lob-heatmaps/` (see [data/README.md](data/README.md) for the dataset card and [scripts/generate_heatmaps.py](scripts/generate_heatmaps.py) for the builder CLI).

```bash
uv run python examples/evaluate_btc_dataset.py --limit 200 --split val
```

Pass `--limit 0` to evaluate on the full split.

## Adding a New Hypothesis

```python
from lob_classifier import BaseHypothesis, HypothesisTier, LabelSpace, register_hypothesis
from lob_classifier.features import FeatureContext
from lob_classifier.hypotheses import abstain_output, ok_output


@register_hypothesis("my_hypothesis")
class MyHypothesis(BaseHypothesis):
    name = "my_hypothesis"
    tier = HypothesisTier.TIER_1_HEURISTIC
    required_features = ("lob_heatmap",)

    def predict(self, ctx: FeatureContext, label_space: LabelSpace):
        feats = ctx.get("lob_heatmap")
        signal = float(feats["obi_recent"])
        if abs(signal) < 0.05:
            return abstain_output(self, reason="neutral signal")
        scores = {"Up": max(0.0, signal), "Flat": 0.2, "Down": max(0.0, -signal)}
        return ok_output(self, raw_scores=scores, confidence=min(1.0, abs(signal)))
```

Then enable it in [configs/default_pipeline.yaml](configs/default_pipeline.yaml) under `hypotheses:` and run `EvaluationRunner`.

## Project Layout

```text
configs/default_pipeline.yaml   Declarative pipeline configuration (hypotheses: [])
data/
  README.md                     Dataset card for btc-lob-heatmaps
  processed/btc-lob-heatmaps/   18,579 RGB PNG heatmaps (train/val/test), manifest.csv, metadata.json
scripts/
  generate_heatmaps.py          CLI script to rebuild heatmaps from raw CSV
docs/architecture.md            Detailed 5-stage specification and diagrams
examples/                       Runnable synthetic demo and BTC dataset evaluator
src/lob_classifier/
  domain/                       LabelSpace, data models, Pydantic config
  ingestion/                    Loader, ROI preprocessor, sparse QualityGate, hashes
  features/                     Lazy context, LRU cache, causal indexes, extractors
  hypotheses/                   BaseHypothesis, empty registry, EarlyExitPolicy, StageExecutor
  arbitration/                  Calibrators, conflict analyzer, strategies, gate
  telemetry/                    TraceBuilder, sanitization, memory/JSONL/composite sinks
  evaluation/                   Anti-leakage loader, synthetic generator, metrics, stats, runner
  pipeline.py                   LOBClassifierPipeline 5-stage facade
tests/                          Unit and end-to-end TDD test suites
```

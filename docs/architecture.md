# Architecture Specification

## Overview

`LOB-classifier` implements a modular 5-stage image classification and hypothesis-testing pipeline tailored to **Limit Order Book (LOB) heatmaps**. On `main`, the default hypothesis registry starts empty so hypotheses can be developed, statistically verified, and reviewed independently in pull requests.

```mermaid
flowchart TD
    IN["RawImagePayload<br/>(path / bytes / PIL / ndarray + allowlisted SampleMetadata)"]

    subgraph S1["Stage 1: Ingestion & Quality Gate"]
        DEC["Safe RGB Decode<br/>(no EXIF rotation, size/pixel guards)"]
        ROI["Optional ROI Crop<br/>(read-only uint8 array)"]
        QG{"Sparse Quality Gate<br/>(both sides, active right edge)"}
        HASH["SHA-256 + 64-bit dHash"]
        DEC --> ROI --> QG
        QG -->|PASS| HASH
    end

    subgraph S2["Stage 2: Lazy Feature Context"]
        CTX["FeatureContext<br/>(memoization + per-key single-flight lock)"]
        CACHE[("InMemoryLRUCache<br/>(content_hash, name, version)")]
        IDX[("Causal SimilarityIndex & DuplicateCache<br/>(candidate.ts <= query.ts - embargo)")]
        EXT1["ImageStats & LOBHeatmap<br/>(lossless 128x64 R/G grid)"]
        EXT2["VisionEmbedding<br/>(PatchHistogram or custom backend)"]
        CTX <--> CACHE
        CTX <--> IDX
        CTX -. lazy .-> EXT1
        CTX -. lazy .-> EXT2
    end

    subgraph S3["Stage 3: Tiered Hypothesis Execution (Empty Default Registry)"]
        MODE{"ExecutionMode"}
        T0["Tier 0: User Cache Hypotheses"]
        T1["Tier 1: User Heuristic Hypotheses"]
        T2["Tier 2: User Embedding / ML Hypotheses"]
        T3["Tier 3+: User Deep CV / External Hypotheses"]
        EE{"EarlyExitPolicy<br/>(CASCADE only)"}
        MODE -->|CASCADE| T0 --> EE
        EE -->|continue| T1 --> EE
        EE -->|continue| T2 --> EE
        EE -->|continue| T3
        MODE -->|FULL_EVAL| T0 & T1 & T2 & T3
    end

    subgraph S4["Stage 4: Calibration, Arbitration & Gating"]
        CAL["ScoreCalibrator<br/>(Identity / Temperature / Shrinkage)"]
        CONF["ConflictAnalyzer<br/>(disagreement, normalized JS div, margin)"]
        ARB["Arbitrator<br/>(WeightedVoting / PriorityCascade / Consensus)"]
        GATE["DecisionGate<br/>(DECIDED or ABSTAINED Unknown)"]
        CAL --> CONF --> ARB --> GATE
    end

    subgraph S5["Stage 5: Telemetry & Evaluation"]
        RES["ClassificationResult (Decision + ExecutionTrace)"]
        SINK["TelemetrySink (InMemory / JSONL / Composite)"]
        EVAL["EvaluationRunner (per-hypothesis, ensemble, cascade diff)"]
        RES --> SINK
        RES -. batch .-> EVAL
    end

    IN --> DEC
    QG -->|REJECTED_QUALITY| RES
    HASH --> CTX --> MODE
    EE -->|early exit| CAL
    T3 --> CAL
    GATE --> RES
```

## Dataset Encoding Contract (`data/processed/btc-lob-heatmaps`)

- **Shape & dtype:** `(128, 128, 3)` `uint8` RGB PNG.
- **Channel semantics:** `R (0)` = Ask volume intensity, `G (1)` = Bid volume intensity, `B (2)` = unused (`0`).
- **Horizontal axis (time):** 64 ticks stretched 2x via `np.repeat(grid, 2, axis=1)` without interpolation. `NormalizedImage.get_tick_grid(2)` recovers the exact `(128, 64, 3)` tick grid with zero channel bleed.
- **Vertical axis (price):** Row `0` is top (highest price), row `127` is bottom (lowest price), `center_row = 64`. Upward price movement decreases row index, so `price_change_ticks = mid_row[0] - mid_row[-1] > 0`.
- **Volume encoding:** Occupied pixels lie in `[25, 255]` via `gamma = 0.7`; empty space stays `0` (~75-85% of the frame).

## Anti-Leakage Guarantees

1. **Temporal embargo:** When both query and candidate provide timestamps, `SimilarityIndex` and `DuplicateCache` exclude any candidate with `candidate.timestamp > query.timestamp - timedelta(seconds=causal_embargo_seconds)`.
2. **Cache toggle:** `allow_cache_lookup=False` disables cache hits during clean hypothesis benchmarking.
3. **Manifest column isolation:** `ManifestDatasetLoader` passes only image path and allowlisted metadata (`sample_id`, UTC `timestamp`, `symbol`, `timeframe`, `source`) into `RawImagePayload`. Target and future return fields (`label`, `mid_end`, `spread_end`, `ret_k40_bps`, `ret_k20_bps`) remain exclusively in `TargetInfo`.

## Plugging In Hypotheses & Vision Models

- **Hypotheses (`Stage 3`):** Subclass `BaseHypothesis`, register with `@register_hypothesis("<key>")`, and list it in `configs/default_pipeline.yaml` under `hypotheses:` (or pass via `extra_hypotheses=[...]` for experiments).
- **Embeddings (`Stage 2`):** Implement `VisionEmbeddingBackend` (`name`, `version`, `embed(image) -> np.ndarray`) and pass it to `LOBClassifierPipeline.from_yaml(..., embedding_backend=my_clip_backend)`.

## Telemetry Safety

`trace_to_dict` and `result_to_dict` recursively sanitize all outputs: raw `bytes`, `bytearray`, `memoryview`, and large or multi-dimensional `np.ndarray` buffers are redacted so logs remain compact and strictly JSON-serializable.

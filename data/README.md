# BTC Limit Order Book Heatmap Dataset

This directory contains the processed **BTCUSDT.P Limit Order Book (LOB) heatmap** dataset used by `LOB-classifier`.

![Preview Grid](processed/btc-lob-heatmaps/preview_grid.png)

## Layout

```text
data/
├── README.md
└── processed/
    └── btc-lob-heatmaps/
        ├── manifest.csv            # Sample index, split, label, UTC timestamp, forward returns
        ├── metadata.json           # Encoding parameters, train-fitted thresholds, split counts
        ├── preview_grid.png        # 3x5 visual contact sheet from the test split
        ├── train/
        │   ├── Up/*.png
        │   ├── Flat/*.png
        │   └── Down/*.png
        ├── val/
        │   ├── Up/*.png
        │   ├── Flat/*.png
        │   └── Down/*.png
        └── test/
            ├── Up/*.png
            ├── Flat/*.png
            └── Down/*.png
```

## Splits & Class Distribution

Chronological **70 / 15 / 15** split over non-overlapping valid windows (`stride_ticks = 200`, `window_ticks = 64`, `horizon_k = 40`, gap filter `max_gap_ms = 2000`):

| Split | Up | Flat | Down | Total |
| --- | ---: | ---: | ---: | ---: |
| `train` | 4,363 | 4,335 | 4,307 | 13,005 |
| `val` | 1,080 | 654 | 1,053 | 2,787 |
| `test` | 865 | 992 | 930 | 2,787 |
| **Total** | **6,308** | **5,981** | **6,290** | **18,579** |

## Image Encoding

- **Format:** `128x128` 8-bit RGB PNG (`uint8`).
- **Channels:** `R` = Ask volume intensity, `G` = Bid volume intensity, `B` = unused (`0`).
- **Time axis (X):** `64` ticks (~16 seconds at 250 ms/tick), stretched 2x horizontally with `np.repeat(grid, 2, axis=1)` to prevent interpolation bleed between `R` and `G`.
- **Price axis (Y):** `128` price rows centered at `center_row = 64` (top row `0` is highest price).
- **Volume scaling:** Positive quantities mapped into `[25, 255]` via `gamma = 0.7` and `q99_train_log1p_qty` fitted strictly on `train`. Empty space stays `0`.

## Anti-Leakage Notes

- `alpha_train` (`0.1998 bps`) and `q99_train_log1p_qty` (`3.8868`) are computed strictly on `train`.
- Non-overlapping windows prevent adjacent-frame leakage across splits.
- `ManifestDatasetLoader` exposes **only** image paths and allowlisted metadata (`sample_id`, UTC `timestamp`, `symbol`, `source`) to the classifier; `label`, `mid_end`, `spread_end`, `ret_k40_bps`, and `ret_k20_bps` remain strictly inside `TargetInfo`.

## Rebuilding From Raw CSV

```bash
uv run python scripts/generate_heatmaps.py \
  --src-csv path/to/1-09-1-20.csv \
  --out-dir data/processed/btc-lob-heatmaps
```

## Loading in Python

```python
from lob_classifier.evaluation import ManifestDatasetLoader

loader = ManifestDatasetLoader("data/processed/btc-lob-heatmaps")
train_samples = loader.load("train")
val_samples = loader.load("val")
test_samples = loader.load("test")
```

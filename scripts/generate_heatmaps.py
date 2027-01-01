#!/usr/bin/env python3
"""Generate a leak-free 128x128 RGB PNG LOB Heatmap dataset from a raw LOB CSV."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "processed" / "btc-lob-heatmaps"

TICK_SIZE = 0.1
N_LEVELS = 10
WINDOW_T = 64
HORIZON_K = 40
HORIZON_REF_K = 20
STRIDE = 200
MAX_GAP_MS = 2000
GRID_H = 128
CENTER_ROW = 64
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
VOL_QUANTILE = 0.99
GAMMA = 0.7
INTENSITY_MIN = 25.0
INTENSITY_SPAN = 230.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 128x128 RGB LOB heatmap PNG dataset.")
    parser.add_argument("--src-csv", type=Path, required=True, help="Path to raw LOB CSV file.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination directory for processed heatmaps and manifest.",
    )
    return parser.parse_args()


def to_intensity(qty: np.ndarray, q99: float) -> np.ndarray:
    """Map positive quantities to uint8 intensities in [25, 255]; 0 stays 0."""
    out = np.zeros(qty.shape, dtype=np.uint8)
    pos = qty > 0.0
    if np.any(pos):
        norm = np.clip(np.log1p(qty[pos]) / q99, 0.0, 1.0)
        out[pos] = np.rint(INTENSITY_MIN + INTENSITY_SPAN * (norm**GAMMA)).astype(np.uint8)
    return out


def main() -> None:
    args = parse_args()
    src_csv: Path = args.src_csv
    out_dir: Path = args.out_dir

    t0 = time.time()
    print(f"Loading CSV from {src_csv} ...")

    bid_p_cols = [str(2 + 2 * i) for i in range(N_LEVELS)]
    bid_q_cols = [str(3 + 2 * i) for i in range(N_LEVELS)]
    ask_p_cols = [str(22 + 2 * i) for i in range(N_LEVELS)]
    ask_q_cols = [str(23 + 2 * i) for i in range(N_LEVELS)]
    usecols = ["0", "1"] + bid_p_cols + bid_q_cols + ask_p_cols + ask_q_cols

    dtypes: dict[str, object] = {"0": np.int64, "1": str}
    for c in bid_p_cols + bid_q_cols + ask_p_cols + ask_q_cols:
        dtypes[c] = np.float64

    df = pd.read_csv(src_csv, usecols=usecols, dtype=dtypes)
    n_rows = len(df)
    print(f"Loaded {n_rows:,} rows in {time.time() - t0:.1f}s")

    ts = df["0"].to_numpy(dtype=np.int64)
    dt_str = df["1"].to_numpy()
    bid_p = df[bid_p_cols].to_numpy(dtype=np.float64)
    bid_q = df[bid_q_cols].to_numpy(dtype=np.float64)
    ask_p = df[ask_p_cols].to_numpy(dtype=np.float64)
    ask_q = df[ask_q_cols].to_numpy(dtype=np.float64)
    del df

    mid = 0.5 * (bid_p[:, 0] + ask_p[:, 0])
    spread = ask_p[:, 0] - bid_p[:, 0]

    dt = np.diff(ts)
    gap_flags = np.concatenate(([0], (dt > MAX_GAP_MS).astype(np.int32)))
    gap_cs = np.concatenate(([0], np.cumsum(gap_flags)))

    idxs = np.arange(WINDOW_T - 1, n_rows - HORIZON_K, STRIDE, dtype=np.int64)
    valid_mask = (gap_cs[idxs + HORIZON_K + 1] - gap_cs[idxs - WINDOW_T + 2]) == 0
    idxs = idxs[valid_mask]
    n_samples = len(idxs)
    assert n_samples > 0, "No valid windows found."

    n_train = int(TRAIN_FRAC * n_samples)
    n_val = int((TRAIN_FRAC + VAL_FRAC) * n_samples)
    splits = np.empty(n_samples, dtype=object)
    splits[:n_train] = "train"
    splits[n_train:n_val] = "val"
    splits[n_val:] = "test"

    mid_cs = np.concatenate(([0.0], np.cumsum(mid, dtype=np.float64)))
    m_plus_40 = (mid_cs[idxs + 1 + HORIZON_K] - mid_cs[idxs + 1]) / float(HORIZON_K)
    ret_40 = (m_plus_40 - mid[idxs]) / mid[idxs]
    m_plus_20 = (mid_cs[idxs + 1 + HORIZON_REF_K] - mid_cs[idxs + 1]) / float(HORIZON_REF_K)
    ret_20 = (m_plus_20 - mid[idxs]) / mid[idxs]

    alpha_train = float(np.quantile(np.abs(ret_40[:n_train]), 1.0 / 3.0))
    labels = np.where(
        ret_40 > alpha_train,
        "Up",
        np.where(ret_40 < -alpha_train, "Down", "Flat"),
    )

    last_train_row = int(idxs[n_train - 1])
    train_log_q = np.concatenate(
        [
            np.log1p(np.maximum(bid_q[: last_train_row + 1].ravel(), 0.0)),
            np.log1p(np.maximum(ask_q[: last_train_row + 1].ravel(), 0.0)),
        ]
    )
    q99_train = float(np.quantile(train_log_q, VOL_QUANTILE))
    del train_log_q
    print(
        f"n_samples={n_samples:,} (train={n_train:,}, val={n_val - n_train:,}, "
        f"test={n_samples - n_val:,})"
    )
    print(f"alpha_train={alpha_train:.8e} ({alpha_train * 1e4:.4f} bps), q99_train={q99_train:.6f}")

    bid_ticks = np.rint(bid_p / TICK_SIZE).astype(np.int64)
    ask_ticks = np.rint(ask_p / TICK_SIZE).astype(np.int64)
    bid_int = to_intensity(bid_q, q99_train)
    ask_int = to_intensity(ask_q, q99_train)
    del bid_p, ask_p, bid_q, ask_q

    for sp in ("train", "val", "test"):
        for lb in ("Up", "Flat", "Down"):
            (out_dir / sp / lb).mkdir(parents=True, exist_ok=True)

    col_idx = np.broadcast_to(np.arange(WINDOW_T, dtype=np.int64)[:, None], (WINDOW_T, N_LEVELS))
    manifest_rows = []
    counts = {sp: {"Up": 0, "Flat": 0, "Down": 0} for sp in ("train", "val", "test")}

    t_render = time.time()
    for i in range(n_samples):
        t_end = int(idxs[i])
        t_start = t_end - WINDOW_T + 1
        sp = str(splits[i])
        lb = str(labels[i])
        sample_id = f"lob_{i:05d}"
        rel_path = f"{sp}/{lb}/{sample_id}.png"
        out_path = out_dir / rel_path

        ref_tick = int((bid_ticks[t_end, 0] + ask_ticks[t_end, 0]) // 2)
        grid = np.zeros((GRID_H, WINDOW_T, 3), dtype=np.uint8)

        a_rows = CENTER_ROW - (ask_ticks[t_start : t_end + 1] - ref_tick)
        a_mask = (a_rows >= 0) & (a_rows < GRID_H)
        if np.any(a_mask):
            np.maximum.at(
                grid[:, :, 0],
                (a_rows[a_mask], col_idx[a_mask]),
                ask_int[t_start : t_end + 1][a_mask],
            )

        b_rows = CENTER_ROW - (bid_ticks[t_start : t_end + 1] - ref_tick)
        b_mask = (b_rows >= 0) & (b_rows < GRID_H)
        if np.any(b_mask):
            np.maximum.at(
                grid[:, :, 1],
                (b_rows[b_mask], col_idx[b_mask]),
                bid_int[t_start : t_end + 1][b_mask],
            )

        img = np.repeat(grid, 2, axis=1)
        Image.fromarray(img, mode="RGB").save(out_path, compress_level=3)

        counts[sp][lb] += 1
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "rel_path": rel_path,
                "split": sp,
                "label": lb,
                "end_row_idx": t_end,
                "end_ts_ms": int(ts[t_end]),
                "end_datetime": str(dt_str[t_end]),
                "mid_end": round(float(mid[t_end]), 4),
                "spread_end": round(float(spread[t_end]), 4),
                "ret_k40_bps": round(float(ret_40[i] * 1e4), 4),
                "ret_k20_bps": round(float(ret_20[i] * 1e4), 4),
            }
        )

        if (i + 1) % 3000 == 0 or (i + 1) == n_samples:
            print(f"Rendered {i + 1:,}/{n_samples:,} PNGs ({time.time() - t_render:.1f}s)")

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(out_dir / "manifest.csv", index=False)

    metadata = {
        "source_csv": src_csv.name,
        "source_rows": n_rows,
        "tick_size": TICK_SIZE,
        "n_levels": N_LEVELS,
        "window_ticks": WINDOW_T,
        "window_seconds": WINDOW_T * 0.25,
        "horizon_k": HORIZON_K,
        "horizon_seconds": HORIZON_K * 0.25,
        "horizon_ref_k": HORIZON_REF_K,
        "horizon_ref_seconds": HORIZON_REF_K * 0.25,
        "stride_ticks": STRIDE,
        "max_gap_ms": MAX_GAP_MS,
        "image_shape": [GRID_H, WINDOW_T * 2, 3],
        "image_mode": "RGB",
        "channels": {"R": "ask_intensity", "G": "bid_intensity", "B": "unused_zero"},
        "center_row": CENTER_ROW,
        "horizontal_resize": "np.repeat(grid, 2, axis=1)",
        "volume_quantile_train": VOL_QUANTILE,
        "q99_train_log1p_qty": q99_train,
        "gamma": GAMMA,
        "intensity_min_occupied": INTENSITY_MIN,
        "intensity_span_occupied": INTENSITY_SPAN,
        "labeling_formula": "ret = (mean(mid[t+1..t+k]) - mid[t]) / mid[t]",
        "alpha_train": alpha_train,
        "alpha_train_bps": alpha_train * 1e4,
        "split_method": "chronological 70/15/15 on non-overlapping valid windows",
        "total_images": n_samples,
        "counts": counts,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    fig, axes = plt.subplots(3, 5, figsize=(15, 9.6), facecolor="#111111")
    for r_idx, lb in enumerate(("Up", "Flat", "Down")):
        sub = manifest_df[
            (manifest_df["split"] == "test") & (manifest_df["label"] == lb)
        ].reset_index(drop=True)
        pick = np.linspace(0, len(sub) - 1, 5, dtype=int)
        for c_idx, p_i in enumerate(pick):
            ax = axes[r_idx, c_idx]
            row = sub.iloc[p_i]
            arr = np.asarray(Image.open(out_dir / row["rel_path"]))
            ax.imshow(arr, interpolation="nearest")
            ax.set_title(
                f"{lb} | {row['ret_k40_bps']:+.2f} bps\n{row['sample_id']}",
                color="white",
                fontsize=9,
                pad=4,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#444444")

    legend_handles = [
        mpatches.Patch(color="#e63939", label="Red = Ask volume"),
        mpatches.Patch(color="#39e639", label="Green = Bid volume"),
        mpatches.Patch(color="#000000", label="Black = Empty / Spread"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#222222",
        edgecolor="#555555",
        labelcolor="white",
        fontsize=10,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "BTCUSDT.P LOB Heatmaps — Test Split Samples (128×128 RGB PNG, T=16s, Horizon=10s)",
        color="white",
        fontsize=13,
        y=0.98,
    )
    plt.tight_layout(rect=(0.0, 0.05, 1.0, 0.95))
    fig.savefig(out_dir / "preview_grid.png", dpi=130, facecolor="#111111")
    plt.close(fig)

    print(f"Done in {time.time() - t0:.1f}s. Saved to {out_dir}")
    print("Counts:", json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()

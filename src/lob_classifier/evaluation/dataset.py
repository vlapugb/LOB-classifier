"""Anti-leakage manifest and directory-based dataset loaders."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from lob_classifier.domain.models import RawImagePayload, SampleMetadata


@dataclass(frozen=True)
class TargetInfo:
    """Ground-truth target and future-return fields kept isolated from model inputs."""

    true_label: str
    ret_k40_bps: float | None = None
    ret_k20_bps: float | None = None
    split: str | None = None


@dataclass(frozen=True)
class DatasetSample:
    """Pairs an anti-leakage model input payload with its evaluation target."""

    payload: RawImagePayload
    target: TargetInfo


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    return float(text)


def _parse_timestamp_ms(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        ms = int(text)
    except ValueError:
        ms = int(float(text))
    return datetime.fromtimestamp(ms / 1000.0, tz=UTC)


def _apply_limit(
    samples: list[DatasetSample],
    *,
    limit: int | None,
    balanced: bool,
) -> list[DatasetSample]:
    if limit is None:
        return samples
    if limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    if limit == 0 or not samples:
        return []
    if not balanced:
        return samples[:limit]

    grouped: dict[str, list[DatasetSample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.target.true_label].append(sample)

    labels = sorted(grouped.keys())
    quotas = dict.fromkeys(labels, 0)
    remaining = limit

    # Distribute slots round-robin while respecting each class's available size.
    while remaining > 0:
        progressed = False
        for label in labels:
            if remaining == 0:
                break
            if quotas[label] < len(grouped[label]):
                quotas[label] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    selected: list[DatasetSample] = []
    for label in labels:
        selected.extend(grouped[label][: quotas[label]])
    selected.sort(key=lambda s: s.payload.metadata.sample_id or "")
    return selected


class ManifestDatasetLoader:
    """Loads LOB heatmap splits while enforcing strict metadata anti-leakage."""

    def __init__(
        self,
        dataset_root: str | Path,
        *,
        symbol: str | None = "BTCUSDT.P",
        timeframe: str | None = None,
        source: str = "btc-lob-heatmaps",
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.symbol = symbol
        self.timeframe = timeframe
        self.source = source

    def load(
        self,
        split: str,
        *,
        limit: int | None = None,
        balanced: bool = False,
    ) -> list[DatasetSample]:
        """Load samples for a split from ``manifest.csv`` or ``split/<label>/*.png``."""
        manifest_path = self.dataset_root / "manifest.csv"
        if manifest_path.is_file():
            samples = self._load_from_manifest(manifest_path, split)
        else:
            samples = self._load_from_directories(split)
        return _apply_limit(samples, limit=limit, balanced=balanced)

    def _load_from_manifest(self, manifest_path: Path, split: str) -> list[DatasetSample]:
        samples: list[DatasetSample] = []
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row.get("split") != split:
                    continue
                rel_path = row["rel_path"]
                image_path = self.dataset_root / rel_path
                raw_sample_id = (row.get("sample_id") or "").strip()
                sample_id = raw_sample_id or image_path.stem
                timestamp = _parse_timestamp_ms(row.get("end_ts_ms"))

                # Strictly allowlist inference metadata; never copy label or future fields.
                metadata = SampleMetadata(
                    sample_id=sample_id,
                    timestamp=timestamp,
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    source=self.source,
                    extra={},
                )
                target = TargetInfo(
                    true_label=row["label"],
                    ret_k40_bps=_parse_optional_float(row.get("ret_k40_bps")),
                    ret_k20_bps=_parse_optional_float(row.get("ret_k20_bps")),
                    split=split,
                )
                payload = RawImagePayload(image_path=image_path, metadata=metadata)
                samples.append(DatasetSample(payload=payload, target=target))
        return samples

    def _load_from_directories(self, split: str) -> list[DatasetSample]:
        split_dir = self.dataset_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        samples: list[DatasetSample] = []
        label_dirs = sorted(path for path in split_dir.iterdir() if path.is_dir())
        for label_dir in label_dirs:
            true_label = label_dir.name
            for image_path in sorted(label_dir.glob("*.png")):
                metadata = SampleMetadata(
                    sample_id=image_path.stem,
                    timestamp=None,
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    source=self.source,
                    extra={},
                )
                target = TargetInfo(true_label=true_label, split=split)
                payload = RawImagePayload(image_path=image_path, metadata=metadata)
                samples.append(DatasetSample(payload=payload, target=target))
        return samples

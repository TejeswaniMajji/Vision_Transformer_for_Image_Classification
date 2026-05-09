from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any
import json

from datasets import Dataset


def compute_split_stats(dataset: Dataset) -> dict[str, Any]:
    labels = dataset["fine_label"]
    counts = Counter(labels)
    return {
        "num_samples": len(dataset),
        "num_classes_seen": len(counts),
        "class_distribution": dict(sorted(counts.items(), key=lambda kv: kv[0])),
    }


def export_data_metadata(
    output_path: str | Path,
    train_stats: dict[str, Any],
    val_stats: dict[str, Any],
    test_stats: dict[str, Any],
    id2label: dict[int, str],
    config_obj: Any,
) -> None:
    payload = {
        "dataset": "cifar100",
        "splits": {"train": train_stats, "validation": val_stats, "test": test_stats},
        "id2label": id2label,
        "config": asdict(config_obj),
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

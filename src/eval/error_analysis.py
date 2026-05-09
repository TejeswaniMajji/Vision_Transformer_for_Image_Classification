from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def save_confusion_matrix(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    labels: list[int],
    output_path: str | Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, cmap="Blues")
    plt.title("Confusion Matrix - CIFAR-100 (ViT)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def collect_failure_examples(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    id2label: dict[int, str],
    top_k: int = 20,
) -> list[dict[str, str | float]]:
    mismatches = np.where(y_true != y_pred)[0]
    if len(mismatches) == 0:
        return []

    confidence = probs[mismatches, y_pred[mismatches]]
    sorted_indices = mismatches[np.argsort(confidence)[::-1]]
    top_indices = sorted_indices[:top_k]

    rows: list[dict[str, str | float]] = []
    for idx in top_indices:
        rows.append(
            {
                "sample_index": int(idx),
                "true_label": id2label[int(y_true[idx])],
                "predicted_label": id2label[int(y_pred[idx])],
                "predicted_confidence": float(probs[idx, y_pred[idx]]),
            }
        )
    return rows

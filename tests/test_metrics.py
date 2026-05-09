import numpy as np

from src.train.metrics import compute_metrics


def test_compute_metrics_outputs_expected_keys() -> None:
    logits = np.array([[0.1, 0.9], [0.8, 0.2], [0.9, 0.1]])
    labels = np.array([1, 0, 1])
    metrics = compute_metrics((logits, labels))

    assert "accuracy_top1" in metrics
    assert "accuracy_top5" in metrics
    assert "f1_macro" in metrics
    assert 0.0 <= metrics["accuracy_top1"] <= 1.0

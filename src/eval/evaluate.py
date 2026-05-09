from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import classification_report
from transformers import Trainer, TrainingArguments

from src.data.dataset import DatasetBundle, collate_fn
from src.eval.error_analysis import collect_failure_examples
from src.train.metrics import compute_metrics


def evaluate_model(
    model: Any,
    bundle: DatasetBundle,
    id2label: dict[int, str],
) -> dict[str, Any]:
    eval_args = TrainingArguments(
        output_dir="artifacts/eval-tmp",
        remove_unused_columns=False,
        per_device_eval_batch_size=16,
    )
    trainer = Trainer(
        model=model,
        args=eval_args,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )
    outputs = trainer.predict(bundle.test)
    logits = outputs.predictions
    labels = outputs.label_ids
    preds = np.argmax(logits, axis=-1)
    probs = softmax(logits)

    metrics = compute_metrics((logits, labels))
    report = classification_report(
        labels,
        preds,
        labels=list(id2label.keys()),
        target_names=[id2label[k] for k in sorted(id2label)],
        output_dict=True,
        zero_division=0,
    )
    hard_failures = collect_failure_examples(labels, preds, probs, id2label, top_k=25)

    return {
        "metrics": metrics,
        "classification_report": report,
        "labels": labels,
        "predictions": preds,
        "probabilities": probs,
        "hard_failures": hard_failures,
    }


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

from src.config import AppConfig
from src.data.dataset import DatasetBundle, collate_fn
from src.train.metrics import compute_metrics


def _training_args(config: AppConfig) -> TrainingArguments:
    training = config.training
    return TrainingArguments(
        output_dir=training.output_dir,
        seed=training.seed,
        per_device_train_batch_size=training.per_device_train_batch_size,
        per_device_eval_batch_size=training.per_device_eval_batch_size,
        num_train_epochs=training.num_train_epochs,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        warmup_ratio=training.warmup_ratio,
        logging_steps=training.logging_steps,
        eval_steps=training.eval_steps,
        save_steps=training.save_steps,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        fp16=training.use_fp16 and torch.cuda.is_available(),
        dataloader_pin_memory=torch.cuda.is_available(),
        report_to=[],
        remove_unused_columns=False,
    )


def train_and_evaluate(
    config: AppConfig,
    bundle: DatasetBundle,
    model: torch.nn.Module,
    extra_params: dict[str, Any],
) -> dict[str, Any]:
    set_seed(config.training.seed)
    Path(config.training.output_dir).mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model=model,
        args=_training_args(config),
        train_dataset=bundle.train,
        eval_dataset=bundle.validation,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    if config.training.report_to_mlflow:
        mlflow.set_experiment(config.training.mlflow_experiment_name)
        with mlflow.start_run():
            mlflow.log_params(extra_params)
            trainer.train()
            eval_metrics = trainer.evaluate(bundle.validation, metric_key_prefix="val")
            test_metrics = trainer.evaluate(bundle.test, metric_key_prefix="test")
            _log_metrics_to_mlflow(eval_metrics)
            _log_metrics_to_mlflow(test_metrics)
            trainer.save_model(config.training.output_dir)
            trainer.save_metrics("val", eval_metrics)
            trainer.save_metrics("test", test_metrics)
            trainer.save_state()
    else:
        trainer.train()
        eval_metrics = trainer.evaluate(bundle.validation, metric_key_prefix="val")
        test_metrics = trainer.evaluate(bundle.test, metric_key_prefix="test")
        trainer.save_model(config.training.output_dir)
        trainer.save_metrics("val", eval_metrics)
        trainer.save_metrics("test", test_metrics)
        trainer.save_state()

    return {"val": eval_metrics, "test": test_metrics}


def _log_metrics_to_mlflow(metrics: dict[str, Any]) -> None:
    sanitized = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float, np.floating)):
            sanitized[key] = float(value)
    if sanitized:
        mlflow.log_metrics(sanitized)

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    dataset_name: str = "cifar100"
    train_split: str = "train"
    test_split: str = "test"
    validation_size: float = 0.1
    image_size: int = 224
    num_workers: int = 2
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None


@dataclass
class TrainingConfig:
    output_dir: str = "artifacts/models/vit-cifar100"
    seed: int = 42
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 32
    num_train_epochs: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.1
    logging_steps: int = 50
    eval_steps: int = 200
    save_steps: int = 200
    use_fp16: bool = False
    report_to_mlflow: bool = True
    mlflow_experiment_name: str = "vit-cifar100"


@dataclass
class RuntimeConfig:
    device: str = "auto"
    num_labels: int = 100


@dataclass
class AppConfig:
    data: DataConfig
    training: TrainingConfig
    runtime: RuntimeConfig


def _read_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_app_config(train_config_path: str | Path) -> AppConfig:
    raw = _read_yaml(train_config_path)
    return AppConfig(
        data=DataConfig(**raw.get("data", {})),
        training=TrainingConfig(**raw.get("training", {})),
        runtime=RuntimeConfig(**raw.get("runtime", {})),
    )

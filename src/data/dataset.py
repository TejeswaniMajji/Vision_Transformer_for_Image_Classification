from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from datasets import Dataset, DatasetDict, load_dataset
from PIL import Image

from src.config import DataConfig
from src.data.transforms import build_transforms


@dataclass
class DatasetBundle:
    train: Dataset
    validation: Dataset
    test: Dataset
    id2label: dict[int, str]
    label2id: dict[str, int]


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def _apply_limits(split: Dataset, max_samples: int | None) -> Dataset:
    if max_samples is None:
        return split
    return split.select(range(min(max_samples, len(split))))


def build_cifar100_bundle(data_config: DataConfig, model_name: str) -> DatasetBundle:
    dataset: DatasetDict = load_dataset(data_config.dataset_name)
    train_val = dataset[data_config.train_split].train_test_split(
        test_size=data_config.validation_size,
        seed=42,
    )
    train_ds = _apply_limits(train_val["train"], data_config.max_train_samples)
    val_ds = _apply_limits(train_val["test"], data_config.max_val_samples)
    test_ds = _apply_limits(dataset[data_config.test_split], data_config.max_test_samples)

    labels = dataset[data_config.train_split].features["fine_label"].names
    id2label = {idx: name for idx, name in enumerate(labels)}
    label2id = {name: idx for idx, name in id2label.items()}

    train_transform, eval_transform = build_transforms(model_name, data_config.image_size)

    def train_preprocess(batch: dict[str, Any]) -> dict[str, Any]:
        images = [_to_rgb(img) for img in batch["img"]]
        batch["pixel_values"] = [train_transform(img) for img in images]
        batch["labels"] = batch["fine_label"]
        return batch

    def eval_preprocess(batch: dict[str, Any]) -> dict[str, Any]:
        images = [_to_rgb(img) for img in batch["img"]]
        batch["pixel_values"] = [eval_transform(img) for img in images]
        batch["labels"] = batch["fine_label"]
        return batch

    train_ds.set_transform(train_preprocess)
    val_ds.set_transform(eval_preprocess)
    test_ds.set_transform(eval_preprocess)

    return DatasetBundle(
        train=train_ds,
        validation=val_ds,
        test=test_ds,
        id2label=id2label,
        label2id=label2id,
    )


def collate_fn(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    pixel_values = torch.stack([sample["pixel_values"] for sample in samples])
    labels = torch.tensor([sample["labels"] for sample in samples], dtype=torch.long)
    return {"pixel_values": pixel_values, "labels": labels}

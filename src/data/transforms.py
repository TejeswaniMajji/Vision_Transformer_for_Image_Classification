from __future__ import annotations

from torchvision import transforms
from transformers import AutoImageProcessor


def build_transforms(pretrained_name: str, image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    processor = AutoImageProcessor.from_pretrained(pretrained_name)
    mean = processor.image_mean
    std = processor.image_std

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform

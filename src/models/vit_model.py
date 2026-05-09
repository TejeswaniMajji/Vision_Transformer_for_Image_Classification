from __future__ import annotations

from transformers import ViTForImageClassification


def build_vit_model(
    pretrained_name: str,
    num_labels: int,
    id2label: dict[int, str],
    label2id: dict[str, int],
    ignore_mismatched_sizes: bool = True,
) -> ViTForImageClassification:
    return ViTForImageClassification.from_pretrained(
        pretrained_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=ignore_mismatched_sizes,
    )

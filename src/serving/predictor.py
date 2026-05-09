from __future__ import annotations

from io import BytesIO
from pathlib import Path

import torch
from PIL import Image


class ViTPredictor:
    def __init__(self, model_path: str | Path, device: str = "auto") -> None:
        from transformers import AutoImageProcessor, ViTForImageClassification

        self.model_path = str(model_path)
        self.device = self._resolve_device(device)
        self.processor = AutoImageProcessor.from_pretrained(self.model_path)
        self.model = ViTForImageClassification.from_pretrained(self.model_path).to(self.device)
        self.model.eval()

    @classmethod
    def from_pretrained_hub_cifar100(cls, hub_model_id: str, device: str = "auto") -> ViTPredictor:
        """Load pretrained ViT backbone + new 100-way head (random weights on head until fine-tuned)."""
        from transformers import AutoImageProcessor, ViTForImageClassification

        from src.data.cifar100_labels import id2label as cifar_id2label
        from src.data.cifar100_labels import label2id as cifar_label2id

        obj = cls.__new__(cls)
        obj.model_path = hub_model_id
        obj.device = cls._resolve_device(device)
        obj.processor = AutoImageProcessor.from_pretrained(hub_model_id)
        i2l, l2i = cifar_id2label(), cifar_label2id()
        obj.model = ViTForImageClassification.from_pretrained(
            hub_model_id,
            num_labels=100,
            id2label=i2l,
            label2id=l2i,
            ignore_mismatched_sizes=True,
        ).to(obj.device)
        obj.model.eval()
        return obj

    def predict(self, image_bytes: bytes, top_k: int = 5) -> list[dict[str, float | str]]:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            scores, indices = torch.topk(probs, k=top_k, dim=-1)

        raw_labels = self.model.config.id2label
        out = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            label = raw_labels.get(idx, raw_labels.get(str(idx), str(idx)))
            out.append({"label": label, "score": float(score)})
        return out

    def metadata(self) -> dict[str, object]:
        return {
            "model_name": self.model.config.name_or_path,
            "num_labels": self.model.config.num_labels,
            "labels": self.model.config.id2label,
        }

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

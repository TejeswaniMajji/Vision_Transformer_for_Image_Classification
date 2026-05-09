from __future__ import annotations

import torch.nn as nn
from torchvision.models import resnet18


def build_baseline_model(num_labels: int, pretrained: bool = False) -> nn.Module:
    model = resnet18(weights="DEFAULT" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_labels)
    return model

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.config import load_app_config
from src.data.dataset import build_cifar100_bundle, collate_fn
from src.models.baseline import build_baseline_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet18 baseline on CIFAR-100")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=str, default="artifacts/models/baseline-resnet18")
    return parser.parse_args()


def run_epoch(model: torch.nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: str) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad()
        logits = model(pixel_values)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    for batch in loader:
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        logits = model(pixel_values)
        preds = torch.argmax(logits, dim=-1)
        total += labels.size(0)
        correct += int((preds == labels).sum().item())
    return {"top1_accuracy": correct / max(total, 1)}


def main() -> None:
    args = parse_args()
    app_cfg = load_app_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with Path(args.model_config).open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)["model"]

    bundle = build_cifar100_bundle(app_cfg.data, model_cfg["pretrained_name"])
    train_loader = DataLoader(
        bundle.train,
        batch_size=app_cfg.training.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        bundle.test,
        batch_size=app_cfg.training.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model = build_baseline_model(num_labels=app_cfg.runtime.num_labels, pretrained=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(model, train_loader, optimizer, device)
        print(f"Epoch {epoch}/{args.epochs} - train_loss={loss:.4f}")

    metrics = evaluate(model, test_loader, device)
    print(f"Baseline test top1_accuracy={metrics['top1_accuracy']:.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

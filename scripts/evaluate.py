from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import yaml
from transformers import ViTForImageClassification

from src.config import load_app_config
from src.data.dataset import build_cifar100_bundle
from src.eval.error_analysis import save_confusion_matrix
from src.eval.evaluate import evaluate_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ViT model on CIFAR-100")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml")
    parser.add_argument("--model-path", type=str, default="artifacts/models/vit-cifar100")
    parser.add_argument("--out-dir", type=str, default="reports")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app_config = load_app_config(args.config)

    with Path(args.model_config).open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)["model"]

    bundle = build_cifar100_bundle(app_config.data, model_cfg["pretrained_name"])
    model = ViTForImageClassification.from_pretrained(args.model_path)
    results = evaluate_model(model=model, bundle=bundle, id2label=bundle.id2label)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results["metrics"], f, indent=2)

    with (out_dir / "classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(results["classification_report"], f, indent=2)

    with (out_dir / "hard_failures.json").open("w", encoding="utf-8") as f:
        json.dump(results["hard_failures"], f, indent=2)

    save_confusion_matrix(
        y_true=results["labels"],
        y_pred=results["predictions"],
        labels=list(sorted(bundle.id2label.keys())),
        output_path=out_dir / "confusion_matrix.png",
    )


if __name__ == "__main__":
    main()

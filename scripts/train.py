from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import yaml

from src.config import load_app_config
from src.data.dataset import build_cifar100_bundle
from src.data.validate import compute_split_stats, export_data_metadata
from src.models.vit_model import build_vit_model
from src.train.trainer import train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ViT on CIFAR-100")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml")
    parser.add_argument("--metadata-out", type=str, default="artifacts/data/metadata.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app_config = load_app_config(args.config)

    with Path(args.model_config).open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)["model"]

    bundle = build_cifar100_bundle(app_config.data, model_cfg["pretrained_name"])
    model = build_vit_model(
        pretrained_name=model_cfg["pretrained_name"],
        num_labels=model_cfg["num_labels"],
        id2label=bundle.id2label,
        label2id=bundle.label2id,
        ignore_mismatched_sizes=bool(model_cfg.get("ignore_mismatched_sizes", True)),
    )

    export_data_metadata(
        output_path=args.metadata_out,
        train_stats=compute_split_stats(bundle.train.with_format(None)),
        val_stats=compute_split_stats(bundle.validation.with_format(None)),
        test_stats=compute_split_stats(bundle.test.with_format(None)),
        id2label=bundle.id2label,
        config_obj=app_config,
    )

    train_and_evaluate(
        config=app_config,
        bundle=bundle,
        model=model,
        extra_params={
            "model_name": model_cfg["pretrained_name"],
            "num_labels": model_cfg["num_labels"],
            "dataset": app_config.data.dataset_name,
        },
    )


if __name__ == "__main__":
    main()

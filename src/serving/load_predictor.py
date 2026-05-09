from __future__ import annotations

import logging
import os
from pathlib import Path

from src.serving.predictor import ViTPredictor

logger = logging.getLogger(__name__)


def _has_weights(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if list(directory.glob("*.safetensors")) or list(directory.glob("pytorch_model.bin")):
        return True
    return (directory / "model.safetensors.index.json").exists()


def _resolve_checkpoint(root: Path) -> Path | None:
    """Prefer latest checkpoint-* subdirectory if root has no shard files."""
    if _has_weights(root):
        return root
    checkpoints: list[Path] = []
    for p in root.glob("checkpoint-*"):
        suffix = p.name.replace("checkpoint-", "")
        if suffix.isdigit():
            checkpoints.append((int(suffix), p))
    for _, ckpt in sorted(checkpoints, key=lambda x: x[0], reverse=True):
        if _has_weights(ckpt):
            return ckpt
    return None


def load_predictor(device: str | None = None) -> tuple[ViTPredictor | None, str | None, str | None]:
    """
    Load ViT for inference.

    Returns (predictor, source, message) where source is 'local', 'hub_fallback', or None,
    and message is an optional user-facing note (e.g. hub fallback disclaimer).
    """
    device = device or os.getenv("DEVICE", "auto")
    raw_path = os.getenv("MODEL_PATH", "artifacts/models/vit-cifar100")
    root = Path(raw_path)
    skip_hub = os.getenv("SKIP_HUB_FALLBACK", "").lower() in ("1", "true", "yes")

    if root.exists():
        resolved = _resolve_checkpoint(root)
        if resolved is not None:
            try:
                pred = ViTPredictor(resolved, device=device)
                return pred, "local", None
            except Exception:
                logger.exception("Failed loading local model from %s", resolved)
        else:
            logger.warning("No weight files under %s (expected *.safetensors or pytorch_model.bin).", root)
    else:
        logger.warning("MODEL_PATH does not exist: %s", root)

    if skip_hub:
        msg = (
            "No usable local weights and SKIP_HUB_FALLBACK is set. "
            "Unset it locally or train and save under MODEL_PATH."
        )
        logger.warning(msg)
        return None, None, msg

    hub = os.getenv("HF_FALLBACK_MODEL", "google/vit-base-patch16-224-in21k")
    try:
        pred = ViTPredictor.from_pretrained_hub_cifar100(hub, device=device)
        if "cifar100" in hub.lower():
            msg = (
                f"Using Hugging Face fallback model `{hub}` (CIFAR-100 checkpoint). "
                "Use your own trained local checkpoint in MODEL_PATH for final portfolio accuracy."
            )
        else:
            msg = (
                f"Using Hugging Face fallback model `{hub}` with a CIFAR-100 head attached. "
                "For strongest accuracy, train with `scripts/train.py` and point MODEL_PATH to local saved weights."
            )
        return pred, "hub_fallback", msg
    except Exception:
        logger.exception("Hub fallback failed for %s", hub)
        return None, None, "Could not load local checkpoint or Hugging Face fallback model."

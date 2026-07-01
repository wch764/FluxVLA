from __future__ import annotations

from pathlib import Path
from typing import Any

from arm_train.data.annotations import load_annotations, resolve_annotation_path
from arm_train.data.dataset import DatasetConfig, VideoRewardDataset, collate_reward_batch
from arm_train.data.manifest import load_manifest
from arm_train.data.splits import split_samples
from arm_train.models.reward_model import build_model_from_config
from arm_train.train.metrics import (
    accuracy_from_confusion,
    binary_accuracy,
    interval_confusion_matrix,
    per_class_accuracy,
    success_confusion_matrix,
)
from arm_train.utils.config import normalize_config
from arm_train.utils.imports import require_package
from arm_train.utils.io import write_json

torch = require_package("torch", package_name="torch", purpose="evaluation")


def evaluate_checkpoint(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    *,
    split_name: str = "val",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    config = normalize_config(config)
    device = _resolve_device(config.get("train", {}).get("device", "cuda"))
    dataset_root = Path(config["data"]["root"])
    annotation_path = resolve_annotation_path(dataset_root, config["data"].get("annotation_path"))
    samples = load_annotations(
        annotation_path,
        include_uncertain=bool(config["data"].get("include_uncertain", False)),
    )
    split = split_samples(
        samples,
        val_fraction=float(config["train"].get("val_fraction", 0.2)),
        seed=int(config["train"].get("seed", 0)),
        debug_overfit=bool(config["train"].get("debug_overfit", False)),
        allow_empty_val=True,
    )
    selected = split.val if split_name == "val" else split.train if split_name == "train" else samples
    if split_name == "val" and not selected:
        selected = split.train
        split_name = "train_fallback_no_val"

    manifest = load_manifest(config["data"]["manifest_path"])
    dataset = VideoRewardDataset(
        selected,
        manifest,
        DatasetConfig(
            dataset_root=dataset_root,
            logical_cameras=list(config["data"]["logical_cameras"]),
            image_size=int(config["data"]["image_size"]),
            default_task=str(config["data"].get("default_task", "")),
        ),
    )
    loader = _make_loader(dataset, config)
    model = build_model_from_config(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    interval_predictions: list[list[int]] = []
    interval_targets: list[list[int]] = []
    success_logits: list[float] = []
    success_targets: list[float] = []
    success_masks: list[bool] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            outputs = model(images, batch["task_text"])
            interval_predictions.extend(
                outputs["interval_logits"].argmax(dim=-1).cpu().tolist()
            )
            interval_targets.extend(batch["interval_targets"].cpu().tolist())
            success_logits.extend(outputs["success_logits"].cpu().tolist())
            success_targets.extend(batch["success_label"].cpu().tolist())
            success_masks.extend(batch["success_mask"].cpu().tolist())

    interval_matrix = interval_confusion_matrix(interval_predictions, interval_targets)
    success_matrix = success_confusion_matrix(
        success_logits,
        success_targets,
        success_masks,
    )
    metrics = {
        "split": split_name,
        "num_samples": len(selected),
        "interval_confusion_matrix": interval_matrix,
        "interval_accuracy": accuracy_from_confusion(interval_matrix),
        "interval_per_class_accuracy": per_class_accuracy(interval_matrix),
        "success_confusion_matrix": success_matrix,
        "success_accuracy": binary_accuracy(success_matrix),
    }
    if output_path is not None:
        write_json(output_path, metrics)
    return metrics


def _make_loader(dataset: VideoRewardDataset, config: dict[str, Any]):
    DataLoader = require_package(
        "torch.utils.data",
        package_name="torch",
        purpose="evaluation dataloading",
    ).DataLoader
    train_cfg = config.get("train", {})
    return DataLoader(
        dataset,
        batch_size=int(train_cfg.get("eval_batch_size", train_cfg.get("batch_size", 4))),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=collate_reward_batch,
    )


def _resolve_device(requested: str):
    if str(requested) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(requested).startswith("cuda") and not torch.cuda.is_available():
        print(f"Requested device {requested!r} but CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(requested)

from __future__ import annotations

import contextlib
import itertools
import math
from pathlib import Path
from typing import Any

from arm_train.data.annotations import load_annotations, resolve_annotation_path
from arm_train.data.dataset import DatasetConfig, VideoRewardDataset, collate_reward_batch
from arm_train.data.manifest import load_manifest
from arm_train.data.splits import split_samples
from arm_train.models.reward_model import build_model_from_config
from arm_train.train.evaluate import evaluate_checkpoint
from arm_train.train.losses import compute_reward_loss
from arm_train.train.metrics import (
    binary_accuracy,
    interval_confusion_matrix,
    success_confusion_matrix,
)
from arm_train.utils.config import dump_yaml, normalize_config
from arm_train.utils.imports import require_package
from arm_train.utils.io import write_jsonl

torch = require_package("torch", package_name="torch", purpose="training")


def train(config: dict[str, Any]) -> dict[str, Any]:
    config = normalize_config(config)
    train_cfg = config.setdefault("train", {})
    work_dir = Path(train_cfg.get("work_dir", "arm_train/work_dirs/debug"))
    checkpoints_dir = work_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(config, work_dir / "config_resolved.yaml")

    seed = int(train_cfg.get("seed", 0))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = _resolve_device(train_cfg.get("device", "cuda"))

    train_dataset, val_dataset, split_policy, warnings = _build_datasets(config)
    for warning in warnings:
        print(warning)
    if len(val_dataset) == 0:
        print("Validation split is empty; continuing because config allows debug/no-val runs.")
    if bool(train_cfg.get("debug_overfit", False)):
        _write_debug_sample_grid(train_dataset, work_dir)

    train_loader = _make_loader(train_dataset, config, shuffle=True)
    val_loader = _make_loader(val_dataset, config, shuffle=False) if len(val_dataset) else None
    if val_loader is None:
        print("No validation split; best_val.pt will not be saved.")
    model = build_model_from_config(config).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    max_steps_value = train_cfg.get("max_steps", 1000)
    if max_steps_value is None:
        max_steps = max(1, int(train_cfg.get("epochs", 1)) * len(train_loader))
    else:
        max_steps = int(max_steps_value)
    scheduler = _build_scheduler(
        optimizer,
        max_steps=max_steps,
        warmup_steps=int(train_cfg.get("warmup_steps", 50)),
    )
    precision = str(train_cfg.get("precision", "fp32"))
    scaler = torch.cuda.amp.GradScaler(enabled=precision == "fp16" and device.type == "cuda")
    metrics_path = work_dir / "metrics.jsonl"
    resume_path = train_cfg.get("resume")
    start_step = 0
    if resume_path:
        start_step = _load_checkpoint(Path(resume_path), model, optimizer, scheduler, device)
        print(f"resumed_from={resume_path} step={start_step}")
    if metrics_path.exists() and not resume_path:
        metrics_path.unlink()

    model.train()
    best_val_loss: float | None = None
    metrics_buffer: list[dict[str, Any]] = []
    loader_iter = itertools.cycle(train_loader)
    for step in range(start_step + 1, max_steps + 1):
        batch = next(loader_iter)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, precision):
            outputs = model(batch["images"].to(device), batch["task_text"])
            losses = compute_reward_loss(
                outputs["interval_logits"],
                outputs["success_logits"],
                batch["interval_targets"].to(device),
                batch["success_label"].to(device),
                batch["success_mask"].to(device),
                interval_weight=float(train_cfg.get("interval_weight", 1.0)),
                success_weight=float(train_cfg.get("success_weight", 1.0)),
                focal_alpha=float(train_cfg.get("focal_alpha", 0.25)),
                focal_gamma=float(train_cfg.get("focal_gamma", 2.0)),
            )
        if not torch.isfinite(losses.total):
            raise RuntimeError(f"NaN/Inf loss detected at step {step}")
        if scaler.is_enabled():
            scaler.scale(losses.total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(train_cfg.get("grad_clip_norm", 1.0)),
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.total.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(train_cfg.get("grad_clip_norm", 1.0)),
            )
            optimizer.step()
        scheduler.step()

        loss_total = float(losses.total.detach().cpu())
        loss_interval = float(losses.interval.detach().cpu())
        loss_success = float(losses.success.detach().cpu())
        row = {
            "step": step,
            "epoch": int((step - 1) // max(1, len(train_loader))),
            "split_policy": split_policy,
            "loss_total": loss_total,
            "loss_interval": loss_interval,
            "loss_success": loss_success,
            "train_loss": loss_total,
            "train_interval_loss": loss_interval,
            "train_success_loss": loss_success,
            "val_loss": None,
            "val_interval_acc": None,
            "val_success_acc": None,
            "lr": float(scheduler.get_last_lr()[0]),
        }
        if bool(train_cfg.get("debug_overfit", False)) or step % int(train_cfg.get("log_interval", 20)) == 0:
            print(
                "step={step} loss={loss_total:.6f} interval={loss_interval:.6f} "
                "success={loss_success:.6f} lr={lr:.6g}".format(**row)
            )
        if step % int(train_cfg.get("save_interval", 100)) == 0 or step == max_steps:
            _save_checkpoint(
                checkpoints_dir / "latest.pt",
                model,
                optimizer,
                scheduler,
                config,
                step,
            )
        if val_loader is not None and step % int(train_cfg.get("val_interval", 100)) == 0:
            val_metrics = _validation_metrics(model, val_loader, device, config)
            val_loss = float(val_metrics["val_loss"])
            row.update(val_metrics)
            if best_val_loss is None or val_loss < best_val_loss:
                best_val_loss = val_loss
                _save_checkpoint(
                    checkpoints_dir / "best_val.pt",
                    model,
                    optimizer,
                    scheduler,
                    config,
                    step,
                )
        metrics_buffer.append(row)
        if len(metrics_buffer) >= 10 or step == max_steps:
            write_jsonl(metrics_path, _append_existing(metrics_path, metrics_buffer))
            metrics_buffer.clear()

    latest_path = checkpoints_dir / "latest.pt"
    result = {
        "work_dir": str(work_dir),
        "latest_checkpoint": str(latest_path),
        "best_val_checkpoint": str(checkpoints_dir / "best_val.pt") if best_val_loss is not None else None,
    }
    if val_loader is not None:
        result["eval_metrics"] = evaluate_checkpoint(
            config,
            latest_path,
            split_name="val",
            output_path=work_dir / "eval_metrics.json",
        )
    if bool(train_cfg.get("debug_overfit", False)):
        _write_debug_predictions(model, train_dataset, device, work_dir, config)
    return result


def _build_datasets(config: dict[str, Any]) -> tuple[VideoRewardDataset, VideoRewardDataset, str, list[str]]:
    data_cfg = config["data"]
    train_cfg = config["train"]
    root = Path(data_cfg["root"])
    annotation_path = resolve_annotation_path(root, data_cfg.get("annotation_path"))
    samples = load_annotations(
        annotation_path,
        include_uncertain=bool(data_cfg.get("include_uncertain", False)),
    )
    split = split_samples(
        samples,
        val_fraction=float(train_cfg.get("val_fraction", 0.2)),
        seed=int(train_cfg.get("seed", 0)),
        debug_overfit=bool(train_cfg.get("debug_overfit", False)),
        allow_empty_val=bool(train_cfg.get("allow_empty_val", False)),
    )
    manifest = load_manifest(data_cfg["manifest_path"])
    dataset_config = DatasetConfig(
        dataset_root=root,
        logical_cameras=list(data_cfg["logical_cameras"]),
        image_size=int(data_cfg.get("image_size", 224)),
        default_task=str(data_cfg.get("default_task", "")),
    )
    return (
        VideoRewardDataset(split.train, manifest, dataset_config),
        VideoRewardDataset(split.val, manifest, dataset_config) if split.val else VideoRewardDataset([], manifest, dataset_config),
        split.policy,
        split.warnings,
    )


def _make_loader(dataset: VideoRewardDataset, config: dict[str, Any], *, shuffle: bool):
    DataLoader = require_package(
        "torch.utils.data",
        package_name="torch",
        purpose="training dataloading",
    ).DataLoader
    train_cfg = config.get("train", {})
    return DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 4)),
        shuffle=shuffle,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=collate_reward_batch,
        drop_last=False,
    )


def _resolve_device(requested: str):
    if str(requested) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(requested).startswith("cuda") and not torch.cuda.is_available():
        print(f"Requested device {requested!r} but CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _build_scheduler(optimizer, *, max_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-8, step / float(warmup_steps))
        progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _autocast(device, precision: str):
    if precision == "fp32":
        return contextlib.nullcontext()
    if precision == "fp16" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if precision == "bf16":
        if device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cpu":
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    print(f"Precision {precision!r} unsupported on device {device}; using fp32.")
    return contextlib.nullcontext()


def _validation_metrics(model, loader, device, config: dict[str, Any]) -> dict[str, float | None]:
    model.eval()
    total = 0.0
    count = 0
    interval_predictions: list[list[int]] = []
    interval_targets: list[list[int]] = []
    success_logits: list[float] = []
    success_targets: list[float] = []
    success_masks: list[bool] = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(batch["images"].to(device), batch["task_text"])
            losses = compute_reward_loss(
                outputs["interval_logits"],
                outputs["success_logits"],
                batch["interval_targets"].to(device),
                batch["success_label"].to(device),
                batch["success_mask"].to(device),
                interval_weight=float(config["train"].get("interval_weight", 1.0)),
                success_weight=float(config["train"].get("success_weight", 1.0)),
                focal_alpha=float(config["train"].get("focal_alpha", 0.25)),
                focal_gamma=float(config["train"].get("focal_gamma", 2.0)),
            )
            batch_size = int(batch["images"].shape[0])
            total += float(losses.total.detach().cpu()) * batch_size
            count += batch_size
            interval_predictions.extend(
                outputs["interval_logits"].argmax(dim=-1).cpu().tolist()
            )
            interval_targets.extend(batch["interval_targets"].cpu().tolist())
            success_logits.extend(outputs["success_logits"].cpu().tolist())
            success_targets.extend(batch["success_label"].cpu().tolist())
            success_masks.extend(batch["success_mask"].cpu().tolist())
    model.train()
    interval_matrix = interval_confusion_matrix(interval_predictions, interval_targets)
    success_matrix = success_confusion_matrix(success_logits, success_targets, success_masks)
    return {
        "val_loss": total / max(1, count),
        "val_interval_acc": _accuracy(interval_matrix),
        "val_success_acc": binary_accuracy(success_matrix),
    }


def _save_checkpoint(path: Path, model, optimizer, scheduler, config: dict[str, Any], step: int) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": config,
            "step": step,
        },
        path,
    )


def _load_checkpoint(path: Path, model, optimizer, scheduler, device) -> int:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    else:
        print(f"Checkpoint {path} has no optimizer state; resumed model weights only.")
    if "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    else:
        print(f"Checkpoint {path} has no scheduler state; scheduler starts fresh.")
    return int(checkpoint.get("step", 0))


def _accuracy(matrix: list[list[int]]) -> float:
    total = sum(sum(row) for row in matrix)
    if total == 0:
        return 0.0
    correct = sum(matrix[index][index] for index in range(min(len(matrix), len(matrix[0]))))
    return correct / total


def _write_debug_sample_grid(dataset: VideoRewardDataset, work_dir: Path) -> None:
    from arm_train.utils.visualization import write_sample_grid

    write_sample_grid(
        work_dir / "sample_grid.png",
        dataset.samples,
        dataset.manifest,
        dataset.config,
        max_samples=min(8, len(dataset.samples)),
    )


def _write_debug_predictions(
    model,
    dataset: VideoRewardDataset,
    device,
    work_dir: Path,
    config: dict[str, Any],
) -> None:
    from arm_train.utils.io import write_jsonl
    from arm_train.utils.visualization import prediction_record, write_prediction_image

    max_samples = int(config.get("train", {}).get("debug_visualization_samples", 8))
    output_dir = work_dir / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    records = []
    with torch.no_grad():
        for index, sample in enumerate(dataset.samples[:max_samples]):
            batch = collate_reward_batch([dataset[index]])
            outputs = model(batch["images"].to(device), batch["task_text"])
            interval_predictions = outputs["interval_logits"].argmax(dim=-1)[0].cpu().tolist()
            success_logit = float(outputs["success_logits"][0].detach().cpu())
            records.append(
                prediction_record(sample, interval_predictions, success_logit)
            )
            write_prediction_image(
                output_dir / f"{sample.sample_id}.png",
                sample,
                dataset.manifest,
                dataset.config,
                interval_predictions=interval_predictions,
                success_logit=success_logit,
            )
    write_jsonl(output_dir / "predictions.jsonl", records)
    model.train()


def _append_existing(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.exists():
        return rows
    import json

    existing = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return existing + rows

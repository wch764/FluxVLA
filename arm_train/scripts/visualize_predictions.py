from __future__ import annotations

import argparse
from pathlib import Path

try:
    from _bootstrap import bootstrap
except ModuleNotFoundError:
    from arm_train.scripts._bootstrap import bootstrap

bootstrap()

from arm_train.data.annotations import load_annotations, resolve_annotation_path  # noqa: E402
from arm_train.data.dataset import (  # noqa: E402
    DatasetConfig,
    VideoRewardDataset,
    collate_reward_batch,
)
from arm_train.data.manifest import load_manifest  # noqa: E402
from arm_train.data.splits import split_samples  # noqa: E402
from arm_train.utils.config import (  # noqa: E402
    apply_dataset_root_override,
    load_yaml,
    normalize_config,
    set_by_path,
)
from arm_train.utils.imports import require_package  # noqa: E402
from arm_train.utils.io import write_jsonl  # noqa: E402
from arm_train.utils.visualization import (  # noqa: E402
    prediction_record,
    write_prediction_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write ARM prediction visualizations.")
    parser.add_argument("--config", default="arm_train/configs/debug.yaml")
    parser.add_argument("--checkpoint", "--ckpt", dest="checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["val", "train", "all"])
    parser.add_argument("--max-samples", "--num-samples", dest="max_samples", type=int, default=20)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--annotation-path", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        torch = require_package("torch", package_name="torch", purpose="prediction visualization")
        DataLoader = require_package(
            "torch.utils.data",
            package_name="torch",
            purpose="prediction visualization",
        ).DataLoader
    except RuntimeError as exc:
        _exit_if_missing_dependency(exc)
        raise
    config = normalize_config(load_yaml(args.config))
    if args.dataset_root:
        apply_dataset_root_override(
            config,
            args.dataset_root,
            annotation_path=args.annotation_path,
        )
    elif args.annotation_path:
        set_by_path(config, "data.annotation_path", args.annotation_path)
    if args.manifest_path:
        set_by_path(config, "data.manifest_path", args.manifest_path)
    if args.device:
        set_by_path(config, "train.device", args.device)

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
    selected = split.val if args.split == "val" else split.train if args.split == "train" else samples
    if args.split == "val" and not selected:
        selected = split.train
        print("Validation split is empty; visualizing train fallback.")
    selected = selected[: args.max_samples]

    manifest = load_manifest(config["data"]["manifest_path"])
    dataset_config = DatasetConfig(
        dataset_root=dataset_root,
        logical_cameras=list(config["data"]["logical_cameras"]),
        image_size=int(config["data"]["image_size"]),
        default_task=str(config["data"].get("default_task", "")),
    )
    dataset = VideoRewardDataset(selected, manifest, dataset_config)
    loader = DataLoader(
        dataset,
        batch_size=int(config["train"].get("eval_batch_size", config["train"].get("batch_size", 4))),
        shuffle=False,
        num_workers=int(config["train"].get("num_workers", 0)),
        collate_fn=collate_reward_batch,
    )
    requested_device = config["train"].get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested_device)
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print(f"Requested device {device!r} but CUDA is unavailable; using CPU.")
        device = torch.device("cpu")
    try:
        from arm_train.models.reward_model import build_model_from_config
    except RuntimeError as exc:
        _exit_if_missing_dependency(exc)
        raise

    model = build_model_from_config(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    output_dir = Path(args.output_dir or Path(config["train"]["work_dir"]) / "visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    offset = 0
    with torch.no_grad():
        for batch in loader:
            outputs = model(batch["images"].to(device), batch["task_text"])
            interval_preds = outputs["interval_logits"].argmax(dim=-1).cpu().tolist()
            success_logits = outputs["success_logits"].cpu().tolist()
            for local_index, sample_id in enumerate(batch["sample_id"]):
                sample = selected[offset + local_index]
                records.append(
                    prediction_record(
                        sample,
                        interval_preds[local_index],
                        success_logits[local_index],
                    )
                )
                write_prediction_image(
                    output_dir / f"{sample_id}.png",
                    sample,
                    manifest,
                    dataset_config,
                    interval_predictions=interval_preds[local_index],
                    success_logit=success_logits[local_index],
                )
            offset += len(batch["sample_id"])
    write_jsonl(output_dir / "predictions.jsonl", records)
    print(f"wrote_visualizations={output_dir}")


def _exit_if_missing_dependency(exc: RuntimeError) -> None:
    if str(exc).startswith("Missing dependency"):
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()

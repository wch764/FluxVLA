from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

try:
    from _bootstrap import bootstrap
except ModuleNotFoundError:
    from arm_train.scripts._bootstrap import bootstrap

bootstrap()

from arm_train.data.annotations import load_annotations, resolve_annotation_path  # noqa: E402
from arm_train.data.dataset import DatasetConfig  # noqa: E402
from arm_train.data.manifest import count_videos_by_camera, load_manifest  # noqa: E402
from arm_train.data.splits import split_samples  # noqa: E402
from arm_train.utils.config import (  # noqa: E402
    apply_dataset_root_override,
    load_yaml,
    normalize_config,
    set_by_path,
)
from arm_train.utils.io import write_json  # noqa: E402
from arm_train.utils.visualization import write_sample_grid  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate ARM video-only dataset.")
    parser.add_argument("--config", default="arm_train/configs/debug.yaml")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--annotation-path", default=None)
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--max-samples", "--num-samples", dest="max_samples", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    if args.work_dir:
        set_by_path(config, "train.work_dir", args.work_dir)

    dataset_root = Path(config["data"]["root"])
    manifest = load_manifest(config["data"]["manifest_path"])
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
    for warning in split.warnings:
        print(warning)

    interval_counts = Counter()
    success_counts = Counter()
    episodes = set()
    for sample in samples:
        episodes.add(sample.episode_index)
        interval_counts.update(sample.interval_targets)
        success_counts.update([_success_distribution_key(sample)])
    stats = {
        "annotation_path": str(annotation_path),
        "manifest_path": str(config["data"]["manifest_path"]),
        "num_labeled_samples": len(samples),
        "num_annotated_episodes": len(episodes),
        "split_policy": split.policy,
        "num_train_samples": len(split.train),
        "num_val_samples": len(split.val),
        "interval_target_distribution": dict(sorted(interval_counts.items())),
        "success_label_distribution": dict(success_counts),
        "camera_video_counts": count_videos_by_camera(dataset_root),
        "manifest_episode_count": len(manifest),
    }
    work_dir = Path(config["train"].get("work_dir", "arm_train/work_dirs/debug"))
    work_dir.mkdir(parents=True, exist_ok=True)
    write_json(work_dir / "dataset_stats.json", stats)
    print(f"episodes={stats['num_annotated_episodes']} samples={len(samples)}")
    print(f"split={split.policy} train={len(split.train)} val={len(split.val)}")
    print(f"interval_target_distribution={stats['interval_target_distribution']}")
    print(f"success_label_distribution={stats['success_label_distribution']}")
    print(f"camera_video_counts={stats['camera_video_counts']}")
    print(f"wrote={work_dir / 'dataset_stats.json'}")

    if args.max_samples > 0:
        grid_path = work_dir / "sample_grid.png"
        try:
            write_sample_grid(
                grid_path,
                samples,
                manifest,
                DatasetConfig(
                    dataset_root=dataset_root,
                    logical_cameras=list(config["data"]["logical_cameras"]),
                    image_size=int(config["data"]["image_size"]),
                    default_task=str(config["data"].get("default_task", "")),
                ),
                max_samples=args.max_samples,
            )
        except RuntimeError as exc:
            _exit_if_missing_dependency(exc)
            raise
        print(f"wrote={grid_path}")

def _success_distribution_key(sample) -> str:
    if not sample.success_mask:
        return "null"
    return str(int(sample.success_label))


def _exit_if_missing_dependency(exc: RuntimeError) -> None:
    if str(exc).startswith("Missing dependency"):
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()

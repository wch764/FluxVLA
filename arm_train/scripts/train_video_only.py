from __future__ import annotations

import argparse
from pathlib import Path

try:
    from _bootstrap import bootstrap
except ModuleNotFoundError:
    from arm_train.scripts._bootstrap import bootstrap

bootstrap()

from arm_train.data.manifest import build_manifest_entries, write_manifest  # noqa: E402
from arm_train.scripts.build_manifest import _load_camera_map  # noqa: E402
from arm_train.utils.config import (  # noqa: E402
    apply_dataset_root_override,
    load_yaml,
    normalize_config,
    set_by_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ARM video-only reward model.")
    parser.add_argument("--config", default="arm_train/configs/debug.yaml")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--annotation-path", default=None)
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--clip-model-path", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--debug-overfit", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--debug-random-init", action="store_true")
    parser.add_argument("--build-manifest-if-missing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = normalize_config(load_yaml(args.config))
    _apply_common_overrides(config, args)
    manifest_path = Path(config["data"]["manifest_path"])
    if args.build_manifest_if_missing and not manifest_path.exists():
        camera_map = _load_camera_map(Path(config["data"]["camera_map_path"]))
        entries = build_manifest_entries(
            Path(config["data"]["root"]),
            camera_map,
            fallback_fps=args.fps,
            task_default=config["data"].get("default_task"),
        )
        write_manifest(manifest_path, entries)
        print(f"built_manifest={manifest_path} entries={len(entries)}")
    try:
        from arm_train.train.trainer import train
    except RuntimeError as exc:
        _exit_if_missing_dependency(exc)
        raise

    result = train(config)
    for key, value in result.items():
        print(f"{key}={value}")


def _apply_common_overrides(config: dict, args: argparse.Namespace) -> None:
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
    if args.clip_model_path:
        set_by_path(config, "model.clip_model_path", args.clip_model_path)
    if args.max_steps is not None:
        set_by_path(config, "train.max_steps", args.max_steps)
    if args.batch_size is not None:
        set_by_path(config, "train.batch_size", args.batch_size)
    if args.num_workers is not None:
        set_by_path(config, "train.num_workers", args.num_workers)
    if args.debug_overfit:
        set_by_path(config, "train.debug_overfit", True)
        set_by_path(config, "train.allow_empty_val", True)
    if args.device:
        set_by_path(config, "train.device", args.device)
    if args.resume:
        set_by_path(config, "train.resume", args.resume)
    if args.debug_random_init:
        set_by_path(config, "model.debug_random_init", True)


def _exit_if_missing_dependency(exc: RuntimeError) -> None:
    if str(exc).startswith("Missing dependency"):
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from _bootstrap import bootstrap
except ModuleNotFoundError:
    from arm_train.scripts._bootstrap import bootstrap

bootstrap()

from arm_train.data.manifest import (  # noqa: E402
    build_manifest_entries,
    count_videos_by_camera,
    write_manifest,
)
from arm_train.utils.config import get_by_path, load_yaml, normalize_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ARM video manifest JSONL.")
    parser.add_argument("--config", default="arm_train/configs/debug.yaml")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--camera-map", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--task-default", default=None)
    parser.add_argument("--fps", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = normalize_config(load_yaml(args.config)) if args.config else {}
    dataset_root = Path(args.dataset_root or get_by_path(config, "data.root"))
    camera_map_path = Path(
        args.camera_map or get_by_path(config, "data.camera_map_path", "arm_train/configs/camera_map.yaml")
    )
    output = Path(
        args.output or get_by_path(config, "data.manifest_path", "arm_train/work_dirs/manifest.jsonl")
    )
    camera_map = _load_camera_map(camera_map_path)
    entries = build_manifest_entries(
        dataset_root,
        camera_map,
        fallback_fps=args.fps,
        task_default=args.task_default or get_by_path(config, "data.default_task"),
    )
    write_manifest(output, entries)
    print(f"manifest_entries={len(entries)} output={output}")
    print(f"dataset_root={dataset_root}")
    print(f"camera_video_counts={count_videos_by_camera(dataset_root)}")


def _load_camera_map(path: Path) -> dict[str, str]:
    data = load_yaml(path)
    mapping = data.get("cameras", data.get("camera_names", data))
    if not isinstance(mapping, dict):
        raise ValueError(f"Camera map must be a mapping: {path}")
    return {str(key): str(value) for key, value in mapping.items()}


if __name__ == "__main__":
    main()

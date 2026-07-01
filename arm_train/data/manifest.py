from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from arm_train.utils.io import read_json, read_jsonl, write_jsonl


class ManifestError(RuntimeError):
    pass


EPISODE_RE = re.compile(r"episode_(\d+)\.mp4$")


@dataclass(frozen=True)
class ManifestEntry:
    episode_index: int
    fps: float
    videos: dict[str, str]
    camera_keys: dict[str, str]
    length: int | None = None
    task: str | None = None
    dataset_id: str = "g1_sonic_v1"
    episode_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        episode_id = self.episode_id or f"episode_{self.episode_index:06d}"
        return {
            "schema_version": "arm_video_manifest_v1",
            "dataset_id": self.dataset_id,
            "episode_index": self.episode_index,
            "episode_id": episode_id,
            "task": self.task,
            "fps": self.fps,
            "num_video_frames": self.length,
            "video_paths": dict(self.videos),
            "camera_keys": dict(self.camera_keys),
        }

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> "ManifestEntry":
        videos = row.get("video_paths", row.get("videos"))
        if not isinstance(videos, dict):
            raise ManifestError("Manifest row missing video_paths/videos mapping")
        length = row.get("num_video_frames", row.get("length"))
        return cls(
            episode_index=int(row["episode_index"]),
            fps=float(row["fps"]),
            videos={str(key): str(value) for key, value in videos.items()},
            camera_keys={
                str(key): str(value) for key, value in row.get("camera_keys", {}).items()
            },
            length=None if length is None else int(length),
            task=None if row.get("task") is None else str(row["task"]),
            dataset_id=str(row.get("dataset_id", "g1_sonic_v1")),
            episode_id=None if row.get("episode_id") is None else str(row["episode_id"]),
        )


def build_manifest_entries(
    dataset_root: str | Path,
    camera_map: dict[str, str],
    *,
    fallback_fps: float | None = None,
    task_default: str | None = None,
    dataset_id: str = "g1_sonic_v1",
) -> list[ManifestEntry]:
    root = Path(dataset_root)
    if not camera_map:
        raise ManifestError("camera_map must contain at least one logical camera")
    video_index = _scan_videos(root)
    discovered_keys = sorted(video_index)
    required_keys = sorted(set(camera_map.values()))
    missing_keys = [key for key in required_keys if key not in video_index]
    if missing_keys:
        raise ManifestError(
            "Required camera keys missing from videos/: "
            f"{missing_keys}. Discovered video keys: {discovered_keys}. "
            "Edit arm_train/configs/camera_map.yaml to match this dataset."
        )

    fps = _read_fps(root, fallback_fps)
    metadata = _read_episode_metadata(root)
    episode_sets = [set(video_index[key]) for key in required_keys]
    if not episode_sets:
        return []
    common_episodes = sorted(set.intersection(*episode_sets))
    if not common_episodes:
        raise ManifestError(
            "No episode has all configured cameras. "
            f"Required camera keys: {required_keys}"
        )

    entries: list[ManifestEntry] = []
    for episode_index in common_episodes:
        videos: dict[str, str] = {}
        for logical_name, camera_key in camera_map.items():
            video_path = video_index[camera_key][episode_index]
            videos[logical_name] = video_path.relative_to(root).as_posix()
        meta = metadata.get(episode_index, {})
        length = meta.get("length")
        if length is None and videos:
            length = _infer_video_frame_count(root / next(iter(videos.values())))
        entries.append(
            ManifestEntry(
                episode_index=episode_index,
                fps=fps,
                videos=videos,
                camera_keys=dict(camera_map),
                length=length,
                task=meta.get("task") or task_default,
                dataset_id=dataset_id,
                episode_id=f"episode_{episode_index:06d}",
            )
        )
    return entries


def write_manifest(path: str | Path, entries: list[ManifestEntry]) -> None:
    write_jsonl(path, [entry.to_json() for entry in entries])


def load_manifest(path: str | Path) -> dict[int, ManifestEntry]:
    manifest: dict[int, ManifestEntry] = {}
    for row in read_jsonl(path):
        entry = ManifestEntry.from_json(row)
        manifest[entry.episode_index] = entry
    return manifest


def count_videos_by_camera(dataset_root: str | Path) -> dict[str, int]:
    return {
        key: len(episodes)
        for key, episodes in sorted(_scan_videos(Path(dataset_root)).items())
    }


def _scan_videos(root: Path) -> dict[str, dict[int, Path]]:
    videos_root = root / "videos"
    if not videos_root.exists():
        raise ManifestError(f"Missing videos directory: {videos_root}")
    index: dict[str, dict[int, Path]] = {}
    for path in sorted(videos_root.rglob("*.mp4")):
        match = EPISODE_RE.match(path.name)
        if match is None:
            continue
        camera_key = path.parent.name
        episode_index = int(match.group(1))
        index.setdefault(camera_key, {})[episode_index] = path
    if not index:
        raise ManifestError(f"No episode_*.mp4 files found under {videos_root}")
    return index


def _read_fps(root: Path, fallback_fps: float | None) -> float:
    info_path = root / "meta" / "info.json"
    if info_path.exists():
        info = read_json(info_path)
        fps = info.get("fps")
        if isinstance(fps, (int, float)):
            return float(fps)
    if fallback_fps is not None:
        return float(fallback_fps)
    raise ManifestError(
        f"FPS not found in {info_path}; pass --fps to provide a fallback"
    )


def _read_episode_metadata(root: Path) -> dict[int, dict[str, Any]]:
    jsonl_path = root / "meta" / "episodes.jsonl"
    if jsonl_path.exists():
        metadata: dict[int, dict[str, Any]] = {}
        for row in read_jsonl(jsonl_path):
            episode_index = row.get("episode_index")
            if not isinstance(episode_index, int):
                continue
            task = _extract_task(row)
            length = row.get("length")
            metadata[episode_index] = {
                "task": task,
                "length": length if isinstance(length, int) else None,
            }
        return metadata

    for parquet_name in ("episodes.parquet", "episodes_stats.parquet"):
        parquet_path = root / "meta" / parquet_name
        if parquet_path.exists():
            try:
                import pandas as pd  # type: ignore
            except ModuleNotFoundError as exc:
                raise ManifestError(
                    f"{parquet_path} exists but pandas is not installed. "
                    "Install pandas/pyarrow or provide meta/episodes.jsonl."
                ) from exc
            frame = pd.read_parquet(parquet_path)
            metadata = {}
            for row in frame.to_dict(orient="records"):
                episode_index = row.get("episode_index")
                if episode_index is None:
                    continue
                metadata[int(episode_index)] = {
                    "task": _extract_task(row),
                    "length": _optional_int(row.get("length")),
                }
            return metadata

    return {}


def _extract_task(row: dict[str, Any]) -> str | None:
    task = row.get("task")
    if isinstance(task, str):
        return task
    tasks = row.get("tasks")
    if isinstance(tasks, list) and tasks and isinstance(tasks[0], str):
        return tasks[0]
    return None


def _optional_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _infer_video_frame_count(path: Path) -> int | None:
    try:
        import cv2  # type: ignore
    except ModuleNotFoundError:
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return frame_count if frame_count > 0 else None
    finally:
        cap.release()

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from arm_train.data.annotations import RewardSample
from arm_train.data.manifest import ManifestEntry
from arm_train.utils.imports import require_package


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class DatasetError(RuntimeError):
    pass


class VideoDecodeError(RuntimeError):
    pass


@dataclass(frozen=True)
class DatasetConfig:
    dataset_root: Path
    logical_cameras: list[str]
    image_size: int
    default_task: str = ""


class VideoRewardDataset:
    def __init__(
        self,
        samples: Sequence[RewardSample],
        manifest: dict[int, ManifestEntry],
        config: DatasetConfig,
    ) -> None:
        self.samples = list(samples)
        self.manifest = manifest
        self.config = config
        self._validate()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        torch = require_package("torch", package_name="torch", purpose="dataset tensors")
        sample = self.samples[index]
        entry = self.manifest[sample.episode_index]
        camera_arrays = []
        for camera_name in self.config.logical_cameras:
            video_path = self.config.dataset_root / entry.videos[camera_name]
            camera_arrays.append(
                decode_normalized_frames(
                    video_path,
                    sample.frame_indices,
                    image_size=self.config.image_size,
                    episode_index=sample.episode_index,
                    camera_name=camera_name,
                )
            )
        np = require_package("numpy", package_name="numpy", purpose="video tensors")
        images = np.stack(camera_arrays, axis=1)
        task_text = sample.task_text or entry.task or self.config.default_task
        return {
            "sample_id": sample.sample_id,
            "episode_index": sample.episode_index,
            "frame_indices": list(sample.frame_indices),
            "images": torch.from_numpy(images),
            "interval_targets": torch.tensor(sample.interval_targets, dtype=torch.long),
            "success_label": torch.tensor(sample.success_label, dtype=torch.float32),
            "success_mask": torch.tensor(sample.success_mask, dtype=torch.bool),
            "task_text": task_text,
        }

    def raw_window(self, sample: RewardSample) -> dict[str, list]:
        entry = self.manifest[sample.episode_index]
        result = {}
        for camera_name in self.config.logical_cameras:
            result[camera_name] = decode_rgb_frames(
                self.config.dataset_root / entry.videos[camera_name],
                sample.frame_indices,
                image_size=self.config.image_size,
                episode_index=sample.episode_index,
                camera_name=camera_name,
            )
        return result

    def _validate(self) -> None:
        missing_episodes = sorted(
            {
                sample.episode_index
                for sample in self.samples
                if sample.episode_index not in self.manifest
            }
        )
        if missing_episodes:
            raise DatasetError(
                f"Manifest missing annotated episodes: {missing_episodes[:20]}"
            )
        for sample in self.samples:
            entry = self.manifest[sample.episode_index]
            missing_cameras = [
                camera
                for camera in self.config.logical_cameras
                if camera not in entry.videos
            ]
            if missing_cameras:
                raise DatasetError(
                    "Manifest entry missing logical cameras "
                    f"{missing_cameras} for episode_index={sample.episode_index}"
                )


def collate_reward_batch(items: Sequence[dict]) -> dict:
    torch = require_package("torch", package_name="torch", purpose="batch collation")
    return {
        "sample_id": [item["sample_id"] for item in items],
        "episode_index": torch.tensor(
            [item["episode_index"] for item in items], dtype=torch.long
        ),
        "frame_indices": [item["frame_indices"] for item in items],
        "images": torch.stack([item["images"] for item in items], dim=0),
        "interval_targets": torch.stack(
            [item["interval_targets"] for item in items], dim=0
        ),
        "success_label": torch.stack([item["success_label"] for item in items], dim=0),
        "success_mask": torch.stack([item["success_mask"] for item in items], dim=0),
        "task_text": [item["task_text"] for item in items],
    }


def decode_normalized_frames(
    video_path: str | Path,
    frame_indices: Sequence[int],
    *,
    image_size: int,
    episode_index: int,
    camera_name: str,
):
    np = require_package("numpy", package_name="numpy", purpose="video decoding")
    rgb_frames = decode_rgb_frames(
        video_path,
        frame_indices,
        image_size=image_size,
        episode_index=episode_index,
        camera_name=camera_name,
    )
    array = np.stack(rgb_frames).astype("float32") / 255.0
    mean = np.array(CLIP_MEAN, dtype="float32").reshape(1, 1, 1, 3)
    std = np.array(CLIP_STD, dtype="float32").reshape(1, 1, 1, 3)
    array = (array - mean) / std
    return array.transpose(0, 3, 1, 2)


def decode_rgb_frames(
    video_path: str | Path,
    frame_indices: Sequence[int],
    *,
    image_size: int,
    episode_index: int,
    camera_name: str,
) -> list:
    cv2 = require_package("cv2", package_name="opencv-python", purpose="video decoding")
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoDecodeError(
            _decode_context(episode_index, camera_name, None, path, "could not open video")
        )
    frames = []
    try:
        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if not ok or frame is None:
                raise VideoDecodeError(
                    _decode_context(
                        episode_index,
                        camera_name,
                        int(frame_index),
                        path,
                        "cv2.VideoCapture.read returned false",
                    )
                )
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(
                frame,
                (int(image_size), int(image_size)),
                interpolation=cv2.INTER_AREA,
            )
            frames.append(frame)
    finally:
        cap.release()
    return frames


def _decode_context(
    episode_index: int,
    camera_name: str,
    frame_index: int | None,
    video_path: Path,
    reason: str,
) -> str:
    frame_part = "frame_index=unknown" if frame_index is None else f"frame_index={frame_index}"
    return (
        "Video decode error: "
        f"episode_index={episode_index} camera_name={camera_name} "
        f"{frame_part} video_path={video_path} reason={reason}"
    )


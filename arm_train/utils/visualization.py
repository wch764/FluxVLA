from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from arm_train.data.annotations import RewardSample
from arm_train.data.dataset import DatasetConfig, VideoRewardDataset
from arm_train.data.manifest import ManifestEntry
from arm_train.utils.imports import require_package


INTERVAL_NAMES = {0: "neg", 1: "neutral", 2: "pos"}


def write_sample_grid(
    output_path: str | Path,
    samples: Sequence[RewardSample],
    manifest: dict[int, ManifestEntry],
    dataset_config: DatasetConfig,
    *,
    max_samples: int = 8,
) -> None:
    dataset = VideoRewardDataset(samples[:max_samples], manifest, dataset_config)
    rows = []
    for sample in dataset.samples:
        raw_window = dataset.raw_window(sample)
        tiles = []
        for frame_index in range(5):
            for camera_name in dataset_config.logical_cameras:
                tile = raw_window[camera_name][frame_index].copy()
                tile = _annotate(tile, camera_name, y=18)
                if frame_index < 4:
                    label = INTERVAL_NAMES.get(sample.interval_targets[frame_index], "?")
                    tile = _annotate(tile, f"i{frame_index}:{label}", y=38)
                tiles.append(tile)
        rows.append(_hconcat(tiles))
    if not rows:
        return
    grid = _vconcat(rows)
    _write_rgb_image(output_path, grid)


def write_prediction_image(
    output_path: str | Path,
    sample: RewardSample,
    manifest: dict[int, ManifestEntry],
    dataset_config: DatasetConfig,
    *,
    interval_predictions: Sequence[int],
    success_logit: float,
) -> None:
    dataset = VideoRewardDataset([sample], manifest, dataset_config)
    raw_window = dataset.raw_window(sample)
    tiles = []
    for frame_index in range(5):
        for camera_name in dataset_config.logical_cameras:
            tile = raw_window[camera_name][frame_index].copy()
            tile = _annotate(tile, camera_name, y=18)
            if frame_index < 4:
                pred = INTERVAL_NAMES.get(int(interval_predictions[frame_index]), "?")
                target = INTERVAL_NAMES.get(sample.interval_targets[frame_index], "?")
                tile = _annotate(tile, f"p:{pred} t:{target}", y=38)
            else:
                tile = _annotate(tile, f"success logit:{success_logit:.2f}", y=38)
            tiles.append(tile)
    _write_rgb_image(output_path, _vconcat([_hconcat(tiles)]))


def prediction_record(
    sample: RewardSample,
    interval_predictions: Sequence[int],
    success_logit: float,
) -> dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "episode_index": sample.episode_index,
        "frame_indices": sample.frame_indices,
        "interval_predictions": [int(value) for value in interval_predictions],
        "interval_targets": sample.interval_targets,
        "success_logit": float(success_logit),
        "success_label": sample.success_label if sample.success_mask else None,
    }


def write_progress_curve(
    output_path: str | Path,
    *,
    dense_progress: Sequence[float],
    keyframe_records: Sequence[dict[str, Any]],
    first_done_frame_index: int | None,
    fps: float,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependency matplotlib required for progress curve visualization"
        ) from exc

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    x_seconds = [index / float(fps) for index in range(len(dense_progress))]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x_seconds, dense_progress, label="dense progress", linewidth=2.0)
    if keyframe_records:
        key_x = [int(record["frame_index"]) / float(fps) for record in keyframe_records]
        key_y = [float(record["progress"]) for record in keyframe_records]
        ax.scatter(key_x, key_y, label="ARM keyframes", s=18)
    if first_done_frame_index is not None:
        ax.axvline(
            first_done_frame_index / float(fps),
            color="tab:green",
            linestyle="--",
            label="first done",
        )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("progress")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def _annotate(image, text: str, *, y: int):
    cv2 = require_package("cv2", package_name="opencv-python", purpose="visualization")
    cv2.putText(
        image,
        text,
        (4, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        (4, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    return image


def _hconcat(images: Sequence):
    np = require_package("numpy", package_name="numpy", purpose="visualization")
    return np.concatenate(list(images), axis=1)


def _vconcat(images: Sequence):
    np = require_package("numpy", package_name="numpy", purpose="visualization")
    return np.concatenate(list(images), axis=0)


def _write_rgb_image(output_path: str | Path, image) -> None:
    cv2 = require_package("cv2", package_name="opencv-python", purpose="visualization")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(target), bgr):
        raise RuntimeError(f"Failed to write image: {target}")

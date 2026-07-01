from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


CLASS_TO_DELTA = {0: -1, 1: 0, 2: 1}


@dataclass(frozen=True)
class ProgressOutputs:
    dense_progress: list[float]
    summary: dict[str, Any]


def make_window_frame_indices(
    *,
    frame_index: int,
    fps: float,
    gap_seconds: float = 1.0,
    timesteps: int = 5,
) -> list[int]:
    step = max(1, int(round(float(fps) * float(gap_seconds))))
    start_offset = step * (timesteps - 1)
    return [
        max(0, int(frame_index) - start_offset + step * index)
        for index in range(timesteps)
    ]


def interval_classes_to_deltas(interval_classes: Sequence[int]) -> list[int]:
    return [CLASS_TO_DELTA[int(value)] for value in interval_classes]


def reconstruct_dense_progress(
    keyframes: Sequence[dict[str, Any]],
    *,
    episode_length: int,
    success_threshold: float = 0.5,
) -> tuple[list[float], dict[str, Any]]:
    if episode_length <= 0:
        raise ValueError(f"episode_length must be positive, got {episode_length}")
    sorted_keyframes = sorted(
        (record for record in keyframes if int(record["frame_index"]) >= 0),
        key=lambda record: int(record["frame_index"]),
    )
    if not sorted_keyframes:
        dense = [0.0] * episode_length
        return dense, _summary(dense, [], None, constant_warning=True)

    frame_indices: list[int] = []
    raw_values: list[float] = []
    cumulative = 0.0
    first_done_frame: int | None = None
    first_done_raw: float | None = None
    for record in sorted_keyframes:
        frame = min(max(0, int(record["frame_index"])), episode_length - 1)
        cumulative += float(record.get("last_interval_delta", 0.0))
        frame_indices.append(frame)
        raw_values.append(cumulative)
        if first_done_frame is None and float(record.get("success_prob", 0.0)) >= success_threshold:
            first_done_frame = frame
            first_done_raw = cumulative

    key_progress, constant_warning = _normalize_key_progress(
        raw_values,
        first_done_raw=first_done_raw,
    )
    dense = _interpolate_dense(frame_indices, key_progress, episode_length)
    dense = [min(1.0, max(0.0, float(value))) for value in dense]
    return dense, _summary(dense, sorted_keyframes, first_done_frame, constant_warning)


def _normalize_key_progress(
    raw_values: list[float],
    *,
    first_done_raw: float | None,
) -> tuple[list[float], bool]:
    if first_done_raw is not None:
        minimum = min(min(raw_values), 0.0)
        denominator = first_done_raw - minimum
        if abs(denominator) <= 1e-8:
            return [1.0 if value >= first_done_raw else 0.0 for value in raw_values], True
        return [
            min(1.0, max(0.0, (value - minimum) / denominator))
            for value in raw_values
        ], False

    minimum = min(raw_values)
    maximum = max(raw_values)
    denominator = maximum - minimum
    if abs(denominator) <= 1e-8:
        return [0.0 for _ in raw_values], True
    return [(value - minimum) / denominator for value in raw_values], False


def _interpolate_dense(
    frame_indices: list[int],
    key_progress: list[float],
    episode_length: int,
) -> list[float]:
    if len(frame_indices) == 1:
        return [float(key_progress[0])] * episode_length
    dense: list[float] = []
    cursor = 0
    for frame in range(episode_length):
        while cursor < len(frame_indices) - 2 and frame > frame_indices[cursor + 1]:
            cursor += 1
        left_frame = frame_indices[cursor]
        right_frame = frame_indices[min(cursor + 1, len(frame_indices) - 1)]
        left_value = key_progress[cursor]
        right_value = key_progress[min(cursor + 1, len(key_progress) - 1)]
        if frame <= frame_indices[0]:
            dense.append(float(key_progress[0]))
        elif frame >= frame_indices[-1]:
            dense.append(float(key_progress[-1]))
        elif right_frame == left_frame:
            dense.append(float(right_value))
        else:
            ratio = (frame - left_frame) / float(right_frame - left_frame)
            dense.append(float(left_value + ratio * (right_value - left_value)))
    return dense


def _summary(
    dense: list[float],
    keyframes: Sequence[dict[str, Any]],
    first_done_frame: int | None,
    constant_warning: bool,
) -> dict[str, Any]:
    return {
        "num_keyframes": len(keyframes),
        "has_success_anchor": first_done_frame is not None,
        "first_done_frame_index": first_done_frame,
        "constant_progress_warning": bool(constant_warning),
        "min_progress": min(dense) if dense else None,
        "max_progress": max(dense) if dense else None,
    }

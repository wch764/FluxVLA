from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arm_train.utils.io import read_jsonl


class AnnotationError(RuntimeError):
    pass


LABEL_MAP = {-1: 0, 0: 1, 1: 2}
SKIP_STATUSES = {"skipped", "bad_sample"}
COMMON_ANNOTATION_PATHS = (
    "arm_reward/exports/arm_interval_labels.labeled.jsonl",
    "arm_reward/chunks/chunk-000/labels.jsonl",
    "arm_reward/labels.jsonl",
    "arm_interval_labels.labeled.jsonl",
)


@dataclass(frozen=True)
class RewardSample:
    sample_id: str
    episode_index: int
    frame_indices: list[int]
    interval_targets: list[int]
    success_label: float
    success_mask: bool
    task_text: str | None = None
    raw_interval_labels: list[int] | None = None
    window_index: int | None = None
    status: str = "labeled"


def resolve_annotation_path(
    dataset_root: str | Path,
    annotation_path: str | Path | None = None,
) -> Path:
    attempted: list[Path] = []
    if annotation_path is not None:
        candidate = Path(annotation_path)
        attempted.append(candidate)
        if candidate.exists():
            return candidate
        raise AnnotationError(_missing_annotation_message(attempted))

    root = Path(dataset_root)
    for relative in COMMON_ANNOTATION_PATHS:
        candidate = root / relative
        attempted.append(candidate)
        if candidate.exists():
            return candidate
    raise AnnotationError(_missing_annotation_message(attempted))


def load_annotations(
    path: str | Path,
    *,
    status_filter: str | None = "labeled",
    include_uncertain: bool = False,
) -> list[RewardSample]:
    rows = read_jsonl(path)
    latest_by_id: dict[str, dict[str, Any]] = {}
    for line_index, row in enumerate(rows, start=1):
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise AnnotationError(f"{path}:{line_index} missing non-empty sample_id")
        latest_by_id[sample_id] = row

    samples: list[RewardSample] = []
    for sample_id, row in latest_by_id.items():
        status = str(row.get("status", "labeled"))
        if status in SKIP_STATUSES:
            continue
        if status == "uncertain" and not include_uncertain:
            continue
        if status_filter is not None and status != status_filter:
            if not (include_uncertain and status == "uncertain"):
                continue
        samples.append(_validate_row(path, sample_id, row, status))
    return samples


def _validate_row(
    path: str | Path,
    sample_id: str,
    row: dict[str, Any],
    status: str,
) -> RewardSample:
    context = f"{path} sample_id={sample_id}"
    episode_index = row.get("episode_index")
    if not isinstance(episode_index, int):
        raise AnnotationError(f"{context}: episode_index must be an integer")

    frame_indices = row.get("window_frame_indices")
    if not isinstance(frame_indices, list) or len(frame_indices) != 5:
        raise AnnotationError(f"{context}: expected window length 5")
    if not all(isinstance(value, int) for value in frame_indices):
        raise AnnotationError(f"{context}: window_frame_indices must be integers")

    interval_labels = row.get("interval_labels")
    if not isinstance(interval_labels, list) or len(interval_labels) != 4:
        raise AnnotationError(f"{context}: expected interval length 4")
    bad_labels = [value for value in interval_labels if value not in LABEL_MAP]
    if bad_labels:
        raise AnnotationError(
            f"{context}: interval labels must be in {{-1, 0, 1}}, got {bad_labels}"
        )
    interval_targets = [LABEL_MAP[int(value)] for value in interval_labels]

    success_raw = row.get("success_label")
    if success_raw is None:
        success_label = 0.0
        success_mask = False
    elif success_raw in (0, 1):
        success_label = float(success_raw)
        success_mask = True
    else:
        raise AnnotationError(f"{context}: success_label must be null, 0, or 1")

    task_text = row.get("task_text") or row.get("task")
    if task_text is not None and not isinstance(task_text, str):
        raise AnnotationError(f"{context}: task_text/task must be a string when present")

    window_index = row.get("window_index")
    if window_index is not None and not isinstance(window_index, int):
        raise AnnotationError(f"{context}: window_index must be an integer when present")

    return RewardSample(
        sample_id=sample_id,
        episode_index=episode_index,
        frame_indices=list(frame_indices),
        interval_targets=interval_targets,
        success_label=success_label,
        success_mask=success_mask,
        task_text=task_text,
        raw_interval_labels=[int(value) for value in interval_labels],
        window_index=window_index,
        status=status,
    )


def _missing_annotation_message(attempted: list[Path]) -> str:
    rendered = "\n".join(f"  - {path}" for path in attempted)
    return f"Annotation JSONL not found. Attempted paths:\n{rendered}"


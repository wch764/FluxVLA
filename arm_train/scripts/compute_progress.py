from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from _bootstrap import bootstrap
except ModuleNotFoundError:
    from arm_train.scripts._bootstrap import bootstrap

bootstrap()

from arm_train.data.dataset import decode_normalized_frames  # noqa: E402
from arm_train.data.manifest import ManifestEntry, load_manifest  # noqa: E402
from arm_train.models.reward_model import build_model_from_config  # noqa: E402
from arm_train.train.progress import (  # noqa: E402
    interval_classes_to_deltas,
    make_window_frame_indices,
    reconstruct_dense_progress,
)
from arm_train.utils.config import load_yaml, normalize_config, set_by_path  # noqa: E402
from arm_train.utils.imports import require_package  # noqa: E402
from arm_train.utils.io import write_json, write_jsonl  # noqa: E402
from arm_train.utils.visualization import write_progress_curve  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct dense episode progress from ARM video-only predictions."
    )
    parser.add_argument("--config", default="arm_train/configs/debug.yaml")
    parser.add_argument("--checkpoint", "--ckpt", dest="checkpoint", required=True)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--episode-index", type=int, action="append", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--stride-seconds", type=float, default=1.0)
    parser.add_argument("--gap-seconds", type=float, default=1.0)
    parser.add_argument("--success-threshold", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        torch = require_package("torch", package_name="torch", purpose="progress inference")
        np = require_package("numpy", package_name="numpy", purpose="progress inference")
        pd = require_package("pandas", package_name="pandas", purpose="progress parquet")
    except RuntimeError as exc:
        _exit_if_missing_dependency(exc)
        raise

    config = normalize_config(load_yaml(args.config))
    if args.dataset_root:
        set_by_path(config, "data.root", args.dataset_root)
    if args.manifest_path:
        set_by_path(config, "data.manifest_path", args.manifest_path)
    if args.work_dir:
        set_by_path(config, "train.work_dir", args.work_dir)
    if args.device:
        set_by_path(config, "train.device", args.device)

    dataset_root = Path(config["data"]["root"])
    output_dir = Path(args.output_dir or Path(config["train"]["work_dir"]) / "progress")
    output_dir.mkdir(parents=True, exist_ok=True)
    curves_dir = output_dir / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)

    device = _resolve_device(torch, str(config["train"].get("device", "auto")))
    manifest = load_manifest(config["data"]["manifest_path"])
    entries = _select_entries(manifest, args.episode_index, args.max_episodes)
    model = build_model_from_config(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    raw_records: list[dict[str, Any]] = []
    parquet_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "stride_seconds": args.stride_seconds,
        "gap_seconds": args.gap_seconds,
        "success_threshold": args.success_threshold,
        "episodes": {},
    }
    row_index = 0
    with torch.no_grad():
        for entry in entries:
            episode_records = _run_episode(
                torch=torch,
                np=np,
                model=model,
                device=device,
                entry=entry,
                dataset_root=dataset_root,
                camera_names=list(config["data"]["logical_cameras"]),
                image_size=int(config["data"]["image_size"]),
                default_task=str(config["data"].get("default_task", "")),
                stride_seconds=float(args.stride_seconds),
                gap_seconds=float(args.gap_seconds),
            )
            dense, summary = reconstruct_dense_progress(
                episode_records,
                episode_length=int(entry.length or 0),
                success_threshold=float(args.success_threshold),
            )
            progress_by_frame = _keyframe_progress_lookup(
                episode_records,
                dense,
            )
            for record in episode_records:
                record["progress"] = progress_by_frame[int(record["frame_index"])]
                raw_records.append(record)
            for frame_index, progress in enumerate(dense):
                parquet_rows.append(
                    {
                        "index": row_index,
                        "dataset_index": row_index,
                        "episode_index": entry.episode_index,
                        "frame_index": frame_index,
                        "episode_length": int(entry.length or 0),
                        "progress": float(progress),
                        "progress_source": "arm_video_only_reward_model",
                    }
                )
                row_index += 1
            summaries["episodes"][str(entry.episode_index)] = summary
            write_progress_curve(
                curves_dir / f"episode_{entry.episode_index:06d}_progress.png",
                dense_progress=dense,
                keyframe_records=episode_records,
                first_done_frame_index=summary["first_done_frame_index"],
                fps=float(entry.fps),
            )
            print(
                "episode_index={episode} keyframes={keyframes} frames={frames} "
                "has_success_anchor={anchor}".format(
                    episode=entry.episode_index,
                    keyframes=len(episode_records),
                    frames=len(dense),
                    anchor=summary["has_success_anchor"],
                )
            )

    write_jsonl(output_dir / "raw_keyframes.jsonl", raw_records)
    pd.DataFrame(parquet_rows).to_parquet(output_dir / "arm_progress.parquet", index=False)
    summaries["num_rows"] = len(parquet_rows)
    summaries["num_keyframes"] = len(raw_records)
    write_json(output_dir / "progress_summary.json", summaries)
    print(f"wrote_progress={output_dir}")


def _run_episode(
    *,
    torch,
    np,
    model,
    device,
    entry: ManifestEntry,
    dataset_root: Path,
    camera_names: list[str],
    image_size: int,
    default_task: str,
    stride_seconds: float,
    gap_seconds: float,
) -> list[dict[str, Any]]:
    if entry.length is None or int(entry.length) <= 0:
        raise RuntimeError(
            f"Manifest entry episode_index={entry.episode_index} missing num_video_frames"
        )
    stride_frames = max(1, int(round(float(entry.fps) * stride_seconds)))
    keyframes = list(range(0, int(entry.length), stride_frames))
    if keyframes[-1] != int(entry.length) - 1:
        keyframes.append(int(entry.length) - 1)
    task_text = entry.task or default_task
    records: list[dict[str, Any]] = []
    for frame_index in keyframes:
        window = make_window_frame_indices(
            frame_index=frame_index,
            fps=float(entry.fps),
            gap_seconds=gap_seconds,
        )
        images = _decode_window(
            np=np,
            entry=entry,
            dataset_root=dataset_root,
            camera_names=camera_names,
            frame_indices=window,
            image_size=image_size,
        )
        outputs = model(images.to(device), [task_text])
        interval_logits = outputs["interval_logits"][0]
        interval_probs = torch.softmax(interval_logits, dim=-1).detach().cpu().tolist()
        interval_classes = interval_logits.argmax(dim=-1).detach().cpu().tolist()
        interval_deltas = interval_classes_to_deltas(interval_classes)
        success_logit = float(outputs["success_logits"][0].detach().cpu())
        success_prob = float(torch.sigmoid(outputs["success_logits"][0]).detach().cpu())
        records.append(
            {
                "episode_index": entry.episode_index,
                "frame_index": int(frame_index),
                "window_frame_indices": [int(value) for value in window],
                "interval_logits": interval_logits.detach().cpu().tolist(),
                "interval_probs": interval_probs,
                "interval_predictions": [int(value) for value in interval_classes],
                "interval_deltas": interval_deltas,
                "last_interval_delta": int(interval_deltas[-1]),
                "success_logit": success_logit,
                "success_prob": success_prob,
                "done_prediction": bool(success_prob >= 0.5),
            }
        )
    return records


def _decode_window(
    *,
    np,
    entry: ManifestEntry,
    dataset_root: Path,
    camera_names: list[str],
    frame_indices: list[int],
    image_size: int,
):
    torch = require_package("torch", package_name="torch", purpose="progress inference")
    camera_arrays = []
    for camera_name in camera_names:
        if camera_name not in entry.videos:
            raise RuntimeError(
                f"Manifest entry episode_index={entry.episode_index} missing camera={camera_name}"
            )
        camera_arrays.append(
            decode_normalized_frames(
                dataset_root / entry.videos[camera_name],
                frame_indices,
                image_size=image_size,
                episode_index=entry.episode_index,
                camera_name=camera_name,
            )
        )
    images = np.stack(camera_arrays, axis=1)
    return torch.from_numpy(images).unsqueeze(0)


def _keyframe_progress_lookup(
    records: list[dict[str, Any]],
    dense_progress: list[float],
) -> dict[int, float]:
    return {
        int(record["frame_index"]): float(dense_progress[int(record["frame_index"])])
        for record in records
    }


def _select_entries(
    manifest: dict[int, ManifestEntry],
    requested_episode_indices: list[int] | None,
    max_episodes: int | None,
) -> list[ManifestEntry]:
    if requested_episode_indices:
        missing = [index for index in requested_episode_indices if index not in manifest]
        if missing:
            raise RuntimeError(f"Manifest missing requested episode_index values: {missing}")
        entries = [manifest[index] for index in requested_episode_indices]
    else:
        entries = [manifest[index] for index in sorted(manifest)]
    if max_episodes is not None:
        entries = entries[: int(max_episodes)]
    if not entries:
        raise RuntimeError("No manifest episodes selected for progress reconstruction")
    return entries


def _resolve_device(torch, requested: str):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"Requested device {requested!r} but CUDA is unavailable; using CPU.")
        requested = "cpu"
    return torch.device(requested)


def _exit_if_missing_dependency(exc: RuntimeError) -> None:
    if str(exc).startswith("Missing dependency"):
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()

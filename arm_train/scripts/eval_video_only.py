from __future__ import annotations

import argparse
from pathlib import Path

try:
    from _bootstrap import bootstrap
except ModuleNotFoundError:
    from arm_train.scripts._bootstrap import bootstrap

bootstrap()

from arm_train.utils.config import (  # noqa: E402
    apply_dataset_root_override,
    load_yaml,
    normalize_config,
    set_by_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ARM video-only reward model.")
    parser.add_argument("--config", default="arm_train/configs/debug.yaml")
    parser.add_argument("--checkpoint", "--ckpt", dest="checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["val", "train", "all"])
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--annotation-path", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None)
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
    if args.device:
        set_by_path(config, "train.device", args.device)
    output = args.output or str(Path(config["train"]["work_dir"]) / "eval_metrics.json")
    try:
        from arm_train.train.evaluate import evaluate_checkpoint
    except RuntimeError as exc:
        _exit_if_missing_dependency(exc)
        raise

    metrics = evaluate_checkpoint(
        config,
        args.checkpoint,
        split_name=args.split,
        output_path=output,
    )
    print(metrics)
    print(f"wrote={output}")


def _exit_if_missing_dependency(exc: RuntimeError) -> None:
    if str(exc).startswith("Missing dependency"):
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()

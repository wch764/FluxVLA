from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any


class ConfigError(RuntimeError):
    pass


def load_yaml(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError:
        return _load_yaml_lite(text, source)
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Expected a mapping at top level of {source}")
    return data


def dump_yaml(data: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError:
        target.write_text(_dump_yaml_lite(data), encoding="utf-8")
        return
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def get_by_path(data: dict[str, Any], dotted_path: str, default: Any = None) -> Any:
    current: Any = data
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def set_by_path(data: dict[str, Any], dotted_path: str, value: Any) -> None:
    current = data
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        child = current.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot set {dotted_path}: {part} is not a mapping")
        current = child
    current[parts[-1]] = value


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a config that the current arm_train code can consume.

    The first MVP configs used a flat ``data`` section. The public G1 configs use
    ``dataset`` plus a top-level ``work_dir``. Keep both accepted so old work
    dirs and new documented commands continue to run.
    """
    result = copy.deepcopy(config)
    dataset_cfg = result.get("dataset", {})
    if dataset_cfg is None:
        dataset_cfg = {}
    if not isinstance(dataset_cfg, dict):
        raise ConfigError("dataset must be a mapping when present")

    data_cfg = result.setdefault("data", {})
    if not isinstance(data_cfg, dict):
        raise ConfigError("data must be a mapping when present")
    _set_default_from(data_cfg, "root", dataset_cfg, "dataset_root")
    _set_default_from(data_cfg, "annotation_path", dataset_cfg, "annotation_path")
    _set_default_from(data_cfg, "manifest_path", dataset_cfg, "episode_manifest_path")
    _set_default_from(data_cfg, "logical_cameras", dataset_cfg, "camera_names")
    _set_default_from(data_cfg, "image_size", dataset_cfg, "image_size")
    _set_default_from(data_cfg, "include_uncertain", dataset_cfg, "include_uncertain")
    _set_default_from(data_cfg, "default_task", dataset_cfg, "task_default")
    data_cfg.setdefault("camera_map_path", "arm_train/configs/camera_map.yaml")

    train_cfg = result.setdefault("train", {})
    if not isinstance(train_cfg, dict):
        raise ConfigError("train must be a mapping when present")
    debug_cfg = result.get("debug", {})
    if debug_cfg is None:
        debug_cfg = {}
    if not isinstance(debug_cfg, dict):
        raise ConfigError("debug must be a mapping when present")
    if "work_dir" in result and "work_dir" not in train_cfg:
        train_cfg["work_dir"] = result["work_dir"]
    _set_default_from(train_cfg, "debug_overfit", debug_cfg, "overfit_single_episode")
    _set_default_from(train_cfg, "allow_empty_val", debug_cfg, "allow_empty_val")
    _set_default_from(
        train_cfg,
        "min_samples_warning_threshold",
        debug_cfg,
        "min_samples_warning_threshold",
    )
    _alias_key(train_cfg, "lr", "learning_rate")
    _alias_key(train_cfg, "lambda_interval", "interval_weight")
    _alias_key(train_cfg, "lambda_success", "success_weight")
    _alias_key(train_cfg, "save_every_steps", "save_interval")

    model_cfg = result.setdefault("model", {})
    if not isinstance(model_cfg, dict):
        raise ConfigError("model must be a mapping when present")
    _alias_key(model_cfg, "temporal_layers", "transformer_layers")
    _alias_key(model_cfg, "temporal_heads", "transformer_heads")
    return result


def apply_dataset_root_override(
    config: dict[str, Any],
    dataset_root: str,
    *,
    annotation_path: str | None = None,
) -> None:
    data_cfg = config.setdefault("data", {})
    data_cfg["root"] = dataset_root
    if annotation_path is not None:
        data_cfg["annotation_path"] = annotation_path
        return
    current_annotation = data_cfg.get("annotation_path")
    if current_annotation and Path(str(current_annotation)).is_absolute():
        data_cfg["annotation_path"] = None


def _set_default_from(
    target: dict[str, Any],
    target_key: str,
    source: dict[str, Any],
    source_key: str,
) -> None:
    if target_key not in target and source_key in source:
        target[target_key] = copy.deepcopy(source[source_key])


def _alias_key(mapping: dict[str, Any], source_key: str, target_key: str) -> None:
    if source_key in mapping and target_key not in mapping:
        mapping[target_key] = copy.deepcopy(mapping[source_key])


def _load_yaml_lite(text: str, source: Path) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        parsed_json = json.loads(stripped)
    except json.JSONDecodeError:
        parsed_json = None
    if isinstance(parsed_json, dict):
        return parsed_json
    if parsed_json is not None:
        raise ConfigError(f"Expected a mapping at top level of {source}")

    lines = _clean_yaml_lines(text)
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]

    for index, (indent, body) in enumerate(lines):
        while indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if body.startswith("- "):
            if not isinstance(parent, list):
                raise ConfigError(f"List item without list parent in {source}: {body}")
            parent.append(_parse_scalar(body[2:].strip()))
            continue

        key, separator, value = body.partition(":")
        if not separator:
            raise ConfigError(f"Expected 'key: value' in {source}: {body}")
        key = key.strip()
        value = value.strip()
        if not isinstance(parent, dict):
            raise ConfigError(f"Mapping item without mapping parent in {source}: {body}")
        if value:
            parent[key] = _parse_scalar(value)
            continue

        next_body = lines[index + 1][1] if index + 1 < len(lines) else ""
        container: Any = [] if next_body.startswith("- ") else {}
        parent[key] = container
        stack.append((indent, container))

    return root


def _clean_yaml_lines(text: str) -> list[tuple[int, str]]:
    cleaned: list[tuple[int, str]] = []
    for raw in text.splitlines():
        without_comment = _strip_comment(raw).rstrip()
        if not without_comment.strip():
            continue
        indent = len(without_comment) - len(without_comment.lstrip(" "))
        cleaned.append((indent, without_comment.strip()))
    return cleaned


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for index, char in enumerate(line):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            return line[:index]
    return line


def _parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered in ("null", "none", "~"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if value.startswith("[") or value.startswith("{"):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return json.loads(value)
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _dump_yaml_lite(data: Any, indent: int = 0) -> str:
    prefix = " " * indent
    if isinstance(data, dict):
        lines: list[str] = []
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.append(_dump_yaml_lite(value, indent + 2).rstrip())
            else:
                lines.append(f"{prefix}{key}: {_format_scalar(value)}")
        return "\n".join(lines) + "\n"
    if isinstance(data, list):
        lines = []
        for value in data:
            if isinstance(value, (dict, list)):
                lines.append(f"{prefix}-")
                lines.append(_dump_yaml_lite(value, indent + 2).rstrip())
            else:
                lines.append(f"{prefix}- {_format_scalar(value)}")
        return "\n".join(lines) + "\n"
    return f"{prefix}{_format_scalar(data)}\n"


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)

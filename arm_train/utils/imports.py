from __future__ import annotations

import importlib
from types import ModuleType


def require_package(
    module_name: str,
    *,
    package_name: str | None = None,
    purpose: str | None = None,
) -> ModuleType:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        top_level = module_name.split(".")[0]
        if exc.name != top_level:
            raise
        install_name = package_name or module_name
        context = f" for {purpose}" if purpose else ""
        raise RuntimeError(
            f"Missing dependency '{module_name}'{context}. "
            f"Install arm_train requirements, for example: "
            f"python -m pip install -r arm_train/requirements.txt "
            f"(or install '{install_name}' in your training environment)."
        ) from exc


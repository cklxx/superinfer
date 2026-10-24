from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from lab.config import REPO

CONFIGS = REPO / "lab" / "configs"
SHIPPED = sorted(CONFIGS.glob("*.yaml"))
CLEAN = ("0123456789abcdef0123456789abcdef01234567", [])


def clean_git() -> tuple[str, list[str]]:
    return CLEAN


def config_dict(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


def write_config(tmp_path: Path, name: str, **changes: Any) -> Path:
    """A shipped config with top-level keys replaced (None deletes the key)."""
    data = config_dict(name)
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path = tmp_path / f"{data.get('name', name)}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path

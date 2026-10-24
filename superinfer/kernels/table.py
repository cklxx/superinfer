"""Read the shared kernel inventory without importing the engine package."""

from __future__ import annotations

import importlib.util
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_spec = importlib.util.find_spec("deepinfer")
if _spec is None or not _spec.submodule_search_locations:
    raise ModuleNotFoundError("Cannot locate deepinfer/kernels.toml")
TABLE_PATH: Path = Path(next(iter(_spec.submodule_search_locations))) / "kernels.toml"


@dataclass(frozen=True, slots=True)
class ProbeRow:
    family: str
    key: str
    module: str
    symbol: str
    architectures: tuple[int, ...]
    source: str
    computes: str
    status: str
    fallback: str


def _load(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def probe_rows(path: Path = TABLE_PATH) -> tuple[ProbeRow, ...]:
    return tuple(
        ProbeRow(**{**row, "architectures": tuple(row["architectures"])})
        for row in _load(path)["probe"]
    )


def docs_sections(path: Path = TABLE_PATH) -> dict[str, dict[str, str]]:
    return _load(path)["docs"]

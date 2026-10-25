"""docs/internal-api.md's engine table equals `ENGINE_STATUS`, and each status is what the engine does."""
from __future__ import annotations

import asyncio
import importlib
import re
from pathlib import Path

import pytest

from superinfer.engine import deepinfer_adapter
from superinfer.engine.mpk import MPKEngine, MPKEngineConfig
from superinfer.engine.types import EngineRole, ParallelLayout
from superinfer.server.args import ENGINES
from superinfer.server.launch import _ENGINE_STATUS as ENGINE_STATUS

ROOT = Path(__file__).resolve().parents[2]
STATUSES = ("implemented", "partial", "no backend")
BY_ENGINE = {status.engine: status for status in ENGINE_STATUS}


def doc_rows() -> list[tuple[str, str, str, str, str]]:
    """(class, module, --engine, status, missing) per row of the engine table."""
    rows = []
    for line in (ROOT / "docs" / "internal-api.md").read_text().splitlines():
        if re.match(r"^\| `\w+Engine\(", line):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            assert len(cells) == 6, line
            name, module, engine, _group, status, missing = cells
            rows.append((name.strip("`").split("(")[0], module.strip("`"), engine.strip("`"), status,
                         "" if missing == "—" else missing))
    return rows


def test_every_engine_flag_has_one_status():
    assert [status.engine for status in ENGINE_STATUS] == list(BY_ENGINE)
    assert set(BY_ENGINE) == set(ENGINES)
    for status in ENGINE_STATUS:
        assert status.status in STATUSES, status
        assert (status.missing == "") == (status.status == "implemented"), status
        module, name = status.cls.split(":")
        assert callable(getattr(importlib.import_module(module), name)), status


def test_internal_api_table_matches_the_code():
    expected = [
        (s.cls.split(":")[1], s.cls.split(":")[0].removeprefix("superinfer.").replace(".", "/") + ".py",
         s.engine, s.status, s.missing)
        for s in ENGINE_STATUS
    ]
    assert sorted(doc_rows()) == sorted(expected)


def test_no_backend_fails_at_start_naming_the_missing_piece():
    status = BY_ENGINE["mpk"]
    assert status.status == "no backend"
    engine = MPKEngine(MPKEngineConfig("m", "m", "deepseek_v4_1", 16, 1))  # constructible
    with pytest.raises(RuntimeError, match=re.escape(status.missing)):
        asyncio.run(engine.start())


@pytest.mark.parametrize("piece,env,role", [
    ("prefix reuse (C-1)", {"SUPERINFER_PREFIX_CACHE": "1"}, EngineRole.UNIFIED),
    ("PD roles (C-2)", {}, EngineRole.PREFILL),
])
def test_partial_names_each_missing_capability(monkeypatch, piece, env, role):
    status = BY_ENGINE["deepinfer"]
    assert status.status == "partial" and piece in status.missing.split(", ")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    config = deepinfer_adapter.DeepInferEngineConfig("m", "m", "deepseek_v4_1", role, ParallelLayout(1, 1, 1, 1))
    code = re.search(r"\((C-\d)\)", piece).group(1)
    with pytest.raises(RuntimeError, match=re.escape(code)):
        deepinfer_adapter._make_native_engine(config, 0)

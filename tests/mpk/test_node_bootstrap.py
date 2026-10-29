"""Node environment and stale-core diagnostics, with no device access."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENV_SCRIPT = ROOT / "scripts/node-env.sh"


def test_node_defaults_do_not_depend_on_callers_directory(tmp_path):
    env = {key: value for key, value in os.environ.items()
           if key not in {"PY", "CUDA_HOME", "MIRAGE_SRC", "LD_LIBRARY_PATH", "TMPDIR"}}
    cuda = tmp_path / "toolkits/cuda-12.8"
    (cuda / "bin").mkdir(parents=True)
    (cuda / "bin/nvcc").write_text("#!/bin/bash\necho 'Cuda compilation tools, release 12.8, V12.8.1'\n")
    (cuda / "bin/nvcc").chmod(0o755)
    env["CUDA_SEARCH_ROOT"] = str(cuda.parent)
    result = subprocess.run(
        ["bash", "-uc", 'source "$1"; env', "bash", str(ENV_SCRIPT)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    exported = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    assert exported["PY"] == str(ROOT / ".venv/bin/python")
    assert exported["CUDA_HOME"] == str(cuda)
    assert exported["MIRAGE_SRC"] == str(Path.home() / "projects/mirage-mpk")
    assert exported["LD_LIBRARY_PATH"] == f"{cuda}/lib64:{cuda}/lib"
    assert exported["TMPDIR"] == "/data/tmp"


def test_node_overrides_are_exported_for_children(tmp_path):
    overrides = {"PY": str(tmp_path / "python"), "CUDA_HOME": str(tmp_path / "cuda"),
                 "MIRAGE_SRC": str(tmp_path / "mirage"), "LD_LIBRARY_PATH": "/extra/lib"}
    result = subprocess.run(
        ["bash", "-uc", 'source "$1"; bash -c \'printf "%s\\n" "$PY" "$CUDA_HOME" "$MIRAGE_SRC" "$LD_LIBRARY_PATH"\'',
         "bash", str(ENV_SCRIPT)],
        cwd=tmp_path, env={**os.environ, **overrides}, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == [overrides["PY"], overrides["CUDA_HOME"], overrides["MIRAGE_SRC"],
                                          f'{overrides["CUDA_HOME"]}/lib64:{overrides["CUDA_HOME"]}/lib:/extra/lib']


@pytest.mark.parametrize("missing", ["v41_linear_packed_hopper_impl", "v41_moe_packed_hopper_impl"])
def test_stale_core_diagnostic_names_each_missing_codegen_symbol(tmp_path, missing):
    symbols = {"v41_linear_packed_hopper_impl", "v41_moe_packed_hopper_impl"}
    core = tmp_path / "core.so"
    core.write_bytes(b"\x00" + next(iter(symbols - {missing})).encode() + b"\x00")
    result = subprocess.run(
        ["bash", "-uc", 'source "$1"; packed_missing_symbols "$2"', "bash", str(ENV_SCRIPT), str(core)],
        capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == [missing]


def test_preflight_names_the_selected_interpreter_when_it_cannot_run(tmp_path):
    python = str(tmp_path / "missing-python")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/node-preflight.sh"), "--cpu", "--bootstrap"],
        cwd=tmp_path, env={**os.environ, "PY": python}, capture_output=True, text=True)
    assert result.returncode == 1
    rows = [line for line in result.stdout.splitlines() if line and not line.startswith("NODE-PREFLIGHT:")]
    assert len(rows) == 5, result.stdout
    native_import = next(line for line in rows if line.startswith("native import"))
    assert f"FAIL (PY={python};" in native_import
    assert "sm90 device" in result.stdout and "SKIPPED (--cpu:" in result.stdout

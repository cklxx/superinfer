"""Node environment and stale-core diagnostics, with no device access."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENV_SCRIPT = ROOT / "scripts/node-env.sh"


def test_node_defaults_do_not_depend_on_callers_directory(tmp_path):
    env = {key: value for key, value in os.environ.items()
           if key not in {"PY", "CUDA_HOME", "MIRAGE_SRC", "LD_LIBRARY_PATH", "TMPDIR"}}
    result = subprocess.run(
        ["bash", "-uc", 'source "$1"; env', "bash", str(ENV_SCRIPT)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    exported = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    assert exported["PY"] == str(ROOT / ".venv/bin/python")
    assert exported["CUDA_HOME"] == "/usr/local/cuda-12.4"
    assert exported["MIRAGE_SRC"] == str(Path.home() / "projects/mirage-mpk")
    assert exported["LD_LIBRARY_PATH"] == "/usr/local/cuda-12.4/lib64:/usr/local/cuda-12.4/lib"
    assert exported["TMPDIR"] == "/tmp"


def test_node_overrides_are_exported_for_children(tmp_path):
    overrides = {"PY": str(tmp_path / "python"), "CUDA_HOME": str(tmp_path / "cuda"),
                 "MIRAGE_SRC": str(tmp_path / "mirage"), "LD_LIBRARY_PATH": "/extra/lib"}
    result = subprocess.run(
        ["bash", "-uc", 'source "$1"; bash -c \'printf "%s\\n" "$PY" "$CUDA_HOME" "$MIRAGE_SRC" "$LD_LIBRARY_PATH"\'',
         "bash", str(ENV_SCRIPT)],
        cwd=tmp_path, env={**os.environ, **overrides}, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == [overrides["PY"], overrides["CUDA_HOME"], overrides["MIRAGE_SRC"],
                                          f'{overrides["CUDA_HOME"]}/lib64:{overrides["CUDA_HOME"]}/lib:/extra/lib']


@pytest.mark.parametrize(("requested", "expected"), [("/data", "/tmp"), ("/data/tmp/nvcc", "/tmp"),
                                                    ("/var/tmp", "/var/tmp")])
def test_compiler_scratch_avoids_data_mount(requested, expected):
    result = subprocess.run(
        ["bash", "-uc", 'source "$1"; printf "%s" "$TMPDIR"', "bash", str(ENV_SCRIPT)],
        env={**os.environ, "TMPDIR": requested}, capture_output=True, text=True, check=True)
    assert result.stdout == expected


def test_packed_gate_propagates_native_emitter_failure(tmp_path):
    python = tmp_path / "node python"
    python.write_text('#!/bin/bash\ncat >/dev/null\necho "native emission failed" >&2\nexit 23\n')
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", "-uc", 'source "$1"; packed_codegen_check --dry-run', "bash", str(ENV_SCRIPT)],
        cwd=tmp_path, env={**os.environ, "PY": str(python)}, capture_output=True, text=True)
    assert result.returncode == 23
    assert "native emission failed" in result.stderr


def _packed_checker():
    pytest.importorskip("superinfer.mpk.adapters.mirage.runtime.persistent_kernel")
    spec = importlib.util.spec_from_file_location("packed_checker", ROOT / "scripts/check-mirage-packed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_packed_fixture_emits_native_cuda_and_task_dispatch():
    check = _packed_checker()
    _, graph = check.emit(check.fixture.fixture_config())
    tasks = json.loads(graph["json_file"])["all_tasks"]
    assert {176, 177} <= {t["task_type"] for t in tasks}
    assert "kernel::v41_linear_packed_hopper_impl<bfloat16," in graph["cuda_code"]
    assert "kernel::v41_moe_packed_hopper_impl<bfloat16," in graph["cuda_code"]


@pytest.mark.parametrize("broken", ["v41_linear_packed_hopper_impl", "v41_moe_packed_hopper_impl",
                                    "task_dispatch", "trap"])
def test_packed_gate_rejects_incomplete_native_emission(monkeypatch, broken):
    check = _packed_checker()
    real_kernel = check.pkm.PersistentKernel

    class Graph:
        def __init__(self, graph):
            self.graph = graph

        def __getattr__(self, name):
            return getattr(self.graph, name)

        def generate_task_graph(self, *args):
            result = dict(self.graph.generate_task_graph(*args))
            if broken == "task_dispatch":
                result["json_file"] = '{"all_tasks": []}'
            elif broken == "trap":
                result["cuda_code"] += '\nasm volatile("trap;");\n'
            else:
                result["cuda_code"] = result["cuda_code"].replace(broken, "missing_packed_impl")
            return result

    class Kernel(real_kernel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.kn_graph = Graph(self.kn_graph)

    monkeypatch.setattr(check.pkm, "PersistentKernel", Kernel)
    with pytest.raises(RuntimeError, match="packed fixture"):
        check.emit(check.fixture.fixture_config())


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

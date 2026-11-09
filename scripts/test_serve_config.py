# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The launcher's server must be the sweep's server.

scripts/serve_config.py renders plan.json for the launcher; run_plan's
resolve_serving() builds the sweep's config from the same plan. These tests
compare the two so the served recipe cannot drift between the tools.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLAN = REPO / "tools/sweep/plan.json"
SERVE_CONFIG = REPO / "scripts/serve_config.py"

sys.path.insert(0, str(REPO / "tools/sweep"))
import run_plan  # noqa: E402


def load_serve_config():
    spec = importlib.util.spec_from_file_location("serve_config", SERVE_CONFIG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_env(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        words = shlex.split(line)
        assert words[0] == "export", line
        key, value = words[1].split("=", 1)
        env[key] = value
    return env


def run_both(tmp_path: Path):
    plan = json.loads(PLAN.read_text())
    venv_py = "/data/venv/bin/python"
    out = tmp_path / "sweep-out"
    os.environ["VENV_PY"] = venv_py
    try:
        resolved = run_plan.resolve_serving(plan, "overlay", out)
    finally:
        os.environ.pop("VENV_PY", None)
    shim = tmp_path / "serving/python"
    launcher_out = tmp_path / "launcher"
    launcher_out.mkdir()
    subprocess.run(
        [
            sys.executable,
            str(SERVE_CONFIG),
            str(PLAN),
            str(shim),
            "8000",
            str(REPO),
            str(launcher_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    argv = (launcher_out / "serve.argv").read_text().splitlines()
    env = read_env(launcher_out / "serve.env")
    return plan, resolved, argv, env, shim


def test_env_matches_the_sweep_resolution(tmp_path):
    _, resolved, _, env, _ = run_both(tmp_path)
    sweep = {
        key: value
        for key, value in resolved["env"].items()
        if key.startswith(("SUPERINFER_", "VLLM_", "PYTHON")) and key != "PYTHONPATH"
    }
    launcher = {
        key: value
        for key, value in env.items()
        if key.startswith(("SUPERINFER_", "VLLM_", "PYTHON")) and key != "PYTHONPATH"
    }
    assert launcher == sweep
    assert launcher["PYTHONUNBUFFERED"] == "1"
    required = {
        key
        for key, value in launcher.items()
        if key.startswith("SUPERINFER_") and value == "1"
    }
    assert required, "the plan declares no required SUPERINFER_* flags"


def test_both_pythonpaths_are_the_superinfer_shim(tmp_path):
    _, resolved, _, env, shim = run_both(tmp_path)
    launcher_link = Path(env["PYTHONPATH"]) / "superinfer"
    sweep_link = Path(resolved["env"]["PYTHONPATH"]) / "superinfer"
    assert launcher_link.resolve() == (REPO / "superinfer").resolve()
    assert sweep_link.resolve() == (REPO / "superinfer").resolve()
    assert Path(env["PYTHONPATH"]) == shim


def test_argv_renders_every_serve_key(tmp_path):
    plan, _, argv, _, _ = run_both(tmp_path)
    serve = plan["serve"]
    assert argv[0] == serve["model"]
    assert "--served-model-name" in argv
    assert argv[-2:] == ["--port", "8000"]
    assert "--revision" in argv
    for key, value in serve.items():
        if key.startswith("_") or key in ("model", "served_model_name", "port"):
            continue
        flag = "--" + key.replace("_", "-")
        if value is True:
            assert flag in argv, flag
        elif value is False:
            assert flag not in argv, flag
        else:
            index = argv.index(flag)
            assert argv[index + 1] == str(value), flag
    # Strings with quotes must survive as one argument, not be re-split.
    spec = argv[argv.index("--speculative-config") + 1]
    assert json.loads(spec)["rejection_sample_method"] == "standard"

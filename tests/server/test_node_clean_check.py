"""scripts/node-clean-check.sh: the rollback proof that a GPU node is clean before release."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts/node-clean-check.sh"


def run(tmp_path: Path, apps: str, used_mib: int, procs: str = "", **env: str) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "nvidia-smi"
    fake.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        f'  *query-compute-apps*) printf "%s" "{apps}" ;;\n'
        f'  *) printf "0, {used_mib}\\n1, 3\\n" ;;\n'
        "esac\n"
    )
    fake.chmod(0o755)
    # Isolate from real processes: parallel test runs start superinfer servers on this host.
    pgrep = bin_dir / "pgrep"
    pgrep.write_text(f'#!/bin/sh\nprintf "%s" "{procs}"\n')
    pgrep.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    full_env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(home), **env}
    return subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=full_env, timeout=30)


def test_idle_node_is_clean(tmp_path):
    result = run(tmp_path, apps="", used_mib=4, MODEL_DIR=str(tmp_path / "gone"))
    assert result.returncode == 0, result.stdout
    assert result.stdout.splitlines()[-1] == "NODE: CLEAN"
    assert "PASS weights:" in result.stdout


def test_leftover_gpu_process_memory_token_and_weights_are_dirty(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (tmp_path / "home/.cache/huggingface").mkdir(parents=True)
    (tmp_path / "home/.cache/huggingface/token").write_text("hf_x")
    result = run(tmp_path, apps="4242, python, 90000 MiB", used_mib=90000, procs="4242 python -m superinfer.server", MODEL_DIR=str(weights))
    assert result.returncode == 1
    for name in ("processes", "gpu-apps", "gpu-memory", "credentials", "weights"):
        assert f"FAIL {name}:" in result.stdout
    assert result.stdout.splitlines()[-1] == "NODE: DIRTY — 5 check(s) failed"

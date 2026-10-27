"""scripts/preflight-graph.py on the CPU, black-box: the release config and the H200 fixture pass, and a width the
kernel headers cannot take is named on stdout with exit 1."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/preflight-graph.py"
RELEASE = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"


def preflight(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=ROOT)


def test_the_release_config_and_the_h200_fixture_have_no_violations() -> None:
    for args in ((), ("--config", str(RELEASE))):
        done = preflight(*args)
        assert done.returncode == 0, done.stdout + done.stderr
        assert done.stdout == "" and done.stderr.strip().endswith(" checked, 0 violations"), done.stdout + done.stderr


def test_exit_status_is_zero_only_without_a_violation(tmp_path: Path) -> None:
    cfg = json.loads(RELEASE.read_text())
    cfg["text_config"]["q_lora_rank"] = 767  # q_a_norm width 767: no 32-bit copy, even as the whole row (1534 bytes)
    bad = tmp_path / "narrow.json"
    bad.write_text(json.dumps(cfg))
    done = preflight("--config", str(bad))
    assert done.returncode == 1, done.stdout + done.stderr
    assert ("q_a_norm#9 (layer 0) task_type=154 (rmsnorm_hopper) BYTES_PER_THREAD % 4 == 0: width=767, "
            "NUM_THREADS=256, BYTES_PER_THREAD=1534") in done.stdout.splitlines(), done.stdout

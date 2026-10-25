from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["gate", "blackbox", "openapi", "precision:deepseek_v4_1", "precision:glm_5_3", "precision:kimi_k3",
         "fit:deepseek_v4_1@8xH200"]


def _boot_check(gate: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, BOOT_CHECK_GATE=gate, PYTHON=sys.executable)
    return subprocess.run(["bash", str(ROOT / "scripts" / "boot-check.sh")], capture_output=True, text=True, env=env, timeout=300)


def _rows(stdout: str) -> dict[str, str]:
    return {m.group(2): m.group(1) for m in re.finditer(r"^(PASS|FAIL) (\S+)$", stdout, re.MULTILINE)}


def test_boot_check_reports_every_row_and_one_verdict():
    out = _boot_check("true")
    rows = _rows(out.stdout)
    assert list(rows) == NAMES, out.stdout
    assert rows["gate"] == "PASS"
    for name in NAMES[3:]:
        assert rows[name] == "PASS", out.stdout  # the real configs resolve and V4.1 fits 8xH200
    assert "MEMORY: fits" in out.stdout
    assert out.stdout.count("MISSING: ") == 3
    verdict = out.stdout.splitlines()[-1]
    failed = [name for name in NAMES if rows[name] == "FAIL"]
    if failed:
        assert verdict == f"LOCAL-CHECK: FAIL — {len(failed)}/7 failed: {', '.join(failed)}"
        assert out.returncode == 1
    else:
        assert verdict == "LOCAL-CHECK: PASS — 7/7 checks passed"
        assert out.returncode == 0


def test_a_failing_row_fails_the_local_check_and_does_not_stop_the_run():
    out = _boot_check("false")
    rows = _rows(out.stdout)
    assert rows["gate"] == "FAIL" and list(rows) == NAMES
    assert re.search(r"^LOCAL-CHECK: FAIL — \d/7 failed: gate", out.stdout, re.MULTILINE)
    assert out.returncode == 1

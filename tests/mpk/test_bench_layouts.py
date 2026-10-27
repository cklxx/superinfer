"""scripts/bench-w4a8.sh --dry-run --layout 8 (the (8, 8, 8) cut of the release, CPU): a REPORT line, then one
verdict line that is the last line; exit 0 exactly on DRY-RUN PASS or REFUSED."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_the_script_ends_the_8_card_dry_run_in_a_verdict(tmp_path) -> None:
    env = {**os.environ, "RUNS": str(tmp_path / "runs")}
    done = subprocess.run(["bash", str(ROOT / "scripts/bench-w4a8.sh"), "--dry-run", "--layout", "8"],
                          capture_output=True, text=True, env=env, cwd=ROOT, timeout=1800)
    lines = done.stdout.strip().splitlines()
    assert any(line.startswith("REPORT {") for line in lines)
    assert lines[-1].startswith("BENCH-W4A8: "), lines[-1]
    assert (done.returncode == 0) == lines[-1].startswith(("BENCH-W4A8: DRY-RUN PASS", "BENCH-W4A8: REFUSED "))

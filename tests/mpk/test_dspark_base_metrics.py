"""CPU-only public CLI replay of base/step launch accounting and node failure diagnostics."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest


def replay(tmp_path: Path, data: dict, *args: str) -> subprocess.CompletedProcess:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(data))
    return subprocess.run(
        [sys.executable, "-m", "superinfer.mpk.adapters.mirage.dspark_launch", "--metrics-json", str(path), *args],
        text=True, capture_output=True, check=False,
    )


@pytest.mark.parametrize("prompt", [1, 6, 7, 2048])
@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize("decoded", [0, 4])
def test_base_counts_one_row_per_pass(tmp_path: Path, prompt: int, k: int, decoded: int) -> None:
    done = replay(tmp_path, {"ids": list(range(prompt + decoded)), "prompt": prompt, "rows": 8}, "--base", "--k", str(k))
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads(done.stdout.split("DSPARK-METRICS: ", 1)[1])
    assert result["prefill_rows"] == 1
    assert result["prefill_passes"] == prompt
    assert result["passes"] == prompt + decoded
    assert result["decode_passes"] == decoded
    assert result["hist"] == [0, prompt + decoded]
    assert result["decode_hist"] == [0, decoded]
    assert result["tau"] == (1.0 if decoded else None)


@pytest.mark.parametrize("rows,hist,prefill", [(6, [0, 1, 2, 0, 0, 0, 4], 4), (8, [0, 1, 1, 0, 1, 0, 3], 3)])
def test_speculative_accounting_unchanged(tmp_path: Path, rows: int, hist: list[int], prefill: int) -> None:
    done = replay(tmp_path, {"ids": list(range(29)), "prompt": 20, "hist": hist, "rows": rows}, "--k", "5")
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads(done.stdout.split("DSPARK-METRICS: ", 1)[1])
    assert result["prefill_passes"] == prefill
    assert result["decode_hist"] == [0, 1, 1, 0, 0, 0, 1]
    assert result["decode_passes"] == 3 and result["tau"] == 3.0


def test_fail_line_names_last_traceback_frame(tmp_path: Path) -> None:
    done = replay(tmp_path, {"ids": list(range(10)), "prompt": 6, "hist": [0, 10]}, "--k", "5")
    assert done.returncode == 1
    assert re.search(r"DSPARK-STEP: FAIL IndexError: list index out of range at .*dspark_launch\.py:\d+", done.stdout)
    assert "DSPARK-METRICS:" not in done.stdout

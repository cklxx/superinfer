"""scripts/prefill_skip_ab.py on two stand-in node-dspark.sh run directories (result.json): PASS when every prompt's
decoded ids and accept histogram are identical with MPK_PREFILL_SKIP 0 and 1, a FAIL naming the first differing id
or histogram, and a missing run named."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(path: Path, runs: list[dict]) -> Path:
    path.mkdir()
    (path / "result.json").write_text(json.dumps({"world": 4, "k": 5, "base": False, "runs": runs}))
    return path


def prompt(name: str, ids: list[int], hist: list[int], ttft: float) -> dict:
    return {"name": name, "ids": ids, "hist": hist, "ttft_ms": ttft}


def ab(off: Path, on: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "scripts/prefill_skip_ab.py", "--off", str(off), "--on", str(on)], cwd=ROOT,
                          capture_output=True, text=True, timeout=60)


OFF = [prompt("code", [5, 6, 7], [0, 3, 1, 0, 0, 0, 2], 2000.0), prompt("prose", [8, 9], [0, 4, 0, 0, 0, 0, 1], 1800.0)]


def test_identical_ids_and_histograms_pass_with_the_ttft_beside(tmp_path):
    on = [{**p, "ttft_ms": p["ttft_ms"] - 300} for p in OFF]
    done = ab(run(tmp_path / "off", OFF), run(tmp_path / "on", on))
    lines = done.stdout.splitlines()
    assert done.returncode == 0, done.stdout
    assert "PREFILL-SKIP-AB: code ids identical hist [0, 3, 1, 0, 0, 0, 2] vs [0, 3, 1, 0, 0, 0, 2] TTFT 2000.0 -> " \
           "1700.0 ms" in lines
    assert lines[-1].startswith("PREFILL-SKIP-AB: PASS 2 prompts, ids and accept histograms identical; TTFT median "
                                "1900.0 -> 1600.0 ms; ")


def test_a_changed_id_or_histogram_fails_by_prompt(tmp_path):
    on = [prompt("code", [5, 6, 8], OFF[0]["hist"], 1700.0), prompt("prose", [8, 9], [0, 3, 1, 0, 0, 0, 1], 1500.0)]
    done = ab(run(tmp_path / "off", OFF), run(tmp_path / "on", on))
    assert done.returncode == 1
    assert done.stdout.splitlines()[-1].startswith("PREFILL-SKIP-AB: FAIL code ids differ at 2; prose hist "
                                                   "[0, 4, 0, 0, 0, 0, 1] vs [0, 3, 1, 0, 0, 0, 1]; ")


def test_a_missing_run_is_named(tmp_path):
    done = ab(tmp_path / "none", run(tmp_path / "on", OFF))
    assert done.returncode == 1
    assert done.stdout.splitlines()[-1] == f"PREFILL-SKIP-AB: FAIL no result.json for off ({tmp_path}/none): its " \
        "node-dspark.sh run failed or did not run"

"""scripts/prefill_skip_ab.py on two stand-in node-dspark.sh run directories (result.json): PASS when every prompt's
decoded ids and accept histogram are identical with MPK_PREFILL_SKIP 0 and 1, a FAIL naming the first differing id
or histogram, and a missing run named; with --rows (MPK_PREFILL_ROWS=8) the same ids and decode histogram against the
MPK_PREFILL_SKIP=1 run, the prefill passes' bins free to differ, ITL beside."""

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


def ab(off: Path, on: Path, *more: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "scripts/prefill_skip_ab.py", "--off", str(off), "--on", str(on), *more],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)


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


def test_eight_row_prefill_keeps_ids_and_decode_passes_with_the_itl_beside(tmp_path):
    # code: a 9-id prompt, prefill 6 3 at k + 1 rows, 8 1 at 8 (bin 6); the decode passes the same
    on = [{**p, "decode_hist": [0, 2, 1, 0, 0, 0, 1], "itl_ms": 6.0} for p in OFF[:1]]
    rows = [{**on[0], "hist": [0, 3, 1, 0, 0, 0, 2], "ttft_ms": 1500.0, "itl_ms": 6.3}]
    done = ab(run(tmp_path / "off", OFF[:1]), run(tmp_path / "on", on), "--rows", str(run(tmp_path / "rows", rows)))
    lines = done.stdout.splitlines()
    assert done.returncode == 0, done.stdout
    assert "PREFILL-SKIP-AB: code rows 8 ids identical decode hist [0, 2, 1, 0, 0, 0, 1] vs [0, 2, 1, 0, 0, 0, 1] TTFT " \
           "2000.0 -> 1500.0 ms ITL 6.0 -> 6.3 ms" in lines
    assert lines[-1].startswith("PREFILL-SKIP-AB: PASS 1 prompts, ids and accept histograms identical; TTFT median "
                                "2000.0 -> 2000.0 ms; rows 8: TTFT median 2000.0 -> 1500.0 ms, ITL median 6.0 -> 6.3 ms "
                                "(+5.0%); ")
    rows[0]["decode_hist"] = [0, 3, 0, 0, 0, 0, 1]
    (tmp_path / "rows" / "result.json").write_text(json.dumps({"runs": rows}))
    done = ab(tmp_path / "off", tmp_path / "on", "--rows", str(tmp_path / "rows"))
    assert done.returncode == 1
    assert done.stdout.splitlines()[-1].startswith("PREFILL-SKIP-AB: FAIL rows 8 code decode hist [0, 2, 1, 0, 0, 0, 1] "
                                                   "vs [0, 3, 0, 0, 0, 0, 1]; ")

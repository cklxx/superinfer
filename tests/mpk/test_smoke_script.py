"""scripts/smoke-w4a8.sh always ends in a verdict line: a run that crashes, is killed, runs out of memory or exits
without a verdict prints "SMOKE-W4A8: FAIL <reason>" as its last line and exits nonzero.

The first H200 run (2026-10-26) died with "CUDA error at /tmp/tmpmpkvdnz2/test.cu:223: out of memory" after six
launches. The script exited 1 with no verdict line. Each case here runs the real script with PY pointing at a stand-in
interpreter that fails one way.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "smoke-w4a8.sh"
OOM = "CUDA error at /tmp/tmpmpkvdnz2/test.cu:223: out of memory"

CASES = {
    # what the first H200 run did: launches, then the generated init's cudaMalloc fails and the process exits 1
    "oom_exit_1": f"""for i in 1 2 3 4 5 6; do echo 'Finished Launching Persistent Kernel (Async)'; done
echo '{OOM}' >&2; exit 1""",
    "oom_exit_0": f"""echo '{OOM}'; echo 'SMOKE-W4A8: PASS mpk/mirage ...'; exit 0""",
    "segfault": """echo 'warmup: 3 requests'; kill -SEGV $$""",
    "sigkill": """echo 'loading'; kill -KILL $$""",
    "traceback": """echo 'Traceback (most recent call last):'; echo '  File "x.py", line 1'
echo 'RuntimeError: Mirage runtime: boom'; exit 1""",
    "no_verdict_exit_0": """echo 'plan: 196 ops'; exit 0""",
    "no_verdict_exit_3": """echo 'plan: 196 ops'; exit 3""",
}


def _stand_in(tmp_path: Path, body: str) -> Path:
    py = tmp_path / "stand-in-python"
    py.write_text("#!/usr/bin/env bash\n" + body + "\n")
    py.chmod(0o755)
    return py


def _run(tmp_path: Path, body: str, timeout: float = 60) -> subprocess.CompletedProcess:
    env = {**os.environ, "PY": str(_stand_in(tmp_path, body)), "RUNS": str(tmp_path / "runs")}
    return subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=env, timeout=timeout, cwd=ROOT)


@pytest.mark.portable
@pytest.mark.parametrize("case, reason", [
    ("oom_exit_1", f"out of memory: {OOM}"),
    ("oom_exit_0", f"out of memory: {OOM}"),
    ("segfault", "killed by signal 11 (SEGV)"),
    ("sigkill", "killed by signal 9 (KILL)"),
    ("traceback", "exit 1 without a verdict: RuntimeError: Mirage runtime: boom"),
    ("no_verdict_exit_0", "exit 0 without a verdict line"),
    ("no_verdict_exit_3", "exit 3 without a verdict"),
])
def test_a_forced_failure_ends_in_the_fail_verdict(tmp_path, case, reason) -> None:
    done = _run(tmp_path, CASES[case])
    last = done.stdout.strip().splitlines()[-1]
    assert done.returncode != 0, done.stdout
    assert last.startswith(f"SMOKE-W4A8: FAIL {reason}"), done.stdout
    assert sum(line.startswith("SMOKE-W4A8: ") for line in done.stdout.splitlines()) == 1 + ("PASS" in CASES[case])
    (console,) = (tmp_path / "runs").glob("smoke-w4a8-*/console.txt")
    assert console.read_text().strip().splitlines()[-1] == last  # the log ends in the same verdict


@pytest.mark.portable
def test_the_runs_own_fail_verdict_stands_alone(tmp_path) -> None:
    done = _run(tmp_path, "echo 'SMOKE-W4A8: FAIL device 0 is X, sm_89'; exit 1")
    verdicts = [line for line in done.stdout.splitlines() if line.startswith("SMOKE-W4A8: ")]
    assert done.returncode == 1 and verdicts == ["SMOKE-W4A8: FAIL device 0 is X, sm_89"]


@pytest.mark.portable
def test_a_pass_stays_a_pass(tmp_path) -> None:
    done = _run(tmp_path, "echo 'REPORT {}'; echo 'SMOKE-W4A8: PASS mpk/mirage ok'; exit 0")
    assert done.returncode == 0 and done.stdout.strip().splitlines()[-1] == "SMOKE-W4A8: PASS mpk/mirage ok"


@pytest.mark.portable
def test_a_signal_to_the_script_is_a_verdict(tmp_path) -> None:
    env = {**os.environ, "PY": str(_stand_in(tmp_path, "echo started; sleep 5")), "RUNS": str(tmp_path / "runs")}
    proc = subprocess.Popen(["bash", str(SCRIPT)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                            env=env, cwd=ROOT, start_new_session=True)
    time.sleep(1.5)
    os.killpg(proc.pid, signal.SIGTERM)  # the node's TERM reaches the whole job
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode != 0
    assert out.strip().splitlines()[-1].startswith("SMOKE-W4A8: FAIL "), out


@pytest.mark.portable
def test_a_refusal_is_its_own_verdict_and_exits_0(tmp_path) -> None:
    done = _run(tmp_path, "echo 'DRY engram: MPK wiring: Engram refused: ...'; echo 'REPORT {}'\n"
                          "echo 'SMOKE-W4A8: REFUSED Engram: layer 1 lookups not measured'; exit 0")
    verdicts = [line for line in done.stdout.splitlines() if line.startswith("SMOKE-W4A8: ")]
    assert done.returncode == 0 and verdicts == ["SMOKE-W4A8: REFUSED Engram: layer 1 lookups not measured"]
    assert done.stdout.strip().splitlines()[-1] == verdicts[0]


@pytest.mark.portable
def test_a_refusal_after_a_break_is_still_a_fail(tmp_path) -> None:
    done = _run(tmp_path, "echo 'SMOKE-W4A8: FAIL unwired op kinds: x'; exit 1")
    assert done.returncode == 1 and done.stdout.strip().splitlines()[-1] == "SMOKE-W4A8: FAIL unwired op kinds: x"


def test_the_real_dry_run_passes_without_an_engram_refusal(tmp_path) -> None:
    """The default smoke fixture declares no Engram module; exercise the real guard and CPU protocol."""
    env = {**os.environ, "RUNS": str(tmp_path / "runs")}
    done = subprocess.run(["bash", str(SCRIPT), "--dry-run", "--fixture", str(tmp_path / "missing")],
                          capture_output=True, text=True, env=env, cwd=ROOT,
                          timeout=1800)
    lines = done.stdout.strip().splitlines()
    assert lines[-1].startswith("SMOKE-W4A8: DRY-RUN PASS "), done.stdout[-2000:]
    assert "Engram refused" not in done.stdout
    assert done.returncode == 0
    last_dry = max(i for i, line in enumerate(lines) if line.startswith("DRY "))
    assert last_dry < len(lines) - 1 and not any(line.startswith("SMOKE-W4A8: FAIL") for line in lines)
    assert lines[-1].startswith("SMOKE-W4A8: DRY-RUN PASS mpk/cpu 1 card, bf16 activations, w4a8 weights, in 16 out 8")
    assert any(line.startswith("DRY map: 0 unmapped ops") and "packed refusal none" in line for line in lines)
    assert any(line.startswith("DRY wiring: ") and "unwired kinds none" in line for line in lines)
    # the G6 REPORT the script writes (docs/reports/g6-single-card-protocol.md), base mode on the CPU runtime
    (path,) = (tmp_path / "runs").glob("smoke-w4a8-*/report.jsonl")
    report = json.loads(path.read_text().splitlines()[-1])
    for field in ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "e2e_tok_s", "peak_hbm_bytes", "first_ids",
                  "engine", "runtime", "dtype", "weights", "protocol", "mode", "accepted_tokens_per_step",
                  "acceptance_rate_by_confidence_bucket", "verified_tokens", "rejected_tokens"):
        assert field in report, field
    assert report["mode"] == "base" and report["accepted_tokens_per_step"] == 0
    assert report["verified_tokens"] == report["rejected_tokens"] == 0
    assert all(b["verified_tokens"] == 0 and b["acceptance_rate"] is None
               for b in report["acceptance_rate_by_confidence_bucket"])
    assert (report["engine"], report["runtime"], report["dtype"], report["weights"]) == ("mpk", "cpu", "bf16", "w4a8")
    assert len(report["first_ids"]) == 8 and report["deterministic"] and report["itl_resolution"] == 1.0


def _sm90_visible() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    caps = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.split()
    return "9.0" in caps


@pytest.mark.skipif(_sm90_visible(), reason="needs a device without SM90: an SM90 card would run the real smoke")
def test_without_an_sm90_card_the_smoke_fails_in_one_line_and_writes_nothing(tmp_path) -> None:
    env = {**os.environ, "RUNS": str(tmp_path / "runs")}
    done = subprocess.run(["bash", str(SCRIPT), "--fixture", str(tmp_path / "fx")], capture_output=True, text=True,
                          env=env, cwd=ROOT, timeout=600)
    last = done.stdout.strip().splitlines()[-1]
    assert done.returncode == 1 and last.startswith("SMOKE-W4A8: FAIL ") and "nothing written or launched" in last
    assert not (tmp_path / "fx").exists()

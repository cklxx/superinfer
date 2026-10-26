"""scripts/smoke-w4a8.sh always ends in a verdict line: a run that crashes, is killed, runs out of memory or exits
without a verdict prints "SMOKE-W4A8: FAIL <reason>" as its last line and exits nonzero.

The first H200 run (2026-10-26) died with "CUDA error at /tmp/tmpmpkvdnz2/test.cu:223: out of memory" after six
launches. The script exited 1 with no verdict line. Each case here runs the real script with PY pointing at a stand-in
interpreter that fails one way.
"""

from __future__ import annotations

import os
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
    env = {**os.environ, "PY": str(_stand_in(tmp_path, "echo started; sleep 30")), "RUNS": str(tmp_path / "runs")}
    proc = subprocess.Popen(["bash", str(SCRIPT)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                            env=env, cwd=ROOT, start_new_session=True)
    time.sleep(1.5)
    os.killpg(proc.pid, signal.SIGTERM)  # the node's TERM reaches the whole job
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode != 0
    assert out.strip().splitlines()[-1].startswith("SMOKE-W4A8: FAIL "), out


def test_a_python_exception_in_the_run_is_its_own_fail_line(monkeypatch, capsys) -> None:
    from superinfer.mpk.adapters.mirage import single_card as sc

    def boom(*a: object, **k: object) -> None:
        raise RuntimeError("CUDA error: out of memory\nmore")

    monkeypatch.setattr(sc, "dry_run", boom)
    assert sc.main(["smoke", "--dry-run"]) == 1
    assert capsys.readouterr().out.strip().splitlines()[-1] == "SMOKE-W4A8: FAIL RuntimeError: CUDA error: out of memory"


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


def test_the_real_dry_run_ends_refused_on_engram_after_the_dry_lines(tmp_path) -> None:
    """The recipe (scripts/smoke-w4a8.sh --dry-run) on the real code: the fixture holds release layer 1, an Engram
    layer, which the wiring refuses. That is a REFUSED verdict printed after every DRY line, exit 0, not a FAIL."""
    env = {**os.environ, "RUNS": str(tmp_path / "runs")}
    done = subprocess.run(["bash", str(SCRIPT), "--dry-run"], capture_output=True, text=True, env=env, cwd=ROOT,
                          timeout=1800)
    lines = done.stdout.strip().splitlines()
    assert lines[-1] == "SMOKE-W4A8: REFUSED Engram: layer 1 lookups not measured", done.stdout[-2000:]
    assert done.returncode == 0
    last_dry = max(i for i, line in enumerate(lines) if line.startswith("DRY "))
    assert last_dry < len(lines) - 1 and not any(line.startswith("SMOKE-W4A8: FAIL") for line in lines)

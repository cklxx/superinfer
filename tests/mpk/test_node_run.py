"""scripts/node-run.sh on the desktop (--cpu): every way it stops ends in one `NODE-RUN <stage>: ...` last line, and
the launch guard's abort points stop it by name. No install, no build, no download, no device."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/node-run.sh"


def node_run(tmp_path: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    done = subprocess.run(["bash", str(SCRIPT), *args], cwd=ROOT, capture_output=True, text=True, timeout=600,
                          env={**os.environ, "MODEL_DIR": str(tmp_path), "NODE_RUNS": str(tmp_path / "runs"), **env})
    lines = done.stdout.strip().splitlines()
    assert lines and lines[-1].startswith(f"NODE-RUN {args[0]}: "), done.stdout + done.stderr
    return done


def _four_sm90_cards() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    caps = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.split()
    return caps.count("9.0") >= 4


@pytest.mark.skipif(_four_sm90_cards(), reason="needs a device-poor box: four SM90 cards would pass the preflight")
def test_the_desktop_rehearsal_stops_at_the_t30_gate_naming_the_cards(tmp_path):
    done = node_run(tmp_path, "four", "--cpu")
    last = done.stdout.strip().splitlines()[-1]
    assert done.returncode == 1
    assert last.startswith("NODE-RUN four: FAIL T+30 gate: setup exited 1 without NODE-PREFLIGHT: PASS: "
                           "PREFLIGHT-NODE four: FAIL (FAIL rows: "), last
    assert "gpus" in re.search(r"\(FAIL rows: ([^)]*)\)", last)[1].split(", ")
    assert "DEADLINES four: boot at" in done.stdout and "STEP bench" not in done.stdout
    (run,) = (tmp_path / "runs").glob("node-run-four-*")
    assert (run / "node-run.txt").read_text().strip().splitlines()[-1] == last


@pytest.mark.skipif(_four_sm90_cards(), reason="needs a device-poor box: four SM90 cards would run the real bench")
def test_past_setup_the_bench_runs_capped_and_fails_for_lack_of_cards(tmp_path):
    done = node_run(tmp_path, "four", "--cpu", NODE_RUN_SETUP="echo 'NODE-PREFLIGHT: PASS'")
    assert done.returncode == 1
    assert "STEP bench: LAUNCH_CAP_MIN=90 (verdict by T+120), BENCH_WARMUP=2, hang after [MPK INIT] at 600 s" in done.stdout
    assert "FAIL cards: 0 visible, require exactly 4" in done.stdout
    assert done.stdout.strip().splitlines()[-1] == \
        "NODE-RUN four: FAIL bench: BENCH-eight-W4A8: FAIL ValueError: machine/plan preflight failed"
    (run,) = (tmp_path / "runs").glob("node-run-four-*")
    (bench,) = run.glob("bench-eight-w4a8-*")  # the bench's console, report and rank logs go into the run dir
    assert (bench / "console.txt").is_file() and (bench / "report.jsonl").is_file()


# a bench stand-in: its run directory under $RUNS, the kernel's init line in a rank log, then whatever follows
STAND_IN_BENCH = 'd=$RUNS/bench-eight-w4a8-standin; mkdir -p $d; echo "[MPK INIT] Total tasks: 1" > $d/rank-0.stdout; '


def test_a_kernel_that_never_reaches_its_first_warmup_is_stopped_by_name(tmp_path):
    t = time.monotonic()
    done = node_run(tmp_path, "four", "--cpu", NODE_RUN_SETUP="echo 'NODE-PREFLIGHT: PASS'",
                    NODE_RUN_BENCH=STAND_IN_BENCH + "sleep 300", NODE_RUN_HANG_S="3", NODE_RUN_POLL_S="1")
    assert done.returncode == 1 and time.monotonic() - t < 60
    assert "BENCH: [MPK INIT] seen at T+0 min; waiting for warmup 1/" in done.stdout
    assert done.stdout.strip().splitlines()[-1] == ("NODE-RUN four: FAIL bench: no 'warmup 1/' line within 3 s of "
                                                    "[MPK INIT]: the kernel hangs; collect, then destroy the instance")


def test_a_kernel_that_reaches_its_first_warmup_runs_to_the_verdict(tmp_path):
    done = node_run(tmp_path, "four", "--cpu", NODE_RUN_SETUP="echo 'NODE-PREFLIGHT: PASS'", NODE_RUN_HANG_S="3",
                    NODE_RUN_POLL_S="1", NODE_RUN_BENCH=STAND_IN_BENCH + "echo 'warmup 1/2: 0.1s' >> $d/rank-0.stdout; "
                    "sleep 6; echo 'BENCH-eight-W4A8: FAIL stand-in' > $d/console.txt")
    assert done.stdout.strip().splitlines()[-1] == "NODE-RUN four: FAIL bench: BENCH-eight-W4A8: FAIL stand-in"


def test_a_setup_still_running_at_t30_is_stopped_by_name(tmp_path):
    t0 = int(time.time()) - 30 * 60 + 3  # 3 s left before T+30
    done = node_run(tmp_path, "four", "--cpu", NODE_RUN_SETUP="sleep 60", NODE_T0=str(t0), NODE_SETUP_MIN="30")
    assert done.returncode == 1
    assert done.stdout.strip().splitlines()[-1] == \
        "NODE-RUN four: FAIL T+30: setup still running at the abort point, no NODE-PREFLIGHT: PASS; destroy the instance; rate not measured"


def test_a_start_after_an_explicit_t30_is_refused_before_setup(tmp_path):
    done = node_run(tmp_path, "eight", "--cpu", NODE_RUN_SETUP="echo 'NODE-PREFLIGHT: PASS'", NODE_SETUP_MIN="30",
                    NODE_T0=str(int(time.time()) - 31 * 60))
    assert done.returncode == 1 and "STEP setup" not in done.stdout
    assert done.stdout.strip().splitlines()[-1] == \
        "NODE-RUN eight: FAIL T+30 passed before setup started: no NODE-PREFLIGHT: PASS; destroy the instance; rate not measured"


@pytest.mark.parametrize("args", [("single",), ("four", "--gpu"), ()])
def test_unknown_stages_and_options_are_refused(args):
    done = subprocess.run(["bash", str(SCRIPT), *args], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "usage: " in done.stderr


# the download's ingress check: NODE_RUN_RX counts rx bytes off the clock, so the rate is known (ns / 10: 100 MB/s)
def test_a_download_below_the_minimum_rate_stops_setup_by_name(tmp_path):
    t = time.monotonic()
    done = node_run(tmp_path, "four", NODE_RUN_DOWNLOAD="sleep 60", NODE_RUN_BOOTSTRAP="sleep 60",
                    NODE_RUN_RX="echo $(( $(date +%s%N) / 10 ))", DOWNLOAD_RATE_S="2", DOWNLOAD_MIN_MBS="600")
    assert done.returncode == 1 and time.monotonic() - t < 30
    assert re.search(r"^SETUP download: FAIL (9\d|10\d) < 600 MB/s: destroy the instance; rate (9\d|10\d) MB/s$",
                     done.stdout, re.M), done.stdout
    assert "setup exited 1" in done.stdout.strip().splitlines()[-1]
    assert "< 600 MB/s: destroy the instance" in done.stdout.strip().splitlines()[-1]


def test_a_download_at_rate_prints_it_and_goes_on(tmp_path):
    done = node_run(tmp_path, "four", NODE_RUN_DOWNLOAD="sleep 4; exit 1", NODE_RUN_BOOTSTRAP="true",
                    NODE_RUN_RX="echo $(date +%s%N)", DOWNLOAD_RATE_S="2")
    assert re.search(r"^SETUP download: (99\d|10\d\d) MB/s over 2 s \(rx \S+\)$", done.stdout, re.M), done.stdout
    (run,) = (tmp_path / "runs").glob("node-run-four-*")
    assert f"SETUP download: FAIL, see {run}/download.log; rate " in done.stdout.strip().splitlines()[-1]


def test_a_slow_measured_download_survives_the_old_t30_deadline(tmp_path):
    # 140 MB/s, eight seconds of a download stand-in straddling T+30. Its own failure, not the old cap, must win.
    done = node_run(tmp_path, "four", "--setup-only", NODE_T0=str(int(time.time()) - 30 * 60 + 6),
                    NODE_RUN_DOWNLOAD="sleep 8; exit 7", NODE_RUN_BOOTSTRAP="true", DOWNLOAD_RATE_S="1",
                    NODE_RUN_RX="echo $(( $(date +%s%N) / 100 * 14 ))")
    rate, floor, minutes = map(int, re.findall(r"SETUP budget: rate (\d+) MB/s, floor (\d+) MB/s, deadline T\+(\d+) min", done.stdout)[-1])
    assert 135 <= rate <= 145 and floor == 112 and 103 <= minutes <= 108, done.stdout
    assert f"T+{minutes} gate: setup exited 1" in done.stdout.strip().splitlines()[-1]
    assert "SETUP download: FAIL, see " in done.stdout.strip().splitlines()[-1]
    assert re.search(r"rate 1[34]\d MB/s$", done.stdout.strip().splitlines()[-1])


def test_explicit_setup_deadline_wins_over_a_slow_sample_and_kills_its_child(tmp_path):
    pid = tmp_path / "download.pid"
    done = node_run(tmp_path, "four", "--setup-only", NODE_SETUP_MIN="1",
                    NODE_T0=str(int(time.time()) - 60 + 5),
                    NODE_RUN_DOWNLOAD=f"sleep 60 & echo $! > {pid}; wait", NODE_RUN_BOOTSTRAP="true",
                    DOWNLOAD_RATE_S="1", NODE_RUN_RX="echo $(( $(date +%s%N) / 100 * 14 ))")
    assert "deadline T+1 min" in done.stdout and done.returncode == 1
    assert "T+1: setup still running" in done.stdout.strip().splitlines()[-1]
    assert re.search(r"rate 1[34]\d MB/s$", done.stdout.strip().splitlines()[-1])
    proc = Path(f"/proc/{pid.read_text().strip()}/stat")
    assert not proc.exists() or proc.read_text().split()[2] == "Z"  # killed, possibly awaiting the host's reaper


def test_a_download_too_slow_for_the_ceiling_fails_with_its_rate(tmp_path):
    done = node_run(tmp_path, "four", "--setup-only", NODE_RUN_DOWNLOAD="sleep 60", NODE_RUN_BOOTSTRAP="true",
                    DOWNLOAD_RATE_S="1", NODE_RUN_RX="echo $(( $(date +%s%N) / 20 ))")
    assert re.search(r"(49|50) < 81 MB/s", done.stdout) and re.search(r"rate (49|50) MB/s$", done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(("second", "policy", "floor", "passes", "deadline"), [
    (453, {}, 81, True, 34),  # run6: first 647 MB/s was noisy, 453 MB/s still finishes comfortably
    (80, {}, 81, False, 120),  # below the payload / (120 - 15) minute floor
    (150, {"NODE_SETUP_MAX_MIN": "60"}, 189, False, 60),
    (453, {"DOWNLOAD_MIN_MBS": "500"}, 500, False, 34),  # explicit policy still wins
])
def test_download_floor_uses_the_ceiling_not_the_first_sample(tmp_path, second, policy, floor, passes, deadline):
    # Deterministic measured-rate fixture on node_setup.py's file boundary, through the public node-run command.
    setup = ('printf "1 647\\n" > "$RUN/download.rate"; sleep 1; '
             f'printf "2 {second}\\n" > "$RUN/download.rate.tmp"; '
             'mv "$RUN/download.rate.tmp" "$RUN/download.rate"; sleep 1; echo "NODE-PREFLIGHT: PASS"')
    done = node_run(tmp_path, "four", "--cpu", "--setup-only", NODE_RUN_SETUP=setup, **policy)
    assert f"rate 647 MB/s, floor {floor} MB/s, deadline T+30 min" in done.stdout
    assert done.returncode == (0 if passes else 1), done.stdout
    (run,) = (tmp_path / "runs").glob("node-run-four-*")
    assert (run / "setup.budget").read_text().strip() == f"{deadline} {second}"
    if passes:
        assert done.stdout.strip().splitlines()[-1].startswith("NODE-RUN four: PASS setup:")
        assert "SETUP download: FAIL" not in done.stdout
    else:
        assert f"FAIL {second} < {floor} MB/s" in done.stdout
        assert done.stdout.strip().splitlines()[-1].endswith(f"rate {second} MB/s")


@pytest.mark.parametrize(("attempt", "policy", "deadline"), [(35, {}, 80), (79, {"DOWNLOAD_MIN_MBS": "1"}, 120)])
def test_retry_slowdown_extends_from_attempt_not_latest_sample(tmp_path, attempt, policy, deadline):
    t0 = str(int(time.time()) - attempt * 60 - 57)
    # Cross a boot-minute boundary before the slowdown: using the latest sample's
    # minute rather than the attempt's would incorrectly slide the estimate.
    setup = ('printf "1 505\\n" > "$RUN/download.rate"; sleep 4; '
             'printf "2 293\\n" > "$RUN/download.rate.tmp"; mv "$RUN/download.rate.tmp" "$RUN/download.rate"; '
             'sleep 1; cp "$RUN/setup.budget" "$RUN/slow.budget"; '
             'printf "3 1000\\n" > "$RUN/download.rate.tmp"; mv "$RUN/download.rate.tmp" "$RUN/download.rate"; '
             'sleep 1; printf "4 293\\n" > "$RUN/download.rate.tmp"; mv "$RUN/download.rate.tmp" "$RUN/download.rate"; '
             'sleep 1; printf "%s\\n" "$NODE_T0" > "$RUN/original-clock"; echo "NODE-PREFLIGHT: PASS"')
    done = node_run(tmp_path, "four", "--cpu", "--setup-only", NODE_T0=t0, NODE_RUN_SETUP=setup, **policy)
    assert done.returncode == 0, done.stdout + done.stderr
    (run,) = (tmp_path / "runs").glob("node-run-four-*")
    assert (run / "slow.budget").read_text().strip() == f"{deadline} 293"
    assert (run / "setup.budget").read_text().strip() == f"{deadline} 293"
    assert (run / "original-clock").read_text().strip() == t0
    assert f"MODEL full payload from attempt T+{attempt}, not verified-byte progress" in done.stdout


def test_adaptive_initial_budget_cannot_pass_absolute_ceiling(tmp_path):
    pid = tmp_path / "setup-child.pid"
    done = node_run(tmp_path, "four", "--cpu", "--setup-only", NODE_T0=str(int(time.time()) - 120 * 60 + 3),
                    NODE_RUN_SETUP=f"sleep 60 & echo $! > {pid}; wait")
    assert done.returncode == 1 and "T+120: setup still running" in done.stdout
    proc = Path(f"/proc/{pid.read_text().strip()}/stat")
    assert not proc.exists() or proc.read_text().split()[2] == "Z"


def test_an_explicit_longer_setup_deadline_allows_a_start_after_t30(tmp_path):
    done = node_run(tmp_path, "four", "--cpu", "--setup-only", NODE_SETUP_MIN="80",
                    NODE_T0=str(int(time.time()) - 31 * 60), NODE_RUN_SETUP="echo 'NODE-PREFLIGHT: PASS'")
    assert done.returncode == 0 and "initially until T+80" in done.stdout


def test_setup_policy_rejects_an_invalid_ceiling_before_running(tmp_path):
    marker = tmp_path / "started"
    done = node_run(tmp_path, "four", "--cpu", "--setup-only", NODE_SETUP_MAX_MIN="10",
                    NODE_RUN_SETUP=f"touch {marker}")
    assert done.returncode == 1 and not marker.exists()
    assert "NODE_SETUP_MAX_MIN must exceed" in done.stdout and "rate not measured" in done.stdout

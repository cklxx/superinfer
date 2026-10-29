"""scripts/node-run3.sh on the desktop: every step runs under its own timeout and verdict line, a FAIL or a timeout
does not stop the plan, and the summary table ends it. The steps are stubbed (NODE_RUN_<STEP>) but for setup and
the two benches in the second test, which reach node-run.sh --setup-only / --bench-only --cpu."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/node-run3.sh"
STUBS = {
    "NODE_RUN_SETUP": "echo 'NODE-RUN four: PASS setup: NODE-PREFLIGHT: PASS at T+0 min'",
    "NODE_RUN_SELFTEST": "echo 'NVLS: no'; echo 'P2P-atomics: all pairs'; echo \"NVSHMEM-SELFTEST: PASS 4 PEs, root $OMPI_ALLOW_RUN_AS_ROOT$OMPI_ALLOW_RUN_AS_ROOT_CONFIRM\"",  # NVL box
    "NODE_RUN_ALPHA": "echo 'NVSHMEM-ALPHA: FAIL 4 PEs, the oneshot line: PASS'; exit 1",  # a later ': PASS' is not the verdict
    "NODE_RUN_ALPHA_SPLIT": "echo 'NVSHMEM-ALPHA-SPLIT: PASS 4 PEs, put 2.1, pack-put 2.6, full 3.9'",
    "NODE_RUN_RANK_CACHE": "echo 'RANK-CACHE: PASS 4 rank manifests'",
    "NODE_RUN_REF_L2": "echo \"REFERENCE-CHECK: PASS 2 layers, MPK_ALLREDUCE=${MPK_ALLREDUCE:-unset}\"",
    "NODE_RUN_REF_L4": "echo started; sleep 60",
    "NODE_RUN_INDEX_FP4": "echo 'INDEX-FP4-PROOF: SKIP no converted ckpt-L4'",
    "NODE_RUN_ACT_QUANT": "for d in $NODE_RUNS/node-run3-*; do mkdir -p $d/act-quant; done; echo 'CPU-ACT-QUANT: act_quant 1, layers 4 (stub)'",
    "NODE_RUN_CONVERT": "echo 'CONVERT: 306.1 GB in 1200 s (255 MB/s written), 40-layer MP=4 shards in /w'",
    "NODE_RUN_TP_CACHE": "echo 'STORED-CACHE: PASS 4 ranks, 46080 strided tensors'",
    "NODE_RUN_ACCEPT": "d=$MODEL_DIR/ref-check/runs/accept-x; mkdir -p $d; touch $d/accept.log; echo \"log $d/accept.log\"; "
                       "echo 'DSPARK-ACCEPT: PASS 6 prompts'",
    "NODE_RUN_REF_FULL": "echo 'REFERENCE-CHECK full: PASS 40 layers'",
    "NODE_RUN_REF_ENGRAM": "echo 'REFERENCE-CHECK engram: PASS 2 layers'",
    "NODE_RUN_HOP": "echo 'HOP-LATENCY: PASS 2.05 us per hop (chain), 11.83 us per hop (fan 128)'",
    "NODE_RUN_PROFILE": "echo 'MPK-PROFILE: PASS'",
    "NODE_RUN_BENCH": "echo 'NODE-RUN four: PASS /bench'",
    "NODE_RUN_DSPARK": "echo 'DSPARK-STEP: PASS tau=3.10'",
    "NODE_RUN_DSPARK_K": "echo 'DSPARK-K: PASS k=4 tau=2.70 itl=5.10ms, k=3 tau=2.50 itl=4.80ms'",
    "NODE_RUN_DSPARK_PROFILE": "echo 'MPK-PROFILE dspark: PASS 5.1 ms off, 5.3 ms on per position'",
    "NODE_RUN_PREFILL_SKIP": "echo 'PREFILL-SKIP-AB: PASS 6 prompts, ids and accept histograms identical'",
    "NODE_RUN_BENCH_TILE512": "echo 'NODE-RUN four: PASS /bench-tile512'",
    "NODE_RUN_BENCH_EP": "echo 'NODE-RUN four: PASS /bench-ep'",
    "NODE_RUN_PROFILE_PREFETCH": "echo 'NEXT-PREFETCH-AB: PASS 4 kinds and 1 prefetch kind(s)'",
    "NODE_RUN_BENCH_LOCAL": "echo 'BENCH-eight-W4A8: PASS DIAG local allreduce'; echo 'NODE-RUN four: FAIL evidence'; exit 1",
    "NODE_RUN_COLLECT": "echo 'COLLECT final: 0123456789abcdef0123456789abcdef  /w/collect-final.tar.gz 1G'",
}


def run3(tmp_path: Path, *args: str, **env: str) -> tuple[subprocess.CompletedProcess, dict[str, str]]:
    tools = tmp_path / "tools"
    tools.mkdir(exist_ok=True)
    smi = tools / "nvidia-smi"
    smi.write_text(f'''#!{sys.executable}
import os,sys
if "--query-gpu=uuid" in sys.argv:
    print("GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
elif "--query-compute-apps=pid" not in sys.argv:
    real = {shutil.which("nvidia-smi")!r}
    if real: os.execv(real, [real, *sys.argv[1:]])
    sys.exit(1)
''')
    smi.chmod(0o755)
    done = subprocess.run(["bash", str(SCRIPT), *args], cwd=ROOT, capture_output=True, text=True, timeout=600,
                          env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "MODEL_DIR": str(tmp_path), "NODE_RUNS": str(tmp_path / "runs"), **env})
    (run,) = (tmp_path / "runs").glob("node-run3-*")
    rows = [r.split("\t") for r in (run / "summary.tsv").read_text().splitlines()[1:]]
    return done, {r[0]: r[1] for r in rows}


@pytest.mark.parametrize(("verdict", "code", "expected"), [("PASS", 0, "PASS"), ("SKIP", 0, "SKIP"), ("PASS", 7, "FAIL"), ("SKIP", 7, "FAIL")])
def test_nonzero_exit_overrides_success_or_skip_verdict(tmp_path, verdict, code, expected):
    done, status = run3(tmp_path, NODE_RUN3_STEPS="accept collect", NODE_RUN3_TIMEOUT_S="3",
                        NODE_RUN_ACCEPT=f"echo 'DSPARK-ACCEPT: {verdict} fixture'; exit {code}",
                        NODE_RUN_COLLECT=STUBS["NODE_RUN_COLLECT"])
    assert status == {"accept": expected, "collect": "PASS"}, done.stdout
    assert done.returncode == int(code != 0), done.stdout
    if code:
        assert f"exit {code}; DSPARK-ACCEPT: {verdict} fixture" in done.stdout


def test_plan_exit_cleans_detached_background_conversion(tmp_path):
    marker = tmp_path / "conversion.pid"
    child = tmp_path / "conversion.py"
    child.write_text(f'''import os,time
from pathlib import Path
if os.fork(): os._exit(0)
os.setsid()
Path({str(marker)!r}).write_text(str(os.getpid()))
time.sleep(60)
''')
    try:
        done, status = run3(tmp_path, NODE_RUN3_STEPS="setup collect", NODE_RUN3_TIMEOUT_S="3",
                            NODE_RUN_SETUP=STUBS["NODE_RUN_SETUP"], NODE_RUN_CONVERT=f"{sys.executable} {child}",
                            NODE_RUN_TP_CACHE="true",
                            NODE_RUN_COLLECT=f"for i in {{1..100}}; do [[ -f {marker} ]] && break; sleep .01; done; "
                                             f"[[ -f {marker} ]] && {STUBS['NODE_RUN_COLLECT']}")
        assert done.returncode == 0 and status == {"setup": "PASS", "collect": "PASS"}, done.stdout
        pid = int(marker.read_text())
        proc = Path(f"/proc/{pid}/stat")
        assert not proc.exists() or proc.read_text().rsplit(")", 1)[1].split()[0] == "Z", "detached conversion survived plan exit"
    finally:
        if marker.exists():
            pid = int(marker.read_text())
            with suppress(FileNotFoundError, ProcessLookupError):
                if str(child).encode() in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0"):
                    os.kill(pid, signal.SIGKILL)  # only the explicitly recorded test fixture


@pytest.mark.parametrize("target", ["guardian", "public-runner"])
def test_missing_guardian_verdict_stops_plan_before_collect(tmp_path, target):
    command = 'kill -KILL "$PPID"; exit 0'
    if target == "public-runner":
        command = 'kill -KILL "$(ps -o ppid= -p "$PPID" | tr -d " ")"; exit 0'
    done, status = run3(tmp_path, NODE_RUN3_STEPS="accept collect", NODE_RUN3_TIMEOUT_S="3",
                        NODE_RUN_ACCEPT=command,
                        NODE_RUN_COLLECT=STUBS["NODE_RUN_COLLECT"])
    assert done.returncode != 0 and status == {"accept": "FAIL"}, done.stdout
    assert "containment verification failed; no later steps may launch" in done.stdout
    assert "COLLECT final:" not in done.stdout


def test_a_fail_and_a_timeout_do_not_stop_the_plan_and_the_summary_names_every_step(tmp_path):
    done, status = run3(tmp_path, NODE_RUN3_TIMEOUT_S="3", NODE_RUN3_BUDGET_MIN="65", **STUBS)
    assert status == {"setup": "PASS", "selftest": "PASS", "alpha": "FAIL", "alpha-split": "PASS", "rank-cache": "PASS",
                      "ref-l2": "PASS", "ref-l4": "TIMEOUT", "index-fp4": "SKIP", "accept": "PASS", "ref-full": "SKIP", "hop": "PASS", "profile": "PASS",
                      "bench": "PASS", "dspark": "PASS", "dspark-k": "PASS", "dspark-profile": "PASS", "prefill-skip": "SKIP",
                      "bench-tile512": "PASS", "bench-ep": "PASS", "profile-prefetch": "PASS", "bench-local": "FAIL",
                      "ref-engram": "PASS", "collect": "PASS"}
    assert ("NODE-RUN3: plan 427 min estimated with the budget-gated prefill-skip, bench-tile512, ref-full, "
            "profile-prefetch, bench-local, 272 without") in done.stdout
    assert "no time: T+0 + 40 min and the later ungated steps' estimates pass the budget T+65" in done.stdout
    assert "CONVERT: 306.1 GB in 1200 s (255 MB/s written)" in done.stdout
    assert "STORED-CACHE: PASS 4 ranks, 46080 strided tensors" in done.stdout  # the TP rank cache, after setup
    assert "CPU-ACT-QUANT: act_quant 1, layers 4 (stub)" in done.stdout  # started after ref-l4
    run = next((tmp_path / "runs").glob("node-run3-*"))
    assert f"PULL 23 collect: {run}/23-collect.log" in done.stdout
    assert f"PULL background: {run}/convert.log {run}/tp-cache.log {run}/act-quant.log {run}/act-quant\n" in done.stdout
    assert "REFERENCE-CHECK: PASS 2 layers, MPK_ALLREDUCE=oneshot" in done.stdout  # NVLS no, P2P atomics all pairs
    assert "NVSHMEM-SELFTEST: PASS 4 PEs, root 11" in done.stdout  # mpirun may run as root in every step
    assert done.returncode == 1
    assert done.stdout.strip().splitlines()[-1].startswith("NODE-RUN3: 17 PASS, 2 FAIL, 1 TIMEOUT, 3 SKIP of 23 steps")


def test_without_the_nvshmem_self_test_pass_the_megakernel_steps_are_skipped_by_name(tmp_path):
    line = "NVSHMEM-SELFTEST: FAIL 4 PEs, NVSHMEM job connectivity 3 is not P2P with atomics"
    done, status = run3(tmp_path, NODE_RUN3_TIMEOUT_S="3", NODE_RUN3_BUDGET_MIN="400",
                        **{**STUBS, "NODE_RUN_SELFTEST": f"echo '{line}'; exit 1"})
    assert [k for k, v in status.items() if v == "SKIP"] == ["dspark", "dspark-k", "dspark-profile", "prefill-skip", "bench", "bench-ep", "profile",
                                                             "ref-l2", "ref-l4", "index-fp4", "bench-tile512", "ref-full",
                                                             "profile-prefetch", "ref-engram"]
    assert status["bench-local"] == "FAIL" and status["collect"] == "PASS" and status["accept"] == "PASS"
    assert f"accept.log {tmp_path}/ref-check/runs/accept-x " in done.stdout  # the PULL line: accept.json's directory
    assert f"STEP 11 bench: SKIP in 0 min (est 25): needs NVSHMEM-SELFTEST: PASS (the P2P-only megakernel traps without " \
           f"P2P atomics); step 2: exit 1; {line}" in done.stdout


def _four_sm90_cards() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    caps = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.split()
    return caps.count("9.0") >= 4


@pytest.mark.skipif(_four_sm90_cards(), reason="needs a device-poor box: four SM90 cards would run the real steps")
def test_unstubbed_setup_and_benches_go_through_node_run_and_fail_by_name_without_cards(tmp_path):
    stubs = {k: "true" for k in STUBS if k not in ("NODE_RUN_SETUP", "NODE_RUN_BENCH", "NODE_RUN_BENCH_LOCAL")}
    stubs["NODE_RUN_SELFTEST"] = STUBS["NODE_RUN_SELFTEST"]  # the benches need its PASS
    done, status = run3(tmp_path, "--cpu", **stubs)
    assert (status["setup"], status["bench"], status["bench-local"]) == ("FAIL", "FAIL", "FAIL")
    lines = {line.split(":")[0]: line for line in done.stdout.splitlines() if " min (est " in line}
    assert "(est 25): exit 1; NODE-RUN four: FAIL T+30 gate: setup exited 1" in lines["STEP 1 setup"]
    assert "(est 25): exit 1; NODE-RUN four: FAIL bench: BENCH-eight-W4A8: FAIL" in lines["STEP 11 bench"]
    assert "(est 25): exit 1; BENCH-eight-W4A8: FAIL" in lines["STEP 21 bench-local"]


def test_run5_runs_its_nine_steps_in_plan_order_with_both_prompt_sets(tmp_path):
    stubs = {**STUBS, "NODE_RUN_ACCEPT": "echo \"DSPARK-ACCEPT: PASS set $ACCEPT_SET\"",
             "NODE_RUN_DSPARK": "echo \"DSPARK-STEP: PASS prompts $DSPARK_PROMPTS\""}
    done, status = run3(tmp_path, "--run5", NODE_RUN3_TIMEOUT_S="3", **stubs)
    assert list(status) == ["setup", "selftest", "rank-cache", "accept", "dspark", "dspark-k", "bench", "ref-engram",
                            "collect"]
    assert "DSPARK-ACCEPT: PASS set all" in done.stdout and "DSPARK-STEP: PASS prompts all" in done.stdout
    assert "STEP 4 accept: T+0, timeout 3 s, est 60 min" in done.stdout
    assert "NODE-RUN3: plan 185 min estimated" in done.stdout
    assert done.stdout.strip().splitlines()[-1].startswith("NODE-RUN3: 9 PASS, 0 FAIL, 0 TIMEOUT, 0 SKIP of 9 steps")
    done = subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "MODEL_DIR": str(tmp_path), "NODE_RUN3_STEPS": "setup bench-tp"})
    assert done.returncode == 1 and "NODE-RUN3: FAIL NODE_RUN3_STEPS names bench-tp, not a step of the plan" in done.stdout


@pytest.mark.parametrize(("budget", "prefill_skip"), [({"NODE_RUN3_BUDGET_MIN": "230"}, "SKIP"), ({"NODE_RUN3_BUDGET_MIN": "247"}, "PASS")])
def test_calib_runs_topology_first_and_the_r1_profile_before_the_gated_prefill_skip(tmp_path, budget, prefill_skip):
    """The full plan puts ref-engram before optional prefill-skip: 198 + 45 + collect's 3 = 246 min.
    Explicit step selection must accept dspark-k and ref-engram, not reject them before topology."""
    stubs = {**STUBS, "NODE_RUN_TOPO": "echo 'NODE-TOPO: PASS 4 GPUs, all 12 peer links NVLink: GPU0 X NV18 NV18 NV18'",
             "NODE_RUN_ALPHA_LL": "echo 'NVSHMEM-ALPHA-LL: SKIP nvshmem-alpha.sh has no --variant ll'",
             "NODE_RUN_ACCEPT": "echo \"DSPARK-ACCEPT: PASS set $ACCEPT_SET\"",
             "NODE_RUN_DSPARK_K": "echo \"DSPARK-K: PASS requested $DSPARK_KS\""}
    steps = "topo setup selftest alpha alpha-ll rank-cache accept dspark dspark-k dspark-profile profile ref-engram prefill-skip collect"
    t0 = str(int(time.time()) - 198 * 60)
    done, status = run3(tmp_path, "--calib", NODE_RUN3_TIMEOUT_S="3", NODE_T0=t0, NODE_RUN3_STEPS=steps,
                        DSPARK_KS="4", **budget, **stubs)
    assert list(status) == steps.split()
    assert status["dspark-k"] == status["ref-engram"] == "PASS"
    assert "DSPARK-K: PASS requested 4" in done.stdout
    assert status["alpha-ll"] == "SKIP" and status["prefill-skip"] == prefill_skip
    assert f"budget T+{budget['NODE_RUN3_BUDGET_MIN']}" in done.stdout
    assert "DSPARK-ACCEPT: PASS set all" in done.stdout and "STEP 7 accept: T+198, timeout 3 s, est 60 min" in done.stdout
    assert "NODE-RUN3: plan 246 min estimated with the budget-gated prefill-skip" in done.stdout


def test_real_setup_uses_the_adaptive_ceiling_not_the_old_35_minute_cap(tmp_path):
    done, status = run3(tmp_path, NODE_RUN3_STEPS="setup", NODE_T0=str(int(time.time()) - 30 * 60 + 6),
                        NODE_RUN_DOWNLOAD="sleep 8; exit 7", NODE_RUN_BOOTSTRAP="true", DOWNLOAD_RATE_S="1",
                        NODE_RUN_RX="echo $(( $(date +%s%N) / 100 * 14 ))", NODE_SETUP_MAX_MIN="100")
    assert status == {"setup": "FAIL"}
    assert "outer ceiling T+100 min + 30 s" in done.stdout
    line = next(s for s in done.stdout.splitlines() if s.startswith("STEP 1 setup: T+"))
    assert int(line.split("timeout ")[1].split()[0]) > 35 * 60
    assert "SETUP download: FAIL, see " in done.stdout and "rate " in done.stdout


def test_explicit_outer_setup_cap_still_kills_the_download_group(tmp_path):
    pid = tmp_path / "download.pid"
    done, status = run3(tmp_path, NODE_RUN3_STEPS="setup", NODE_RUN3_TIMEOUT_S="4",
                        NODE_RUN_DOWNLOAD=f"sleep 60 & echo $! > {pid}; wait", NODE_RUN_BOOTSTRAP="true",
                        DOWNLOAD_RATE_S="1", NODE_RUN_RX="echo $(( $(date +%s%N) / 100 * 14 ))")
    assert status == {"setup": "TIMEOUT"} and "killed after 4 s" in done.stdout
    assert "rate 1" in done.stdout
    proc = Path(f"/proc/{pid.read_text().strip()}/stat")
    assert not proc.exists() or proc.read_text().split()[2] == "Z"


def test_calib_ends_at_a_failed_topology_before_setup(tmp_path):
    stubs = {**STUBS, "NODE_RUN_TOPO": "echo 'NODE-TOPO: FAIL 8 of 12 peer links not NVLink: GPU0 X NV18 SYS SYS'; exit 1"}
    done, status = run3(tmp_path, "--calib", NODE_RUN3_TIMEOUT_S="3", **stubs)
    assert status == {"topo": "FAIL"}
    assert "NODE-RUN3: topo FAIL: the plan ends here, before setup; destroy the instance" in done.stdout


@pytest.mark.parametrize(("links", "verdict"), [
    ("NV18", "NODE-TOPO: PASS 4 GPUs, all 12 peer links NVLink: GPU0 X NV18 NV18 NV18 | GPU1 NV18 X NV18 NV18 | "
             "GPU2 NV18 NV18 X NV18 | GPU3 NV18 NV18 NV18 X"),
    ("pairs", "NODE-TOPO: FAIL 8 of 12 peer links not NVLink: GPU0 X NV18 SYS SYS | GPU1 NV18 X SYS SYS | "
              "GPU2 SYS SYS X NV18 | GPU3 SYS SYS NV18 X — destroy the instance"),
])
def test_node_topo_reads_the_gpu_block_of_topo_m(tmp_path, links, verdict):
    rows = [["X" if i == j else ("NV18" if links == "NV18" or i // 2 == j // 2 else "SYS") for j in range(4)]
            for i in range(4)]
    topo = "\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\n" + "\n".join(
        f"GPU{i}\t" + "\t".join(row) + "\t0-95\t0" for i, row in enumerate(rows))
    (tmp_path / "bin").mkdir()
    smi = tmp_path / "bin" / "nvidia-smi"
    smi.write_text(f'#!/bin/bash\nprintf "%s\\n" "{topo}"\n')
    smi.chmod(0o755)
    done = subprocess.run(["bash", str(ROOT / "scripts/node-topo.sh")], capture_output=True, text=True, timeout=30,
                          env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})
    assert done.stdout.strip().splitlines()[-1] == verdict
    assert done.returncode == (0 if links == "NV18" else 1)

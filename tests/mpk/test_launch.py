"""The launch guards of docs/reports/launch-readiness.md, with no device, no rental call and no network."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUARD = [sys.executable, "-m", "scripts.launch_guard"]


def guard(*args, env=None):
    return subprocess.run([*GUARD, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env={**os.environ, **(env or {})})


def rows(out):
    return {line.split(":", 1)[0]: line for line in out.splitlines() if line.startswith(("OK ", "FAIL "))}


@pytest.mark.parametrize("stage, dollars", [("single", "7.58"), ("eight", "106.06")])
def test_the_envelope_is_minutes_times_the_measured_rate(stage, dollars):
    done = guard("envelope", stage)
    assert done.returncode == 0 and f"= ${dollars};" in done.stdout and "abort at T+" in done.stdout


def test_credit_refuses_below_the_envelope_and_the_blocked_stages_at_any_balance():
    assert guard("credit", "eight", "--balance", "0").returncode == 1
    short = guard("credit", "eight", "--balance", "132.56")
    assert short.returncode == 1 and "need $132.57" in short.stdout
    assert guard("credit", "eight", "--balance", "132.57").returncode == 0
    assert guard("credit", "single", env={"LAUNCH_BALANCE_USD": "9.47"}).returncode == 0
    # single-real has a device command since single_card load-only: refused only below its envelope
    for stage, need in (("single-real", "6.19"), ("four", "64.81")):
        short = guard("credit", stage, "--balance", f"{float(need) - 0.01:.2f}")
        assert short.returncode == 1 and f"need ${need}" in short.stdout and "OK stage:" in short.stdout
        assert guard("credit", stage, "--balance", need).returncode == 0
    done = guard("credit", "dspark", "--balance", "1000000")
    assert done.returncode == 1 and "FAIL stage:" in done.stdout and "REFUSED" in done.stdout


def test_convert_is_skipped_on_the_release_and_demanded_for_a_bf16_checkpoint(tmp_path):
    from superinfer.mpk.builders import weights

    for src in ("release", ROOT / "docs/reports/artifacts/v41-w4a8-dry-run-manifest.json"):
        done = guard("convert", src)
        assert done.returncode == 0 and "0 requantised: already W4A8" in done.stdout, done.stdout
    weights.write_synthetic(tmp_path / "packed", layers=2, experts=8, tiny=True, quant="packed")
    weights.write_synthetic(tmp_path / "widened", layers=2, experts=8, tiny=True, quant="widened")
    assert guard("convert", tmp_path / "packed").returncode == 0
    done = guard("convert", tmp_path / "widened")
    assert done.returncode == 1 and "need requantisation" in done.stdout


def _device_run(tmp_path, *, tamper=None, verdict=None):
    """A run directory shaped like a device PASS, its metrics produced by the same functions as measure()."""
    from superinfer.mpk.adapters.mirage import single_card as sc

    p = sc.PROTOCOL
    timelines = [[[0.0, -1]] + [[19.3 + 0.0095 * i + 0.0001 * rep, p.prompt + i] for i in range(p.out)]
                 for rep in range(p.reps)]
    metrics = sc.report_metrics([sc.stats(t, p.prompt, p.out) for t in timelines], p)
    report = {"protocol": sc.asdict(p), "commit": "a" * 40, "measured_on": "device", "device": "NVIDIA H200",
              "runtime": "mirage", "weights": "w4a8", "world": 1, "deterministic": True, "drift": [],
              "out_lengths": [p.out] * p.reps, "peak_hbm_bytes": 62_830_000_000, "timelines_s": timelines, **metrics}
    report.update(tamper or {})
    run = tmp_path / "run"
    run.mkdir()
    (run / "report.jsonl").write_text(json.dumps(report) + "\n")
    verdict = verdict or (f"BENCH-W4A8: PASS mpk/mirage bf16 activations, w4a8 weights, in {p.prompt} out {p.out}: "
                          f"ttft {report['ttft_ms']} ms, itl p50 {report['itl_p50_ms']} ... [layout (1, 1, 1)]; "
                          "layouts (1, 1, 1)")
    (run / "console.txt").write_text(f"REPORT ...\n{verdict}\n")
    return run, report


def test_evidence_is_green_only_when_the_numbers_recompute_from_the_timelines(tmp_path):
    run, report = _device_run(tmp_path)
    done = guard("evidence", "single", run)
    assert done.returncode == 0, done.stdout
    assert done.stdout.splitlines()[-1].startswith(f"LAUNCH-EVIDENCE single: GREEN commit={'a' * 40} "
                                                   f"decode={report['decode_tok_s']} tok/s")
    for tamper, name in ([{"decode_tok_s": report["decode_tok_s"] + 1}, "re-derive"], [{"commit": None}, "commit"],
                         [{"deterministic": False}, "determinism"], [{"timelines_s": None}, "re-derive"],
                         [{"measured_on": "cpu"}, "device"]):
        shutil.rmtree(run)
        run, _ = _device_run(tmp_path, tamper=tamper)
        done = guard("evidence", "single", run)
        assert done.returncode == 1 and rows(done.stdout)[f"FAIL {name}"], (tamper, done.stdout)


def test_the_first_h200_run_is_not_evidence():
    # docs/reports/artifacts/h200-w4a8-20261026T140140Z: commit null, deterministic false, no timelines
    done = guard("evidence", "single", ROOT / "docs/reports/artifacts/h200-w4a8-20261026T140140Z")
    assert done.returncode == 1
    for name in ("verdict", "commit", "determinism", "re-derive"):
        assert f"FAIL {name}" in rows(done.stdout), done.stdout


# --- preflight-node.sh, with stub tools in front of PATH --------------------------------------------------------
def _stubs(tmp_path, gpus=8, cc="9.0"):
    bin_ = tmp_path / "bin"
    bin_.mkdir(parents=True)
    topo = "\n".join(f"GPU{i}\t" + "\t".join("X" if i == j else "NV18" for j in range(8)) + "\t0-95\t0" for i in range(8))
    scripts = {
        "nvidia-smi": f'[ "$1" = topo ] && {{ printf "%s\\n" "{topo}"; exit 0; }}\n'
                      f'for i in $(seq {gpus}); do echo "{cc}, 143771"; done',
        "mpirun": 'echo "mpirun (Open MPI) 4.1.6"', "uv": "exit 0",
        "cmake": 'echo "cmake version 3.31.6"', "g++-14": 'echo 14'}
    for name, body in scripts.items():
        (bin_ / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_ / name).chmod(0o755)
    cuda = tmp_path / "cuda/bin"
    cuda.mkdir(parents=True)
    (cuda / "nvcc").write_text("#!/bin/bash\necho 'Cuda compilation tools, release 12.8, V12.8.93'\n")
    (cuda / "nvcc").chmod(0o755)
    return {"PATH": f"{bin_}:{os.environ['PATH']}", "CUDA_HOME": str(tmp_path / "cuda"), "MODEL_DIR": str(tmp_path),
            "TMPDIR": str(tmp_path / "tmp"), "PY": sys.executable, "UV": "uv", "CMAKE": "cmake"}


def node(stage, env, *flags):
    return subprocess.run(["bash", str(ROOT / "scripts/preflight-node.sh"), stage, *flags], cwd=ROOT, capture_output=True,
                          text=True, timeout=120, env={**os.environ, **env})


def test_node_preflight_rows_pass_on_a_node_shaped_environment(tmp_path):
    done = node("single", _stubs(tmp_path, gpus=1))
    got = rows(done.stdout)
    for name in ("python", "tools", "tmpdir", "gpus", "source"):
        assert f"OK {name}" in got, done.stdout
    assert done.stdout.splitlines()[-1].startswith("PREFLIGHT-NODE single: ")
    eight = rows(node("eight", _stubs(tmp_path / "8", gpus=8)).stdout)
    assert "OK fabric" in eight and "OK gpus" in eight


@pytest.mark.parametrize("change, failed", [
    ({"TMPDIR": "/nonexistent-disk/tmp"}, "tmpdir"),             # the nvcc 'Could not open output file' node
    ({"PY": "/usr/bin/false"}, "python"),                        # no 3.12 interpreter
    ({"CUDA_HOME": "/nonexistent-cuda"}, "tools"),
])
def test_node_preflight_names_each_environment_failure(tmp_path, change, failed):
    done = node("single", {**_stubs(tmp_path, gpus=1), **change})
    assert done.returncode == 1 and f"FAIL {failed}" in rows(done.stdout), done.stdout
    assert done.stdout.splitlines()[-1].startswith(f"PREFLIGHT-NODE single: FAIL ") and f"{failed}: " in done.stdout.splitlines()[-1]


def test_node_preflight_refuses_the_wrong_instance_for_eight(tmp_path):
    env = _stubs(tmp_path, gpus=4, cc="8.9")
    (tmp_path / "bin/mpirun").unlink()
    got = rows(node("eight", env).stdout)
    assert "FAIL gpus" in got and "FAIL mpi" in got


def test_desktop_preflight_refuses_to_rent_without_credit(tmp_path):
    done = subprocess.run(["bash", str(ROOT / "scripts/preflight-desktop.sh"), "eight"], cwd=ROOT, capture_output=True,
                          text=True, timeout=300,
                          env={**os.environ, "PREFLIGHT_GATE": "echo 'GATE: PASS at 0000000 in 1 s'",
                               "LAUNCH_BALANCE_USD": "0", "RUNS": str(tmp_path / "runs")})
    got = rows(done.stdout)
    assert "OK tests" in got and "OK convert" in got and "OK rehearsal" in got, done.stdout
    assert "FAIL credit" in got
    assert done.returncode == 1 and done.stdout.splitlines()[-1] == "PREFLIGHT-DESKTOP eight: FAIL"


# --- the six failures of 2026-10-27, each produced on purpose (docs/reports/preflight-failure-modes.md) ----------
def test_mode_tmpdir_on_a_disk_the_node_does_not_have(tmp_path):
    done = node("single", {**_stubs(tmp_path, gpus=1), "TMPDIR": "/nonexistent-data/tmp"})
    assert rows(done.stdout)["FAIL tmpdir"].startswith("FAIL tmpdir: TMPDIR=/nonexistent-data/tmp is not writable")
    assert done.returncode == 1


def test_mode_tmpdir_pinned_by_a_stage_script(tmp_path):
    env = _stubs(tmp_path, gpus=1)
    assert "OK tmpdir-pins" in rows(node("single", env).stdout)  # the tree as committed
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "bench-eight-w4a8.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\nexport TMPDIR=/data/tmp\n")
    done = node("single", {**env, "PREFLIGHT_SCRIPTS": str(scripts)})
    assert "bench-eight-w4a8.sh:3:export TMPDIR=/data/tmp" in rows(done.stdout)["FAIL tmpdir-pins"]
    assert done.returncode == 1


def _shadow(tmp_path, module, body):
    """A PYTHONPATH entry whose `module` shadows the installed one: a node venv without it, or at another version."""
    path = tmp_path / "shadow"
    (path / module).mkdir(parents=True, exist_ok=True)
    (path / module / "__init__.py").write_text(body)
    return {"PYTHONPATH": str(path)}


def test_mode_mpirun_missing(tmp_path):
    done = node("eight", {**_stubs(tmp_path), "MPIRUN": str(tmp_path / "no-mpirun")})
    assert "mpirun 'missing'" in rows(done.stdout)["FAIL mpi"] and done.returncode == 1


def test_mode_mpi4py_missing(tmp_path):
    env = {**_stubs(tmp_path), **_shadow(tmp_path, "mpi4py", "raise ImportError('no mpi4py on this node')\n")}
    done = node("eight", env)
    got = rows(done.stdout)["FAIL mpi"]
    assert "mpirun 'mpirun (Open MPI) 4.1.6'" in got and "mpi4py 'missing'" in got and done.returncode == 1


def _runtime(tmp_path, *, core=True, linked="4.16", shipped=True):
    """A runtime package dir: _native/core.so naming libz3.so.<linked> (as its DT_NEEDED string), and that lib."""
    rt = tmp_path / "runtime"
    (rt / "_native/lib").mkdir(parents=True)
    if core:
        (rt / "_native/core.cpython-312-x86_64-linux-gnu.so").write_bytes(b"\x7fELF\0libz3.so." + linked.encode() + b"\0")
    if shipped:
        (rt / f"_native/lib/libz3.so.{linked}").write_bytes(b"\x7fELF")
    return {"MIRAGE_RT": str(rt)}


def test_mode_z3_415_against_a_core_that_links_416(tmp_path):
    env = {**_stubs(tmp_path, gpus=1), **_shadow(tmp_path, "z3", "def get_version_string():\n    return '4.15.3.0'\n")}
    done = node("single", env)
    assert "z3 4.15.3.0" in rows(done.stdout)["FAIL python-deps"]
    assert "the core links libz3.so.4.16 — uv pip install z3-solver==4.16.0.0" in rows(done.stdout)["FAIL python-deps"]
    done = node("single", {**env, **_runtime(tmp_path)}, "--built")
    assert "links libz3.so.4.16, python imports z3 4.15.3.0" in rows(done.stdout)["FAIL core"]
    assert done.returncode == 1


def test_mode_core_so_absent_from_the_package(tmp_path):
    env = _stubs(tmp_path, gpus=1)
    done = node("single", {**env, **_runtime(tmp_path / "a", core=False)}, "--built")
    assert "/_native/core.cpython-*.so — bash scripts/build-mirage-native.sh" in rows(done.stdout)["FAIL core"]
    done = node("single", {**env, **_runtime(tmp_path / "b", shipped=False)}, "--built")
    assert "links libz3.so.4.16, absent from" in rows(done.stdout)["FAIL core"]
    z3 = subprocess.run([sys.executable, "-c", "import z3; print(z3.get_version_string())"], capture_output=True,
                        text=True).stdout.strip()
    linked = ".".join(z3.split(".")[:2])
    done = node("single", {**env, **_runtime(tmp_path / "c", linked=linked)}, "--built")
    assert f"OK core: core.cpython-312-x86_64-linux-gnu.so links libz3.so.{linked}" in done.stdout, done.stdout


def test_mode_rank_cache_inside_the_snapshot(tmp_path):
    env = {**_stubs(tmp_path), "W4A8_LOCAL_DIR": str(tmp_path / "src")}
    for cache in (tmp_path / "src", tmp_path / "src/rank-cache"):
        got = rows(node("eight", {**env, "RANK_CACHE": str(cache)}).stdout)
        assert f"FAIL snapshot: RANK_CACHE {cache} is inside W4A8_LOCAL_DIR {tmp_path / 'src'}" in got["FAIL snapshot"]
    assert "OK snapshot" in rows(node("eight", {**env, "RANK_CACHE": str(tmp_path / "rank-cache")}).stdout)
    unset = {k: v for k, v in env.items() if k != "W4A8_LOCAL_DIR"}
    got = rows(subprocess.run(["bash", str(ROOT / "scripts/preflight-node.sh"), "eight"], cwd=ROOT, capture_output=True,
                              text=True, timeout=120,
                              env={k: v for k, v in {**os.environ, **unset}.items() if k != "W4A8_LOCAL_DIR"}).stdout)
    assert "FAIL snapshot: W4A8_LOCAL_DIR unset" in got["FAIL snapshot"]


def desktop(stage, rehearsal, tmp_path):
    return subprocess.run(["bash", str(ROOT / "scripts/preflight-desktop.sh"), stage], cwd=ROOT, capture_output=True,
                          text=True, timeout=300,
                          env={**os.environ, "PREFLIGHT_GATE": "echo 'GATE: PASS at 0000000 in 1 s'",
                               "PREFLIGHT_REHEARSAL": rehearsal, "LAUNCH_BALANCE_USD": "1000",
                               "RUNS": str(tmp_path / "runs")})


STALE = "BENCH-W4A8: DRY-RUN PASS mpk/cpu ... ttft 9.1 ms [layout (8, 8, 8)]; layouts (1, 1, 1), (8, 8, 8)"
FRESH = "BENCH-W4A8: DRY-RUN PASS mpk/cpu ... ttft 9.1 ms [layout (1, 1, 1)]; layouts (1, 1, 1)"


@pytest.mark.parametrize("rehearsal, ok", [
    (f"echo '{FRESH}'", True),
    (f"echo '{STALE}'", False),                                                  # the eight-card numbers
    ("echo 'BENCH-W4A8: DRY-RUN PASS mpk/cpu ... ttft 9.1 ms; layouts (1, 1, 1)'", False),  # code before ffb0643
    (f"echo '{FRESH}'; echo 'BENCH-W4A8: FAIL RuntimeError: boom'", False),     # a verdict that is not the last line
])
def test_mode_stale_layout_verdict_in_the_desktop_rehearsal(tmp_path, rehearsal, ok):
    got = rows(desktop("single", rehearsal, tmp_path).stdout)
    if ok:
        assert "OK rehearsal" in got, got
    else:
        assert got["FAIL rehearsal"].startswith("FAIL rehearsal: exit 0; last line BENCH-W4A8: "), got


def test_mode_stale_layout_verdict_as_evidence(tmp_path):
    run, report = _device_run(tmp_path, verdict=f"BENCH-W4A8: PASS mpk/mirage ... ttft {19300.0} ms ... "
                                                "[layout (8, 8, 8)]; layouts (1, 1, 1), (8, 8, 8)")
    done = guard("evidence", "single", run)
    got = rows(done.stdout)["FAIL layout"]
    assert "no [layout (1, 1, 1)] in the BENCH-W4A8 line" in got and f"report.jsonl's {report['ttft_ms']} ms" in got
    assert done.returncode == 1 and done.stdout.splitlines()[-1] == "LAUNCH-EVIDENCE single: NOT GREEN"


@pytest.mark.parametrize("ttft, verdict_ttft, ok", [
    (19335.600000000002, "19335.600000000002", True),  # repr, as summary() and json.dumps print it
    (19335.600000000002, "19335.6", False),            # a different float, though it reads the same
    (19335.6, "19335.60", True),                        # the same float, written another way
])
def test_the_layout_row_compares_ttft_as_a_number(tmp_path, ttft, verdict_ttft, ok):
    run, _ = _device_run(tmp_path, tamper={"ttft_ms": ttft},
                         verdict=f"BENCH-W4A8: PASS mpk/mirage ... ttft {verdict_ttft} ms ... [layout (1, 1, 1)]; layouts (1, 1, 1)")
    got = rows(guard("evidence", "single", run).stdout)
    assert ("OK layout" in got) is ok and ("FAIL layout" in got) is not ok, got


# --- merge-branch.sh, in a scratch repository -------------------------------------------------------------------
def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    git(r, "config", "user.email", "t@t")
    git(r, "config", "user.name", "t")
    (r / "docs").mkdir()
    shutil.copy(ROOT / "docs/owners.tsv", r / "docs/owners.tsv")
    (r / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/merge-branch.sh", r / "scripts/merge-branch.sh")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "base")
    git(r, "checkout", "-q", "--detach")  # main is checked out nowhere: the ref moves atomically
    return r


def merge(repo, branch, owner):
    return subprocess.run(["bash", "scripts/merge-branch.sh", branch, owner], cwd=repo, capture_output=True, text=True)


def change(repo, branch, path, start="main"):
    git(repo, "checkout", "-q", "-B", branch, start)
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(branch + "\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", branch)
    git(repo, "checkout", "-q", "--detach")


@pytest.mark.portable
def test_a_missing_branch_is_an_error_not_a_merge(repo):
    done = merge(repo, "spec", "bench")
    assert done.returncode == 1 and done.stdout.startswith("MERGE FAIL spec: no local branch")


@pytest.mark.portable
def test_zero_ahead_is_a_noop_with_its_own_exit_code(repo):
    git(repo, "branch", "spent", "main")
    done = merge(repo, "spent", "bench")
    assert done.returncode == 3 and done.stdout.startswith("MERGE NOOP spent")


@pytest.mark.portable
def test_the_owner_merges_its_region_fast_forward(repo):
    change(repo, "w1", "superinfer/mpk/adapters/mirage/single_card.py")
    done = merge(repo, "w1", "bench")
    assert done.returncode == 0 and done.stdout.startswith("MERGED w1: 1 commit(s)")
    assert git(repo, "rev-parse", "main") == git(repo, "rev-parse", "w1")


@pytest.mark.portable
def test_another_owners_region_and_a_stale_base_are_refused(repo):
    change(repo, "w2", "scripts/bench-w4a8.sh")
    done = merge(repo, "w2", "eight")
    assert done.returncode == 1 and "scripts/bench-w4a8.sh (bench)" in done.stdout
    change(repo, "w3", "docs/reports/x.md")
    change(repo, "w4", "docs/reports/y.md")
    assert merge(repo, "w3", "eight").returncode == 0
    done = merge(repo, "w4", "eight")  # forked before w3 landed
    assert done.returncode == 1 and "not rebased" in done.stdout


@pytest.mark.portable
def test_a_frozen_main_merges_nothing(repo):
    change(repo, "freeze", "FREEZE")
    git(repo, "update-ref", "refs/heads/main", "freeze")
    change(repo, "w5", "docs/reports/z.md")
    done = merge(repo, "w5", "eight")
    assert done.returncode == 1 and "is frozen: freeze" in done.stdout


def test_the_snapshot_already_on_the_disk_counts_toward_the_disk_row(tmp_path):
    env = {**_stubs(tmp_path), "W4A8_LOCAL_DIR": str(tmp_path / "src")}
    (tmp_path / "src").mkdir()
    free = shutil.disk_usage(tmp_path).free // 1024 ** 3
    shard = tmp_path / "src/model-00001-of-00048.safetensors"
    with shard.open("wb") as f:  # sparse: the apparent size is what the download leaves, without the blocks
        f.truncate(max(540 - free, 0) * 1024 ** 3)
    assert "OK disk" in rows(node("four", env).stdout)
    with shard.open("r+b") as f:  # a snapshot short of what the free space can take
        f.truncate(max(540 - free - 10, 0) * 1024 ** 3)
    got = rows(node("four", env).stdout)
    if free < 530:
        assert f"already in {tmp_path / 'src'}, so {free + 10} more) — rent a larger disk" in got["FAIL disk"]


def test_evidence_refuses_a_diagnostic_run(tmp_path):
    run, _ = _device_run(tmp_path)
    console = run / "console.txt"
    console.write_text("DIAG non-faithful diagnostic: layers 4 of 40, hc off\n" + console.read_text())
    done = guard("evidence", "single", run)
    assert done.returncode == 1 and done.stdout.splitlines()[-1] == "LAUNCH-EVIDENCE single: NOT GREEN"
    assert "a diagnostic configuration is never evidence" in rows(done.stdout)["FAIL faithful"]

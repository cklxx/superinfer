"""ROUTER-DEVICE-CHECK: the V4.1 MoE router (v41_router_topk) on a CUDA device at R = 1, 5, 8 rows.

    python -m superinfer.mpk.adapters.mirage.router_device_check [--baseline REF] [--time]

Builds router_device_harness.cu (runtime/tasks/hopper/v41_router_topk_hopper.cuh) for the local card at the release's
shape (384 experts, top 6, logits stride 384, routed_scaling_factor from the config) and runs one task over R rows of
seeded logits and correction bias, at 256 threads (the Hopper worker) and with fewer warps than rows (the rows wrap).
Each case is checked against a float64 replica of builders/v41_moe.py route_tokens' sqrtsoftplus / noaux_tc routing
on the same bf16 logits:
  ids      the TOPK picks of every row equal the CPU's (ties to the lower expert id), unless the CPU's TOPK-th and
           next choices differ by less than 1e-6 (a near tie fp32 may order either way; counted, not failed)
  weights  within 1e-5 of the CPU's (relative to the routed scaling factor)
  map      indices [experts, R] holds slot + 1 at each pick and 0 elsewhere; active lists the picked ids ascending,
           the count last, zeros past it
The tie case makes whole rows of equal logits and bias, so every pick is a tie.

`--baseline REF` builds the same harness against REF's header (`git show REF:...`) and runs every case on it with the
same inputs: weights, indices and active must be bit-identical (a change that keeps the arithmetic, e.g. the row
layout). `--time` prints `ROUTER-TASK-TIME R <r>: <cycles> cycles` per R (clock64 of one warm task, thread 0), for this
tree and the baseline. Last line `ROUTER-DEVICE-CHECK: PASS|FAIL`, or `ROUTER-DEVICE-CHECK: SKIP <why>` without nvcc or
a device. The task is SIMT only, so an SM89 card runs it.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from superinfer.mpk.adapters.mirage.hc_device_check import RELEASE, TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "router_device_harness.cu"
HEADER = "superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_router_topk_hopper.cuh"
EXPERTS, TOPK, STRIDE = 384, 6, 384  # wire's v41_router_topk_hopper_impl<bfloat16, 384, 6, 384>


@dataclass(frozen=True)
class Case:
    name: str
    rows: int
    threads: int
    tie: bool = False


CASES = (Case("R 1", 1, 256), Case("R 5", 5, 256), Case("R 8", 8, 256), Case("R 8, 4 warps (rows wrap)", 8, 128),
         Case("R 5, 1 warp", 5, 32), Case("R 8, all ties", 8, 256, tie=True))


def build(compiler: str, arch: str, out: Path, tasks: Path = TASKS) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{tasks / 'hopper'}", f"-I{tasks / 'common'}",
           f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}", f"-DROUTER_EXPERTS={EXPERTS}",
           f"-DROUTER_TOPK={TOPK}", f"-DROUTER_STRIDE={STRIDE}", str(HARNESS), "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.router_run.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_float, ctypes.c_int,
                                                                       ctypes.POINTER(ctypes.c_longlong)]
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def inputs(case: Case, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    if case.tie:
        logits = torch.full((case.rows, STRIDE), 0.5).bfloat16()
        return logits, torch.zeros(EXPERTS)
    return (2 * torch.randn(case.rows, STRIDE, generator=g)).bfloat16(), 0.1 * torch.randn(EXPERTS, generator=g)


def run(lib: ctypes.CDLL, case: Case, logits: torch.Tensor, bias: torch.Tensor, scale: float,
        reps: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    weights = torch.full((case.rows, TOPK), -1.0)
    indices = torch.full((EXPERTS, case.rows), -1, dtype=torch.int32)
    active = torch.full((EXPERTS + 1,), -1, dtype=torch.int32)
    cycles = ctypes.c_longlong(0)
    rc = lib.router_run(case.threads, _p(logits), _p(bias), _p(weights), _p(indices), _p(active), case.rows,
                        scale, reps, ctypes.byref(cycles))
    if rc != 0:
        raise RuntimeError(f"router_run({case.name}): CUDA error {rc}")
    return weights, indices, active, cycles.value


def reference(logits: torch.Tensor, bias: torch.Tensor, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """route_tokens' sqrtsoftplus / noaux_tc on the bf16 logits, float64: (ids [R, TOPK], weights, choice)."""
    x = logits[:, :EXPERTS].double().numpy()
    score = np.sqrt(np.logaddexp(0.0, x))
    choice = score + bias.double().numpy()
    ids = np.argsort(-choice, axis=1, kind="stable")[:, :TOPK]
    w = np.take_along_axis(score, ids, axis=1)
    sums = w.sum(axis=1, keepdims=True)
    return ids, np.divide(w, sums, out=np.zeros_like(w), where=sums != 0) * scale, choice


def check(lib: ctypes.CDLL, case: Case, scale: float, g: torch.Generator) -> tuple[bool, str, list[torch.Tensor]]:
    logits, bias = inputs(case, g)
    weights, indices, active, _ = run(lib, case, logits, bias, scale)
    ids, want, choice = reference(logits, bias, scale)
    got_ids = np.zeros((case.rows, TOPK), dtype=np.int64)
    rows_map = indices.numpy()
    map_ok = True
    for r in range(case.rows):
        col = rows_map[:, r]
        picked = np.flatnonzero(col)
        map_ok &= len(picked) == TOPK and sorted(col[picked].tolist()) == list(range(1, TOPK + 1))
        for e in picked:
            got_ids[r, col[e] - 1] = e
    used = np.flatnonzero((rows_map != 0).any(axis=1))
    act = active.numpy()
    map_ok &= act[EXPERTS] == len(used) and (act[:len(used)] == used).all() and (act[len(used):EXPERTS] == 0).all()
    near = 0
    ids_ok = True
    for r in range(case.rows):
        if (got_ids[r] == ids[r]).all():
            continue
        top = np.sort(choice[r])[::-1]
        if 0 < top[TOPK - 1] - top[TOPK] < 1e-6:  # an exact tie (equal inputs) has one answer: the lower id
            near += 1
        else:
            ids_ok = False
    diff = float(np.abs(weights.double().numpy() - want).max())
    ok = ids_ok and map_ok and diff <= 1e-5 * scale
    line = (f"ids {'ok' if ids_ok else 'MISMATCH'}{f' ({near} near-tie rows)' if near else ''}; weights max |d| "
            f"{diff:.2e}; map {'ok' if map_ok else 'WRONG'}")
    return ok, line, [weights, indices, active]


def timing(lib: ctypes.CDLL, scale: float, g: torch.Generator, label: str) -> list[str]:
    lines = []
    for rows in (1, 5, 8):
        case = Case(f"R {rows}", rows, 256)
        logits, bias = inputs(case, g)
        run(lib, case, logits, bias, scale, reps=20)
        lines.append(f"ROUTER-TASK-TIME R {rows}: {run(lib, case, logits, bias, scale, reps=20)[3]} cycles ({label})")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=RELEASE, help="config.json: routed_scaling_factor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", help="also run every case at this git ref's header: outputs bit-identical")
    p.add_argument("--time", action="store_true", help="clock64 cycles of one warm task at R = 1, 5, 8")
    a = p.parse_args(argv)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"ROUTER-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    cfg = json.loads(a.config.read_text())
    scale = float(cfg.get("text_config", cfg)["routed_scaling_factor"])
    ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="router-device-check.") as tmp:
            lib = build(compiler, arch, Path(tmp) / "harness.so")
            print(f"ROUTER-DEVICE-CHECK: sm_{arch}; {EXPERTS} experts, top {TOPK}, logits stride {STRIDE}, "
                  f"routed_scaling_factor {scale:g}")
            g = torch.Generator().manual_seed(a.seed)
            ours = []
            for case in CASES:
                good, line, outs = check(lib, case, scale, g)
                ok &= good
                ours += outs
                print(f"ROUTER-DEVICE-CHECK {case.name} ({case.threads} threads): {'ok' if good else 'FAIL'} {line}")
            if a.time:
                print("\n".join(timing(lib, scale, torch.Generator().manual_seed(a.seed), "this tree")))
            if a.baseline:
                base = Path(tmp) / "base"
                shutil.copytree(TASKS / "common", base / "common")
                (base / "hopper").mkdir()
                (base / "hopper" / Path(HEADER).name).write_bytes(subprocess.run(
                    ["git", "show", f"{a.baseline}:{HEADER}"], check=True, capture_output=True,
                    cwd=HERE.parents[3]).stdout)
                old = build(compiler, arch, Path(tmp) / "base.so", tasks=base)
                g = torch.Generator().manual_seed(a.seed)
                theirs = []
                for case in CASES:
                    logits, bias = inputs(case, g)
                    theirs += list(run(old, case, logits, bias, scale)[:3])
                same = sum(bool((x.view(torch.int32) == y.view(torch.int32)).all())
                           for x, y in zip(ours, theirs, strict=False))
                exact = same == len(ours) == len(theirs)
                ok &= exact
                print(f"ROUTER-DEVICE-CHECK bit-exact vs {a.baseline}: {same} of {len(ours)} case outputs identical "
                      f"({'ok' if exact else 'FAIL'})")
                if a.time:
                    base_g = torch.Generator().manual_seed(a.seed)
                    print("\n".join(timing(old, scale, base_g, f"baseline {a.baseline}")))
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"ROUTER-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"ROUTER-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases at R 1, 5, 8: v41_router_topk's picks, "
          f"weights and routing map against the float64 sqrtsoftplus / noaux_tc reference")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

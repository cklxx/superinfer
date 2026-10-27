"""GATE-DEVICE-CHECK: the V4.1 router gate on v41_linear_bf16 (patch 0043) on a CUDA device at R = 1, 4, 5, 8.

    python -m superinfer.mpk.adapters.mirage.gate_device_check [--threads 256]

Builds gate_device_harness.cu (runtime/tasks/hopper/v41_linear_bf16_hopper.cuh) for the local card at the release's
gate shape (BF16 [384, 5120]) and runs wire's grid (384 / ROWS tasks of ROWS weight rows: 4, MPK_ROUTER_GATE=bf16, or
8, bf16x8) over seeded bf16 inputs, against adapters/cpu/runtime.py's `_matmul` (a BF16 GEMM, float32 out) on the same
inputs. A live row matches within one BF16 ulp of its largest |logit| (2^-7 max |want|); a row past num_tokens stays
untouched. The device sums run in another order than linear_swapAB's and the CPU's, so they are not bit-identical to
either: the bound is the BF16 output's.

Prints one line per case and `GATE-DEVICE-CHECK: PASS|FAIL`, or `GATE-DEVICE-CHECK: SKIP <why>`
without nvcc or a device. The task is SIMT only, so an SM89 card runs it.
"""

from __future__ import annotations

import argparse
import ctypes
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from superinfer.mpk.adapters.cpu.runtime import _matmul
from superinfer.mpk.adapters.mirage.hc_device_check import TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "gate_device_harness.cu"
N, K = 384, 5120  # the release's gate.weight [n_routed_experts, hidden]
SENTINEL = 1234.0  # a dead row's output before the task: it must stay


@dataclass(frozen=True)
class Case:
    name: str
    rows: int  # R, the plan's rows (the task's BATCH)
    live: int  # num_tokens this step
    task_rows: int = 4  # weight rows a task (wire.ROUTER_GATE)


CASES = (Case("R 1", 1, 1), Case("R 1, 8-row tasks", 1, 1, 8), Case("R 4", 4, 4), Case("R 5", 5, 5),
         Case("R 8", 8, 8), Case("R 8, 3 live", 8, 3), Case("R 8, 1 live (a decode step), 8-row tasks", 8, 1, 8))


def build(compiler: str, arch: str, out: Path) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{TASKS / 'hopper'}", f"-DGATE_N={N}", f"-DGATE_K={K}",
           str(HARNESS), "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.gate_run.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
    return lib


def run(lib: ctypes.CDLL, case: Case, x: torch.Tensor, w: torch.Tensor, threads: int) -> torch.Tensor:
    out = torch.full((case.rows, N), SENTINEL, dtype=torch.bfloat16)
    rc = lib.gate_run(case.rows, case.task_rows, ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()),
                      ctypes.c_void_p(out.data_ptr()), case.live, threads)
    if rc != 0:
        raise RuntimeError(f"gate_run({case.name}): CUDA error {rc}")
    return out


def ulps(got: torch.Tensor, want: torch.Tensor) -> float:
    """max |got - want| over one BF16 ulp of the row's largest |want|; a NaN is infinitely off."""
    d = float((got.double() - want.double()).abs().max())
    return float("inf") if d != d else d / max(float(want.abs().max()) * 2**-7, 2**-133)


def check(lib: ctypes.CDLL, case: Case, threads: int, g: torch.Generator) -> tuple[bool, str]:
    x = torch.randn(case.rows, K, generator=g).bfloat16()
    w = (0.02 * torch.randn(N, K, generator=g)).bfloat16()
    out = run(lib, case, x, w, threads)
    rt = SimpleNamespace(weight=lambda op: w)
    want = _matmul(rt, SimpleNamespace(weights={"gate.weight": (N, K)}, repeat=1), x[: case.live])
    got = out[: case.live].float()
    ratio = max(ulps(got[t], want[t]) for t in range(case.live))
    dead = bool((out[case.live:] == SENTINEL).all())
    ok = ratio <= 1 and dead
    return ok, (f"{'ok' if ok else 'FAIL'} max |d| {float((got - want).abs().max()):.3e}, {ratio:.2f} of one BF16 "
                f"ulp; dead rows {'untouched' if dead else 'WRITTEN'}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--threads", type=int, default=256, help="block size: the Hopper worker's")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"GATE-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="gate-device-check.") as tmp:
            lib = build(compiler, arch, Path(tmp) / "harness.so")
            print(f"GATE-DEVICE-CHECK: sm_{arch}, {a.threads} threads; gate BF16 [{N}, {K}]")
            g = torch.Generator().manual_seed(a.seed)
            for case in CASES:
                good, line = check(lib, case, a.threads, g)
                ok &= good
                print(f"GATE-DEVICE-CHECK {case.name} ({N // case.task_rows} tasks of {case.task_rows} rows): {line}")
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"GATE-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"GATE-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases at R 1, 4, 5, 8: v41_linear_bf16 within "
          f"one BF16 ulp of the CPU runtime's BF16 GEMM, dead rows untouched")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

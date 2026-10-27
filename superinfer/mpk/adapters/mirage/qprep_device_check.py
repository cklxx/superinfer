"""QPREP-DEVICE-CHECK: the V4.1 indexer's query prep (v41_index_q_prep) on a CUDA device at R = 1, 5, 8 rows.

    python -m superinfer.mpk.adapters.mirage.qprep_device_check [--baseline REF] [--time]

Builds qprep_device_harness.cu (runtime/tasks/hopper/v41_index_q_prep_hopper.cuh) for the local card at the release's
shape (32 index heads of 128, RoPE on the last 64 lanes, interleaved, fp32 cos/sin tables as wire builds them) and
runs one task over a step of `live` tokens of an R-row plan ending at position 1099, at 256 threads (the Hopper
worker) and with 2 warps. Each case is checked against the CPU runtime's _index_q_prep on the same inputs: the RoPE
(each product and sum rounded on its own, then bf16), then `_pack_fp4` per head (the release reference's FP4 cast in
the index byte layout):
  bytes    every live head's 128 bytes equal the CPU's
  weights  w_out = bf16(w * 2^-6) of every live head equal the CPU's bits
  rows     rows past `live` stay as they were (the step's count bounds the task)
Inputs: randn * 3 rows, a head of tiny values (1e-6 times: the amax clamp is 6 * 2^-126, so it keeps its own scale),
and a head of exact rounding ties (amax 6: scale 1; every E2M1 midpoint).

`--baseline REF` builds the same harness against REF's header (`git show REF:...`) and runs every case on it with the
same inputs: codes and weights must be bit-identical. `--time` prints `QPREP-TASK-TIME R <r>: <cycles> cycles` per R
(clock64 of one warm task, thread 0, every row live), for this tree and the baseline. Last line
`QPREP-DEVICE-CHECK: PASS|FAIL`, or `QPREP-DEVICE-CHECK: SKIP <why>` without nvcc or a device. The task is SIMT only.
"""

from __future__ import annotations

import argparse
import ctypes
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from superinfer.mpk.adapters.cpu.runtime import _pack_fp4
from superinfer.mpk.adapters.mirage.hc_device_check import TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "qprep_device_harness.cu"
HEADER = "superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_index_q_prep_hopper.cuh"
HEADS, DIM, ROPE = 32, 128, 64  # wire's v41_index_q_prep_hopper_impl<bfloat16, bfloat16, 32, 128, 64, 64, true>
KV_LEN, POSITIONS = 1100, 1200  # the step ends at position KV_LEN - 1
SENTINEL = 0x5A


@dataclass(frozen=True)
class Case:
    name: str
    rows: int
    live: int
    threads: int = 256


CASES = (Case("R 1", 1, 1), Case("R 5", 5, 5), Case("R 8", 8, 8), Case("R 8, 3 live", 8, 3),
         Case("R 8, 2 warps", 8, 8, 64))


def build(compiler: str, arch: str, out: Path, tasks: Path = TASKS) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-use_fast_math", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{tasks / 'hopper'}", f"-I{tasks / 'common'}",
           f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}", f"-DQP_HEADS={HEADS}", f"-DQP_DIM={DIM}",
           f"-DQP_ROPE={ROPE}", str(HARNESS), "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.qprep_run.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 6 + [ctypes.c_int,
                                                                           ctypes.POINTER(ctypes.c_longlong)]
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def tables() -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 cos/sin [POSITIONS, ROPE / 2] at a V4.1-like base, float64 angles rounded once (wire.v41_rope_tables)."""
    inv = 1.0 / (10000.0 ** (torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE))
    ang = torch.arange(POSITIONS, dtype=torch.float64)[:, None] * inv[None]
    return ang.cos().float(), ang.sin().float()


def inputs(case: Case, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    q = (3 * torch.randn(case.rows, HEADS * DIM, generator=g)).bfloat16()
    q[:, :DIM] *= 1e-6  # tiny values
    q[:, DIM:DIM + DIM - ROPE] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * ((DIM - ROPE) // 8))
    return q, torch.randn(case.rows, HEADS, generator=g).bfloat16()


def run(lib: ctypes.CDLL, case: Case, q: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        reps: int = 1) -> tuple[torch.Tensor, torch.Tensor, int]:
    q_out = torch.full((case.rows, HEADS * DIM), SENTINEL, dtype=torch.uint8)
    w_out = torch.full((case.rows, HEADS), -7.0)
    cycles = ctypes.c_longlong(0)
    rc = lib.qprep_run(case.threads, case.rows, case.live, KV_LEN, POSITIONS, _p(q), _p(w), _p(cos), _p(sin),
                       _p(q_out), _p(w_out), reps, ctypes.byref(cycles))
    if rc != 0:
        raise RuntimeError(f"qprep_run({case.name}): CUDA error {rc}")
    return q_out, w_out, cycles.value


def reference(q: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
              live: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The CPU runtime's _index_q_prep: fp32 rows, interleaved RoPE on the last ROPE lanes (each product and sum
    rounded, as torch does them) rounded to bf16, then `_pack_fp4` per head; bf16(w * 2^-6)."""
    codes, weights = [], []
    for t in range(live):
        pos = KV_LEN - live + t
        rows = q[t].float().reshape(HEADS, DIM).clone()
        c, s = cos[pos], sin[pos]
        a, b = rows[:, DIM - ROPE::2].clone(), rows[:, DIM - ROPE + 1::2].clone()
        rows[:, DIM - ROPE::2] = (a * c - b * s).bfloat16().float()
        rows[:, DIM - ROPE + 1::2] = (b * c + a * s).bfloat16().float()
        codes.append(_pack_fp4(rows, DIM).reshape(-1))
        weights.append((w[t].float() * (DIM * HEADS) ** -0.5).bfloat16().float())
    return torch.stack(codes), torch.stack(weights)


def check(lib: ctypes.CDLL, case: Case, g: torch.Generator, cos: torch.Tensor,
          sin: torch.Tensor) -> tuple[bool, str, list[torch.Tensor]]:
    q, w = inputs(case, g)
    q_out, w_out, _ = run(lib, case, q, w, cos, sin)
    codes, weights = reference(q, w, cos, sin, case.live)
    off = int((q_out[:case.live] != codes).sum())
    woff = int((w_out[:case.live].view(torch.int32) != weights.view(torch.int32)).sum())
    dead = bool((q_out[case.live:] == SENTINEL).all() and (w_out[case.live:] == -7.0).all())
    ok = off == 0 and woff == 0 and dead
    line = (f"bytes {off} of {codes.numel()} differ; weights {woff} of {weights.numel()} differ; dead rows "
            f"{'untouched' if dead else 'WRITTEN'}")
    return ok, line, [q_out, w_out]


def timing(lib: ctypes.CDLL, g: torch.Generator, cos: torch.Tensor, sin: torch.Tensor, label: str) -> list[str]:
    lines = []
    for rows in (1, 5, 8):
        case = Case(f"R {rows}", rows, rows)
        q, w = inputs(case, g)
        cycles = run(lib, case, q, w, cos, sin, reps=20)[2]
        lines.append(f"QPREP-TASK-TIME R {rows}: {cycles} cycles ({label})")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", help="also run every case at this git ref's header: outputs bit-identical")
    p.add_argument("--time", action="store_true", help="clock64 cycles of one warm task at R = 1, 5, 8")
    a = p.parse_args(argv)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"QPREP-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    cos, sin = tables()
    ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="qprep-device-check.") as tmp:
            lib = build(compiler, arch, Path(tmp) / "harness.so")
            print(f"QPREP-DEVICE-CHECK: sm_{arch}; {HEADS} index heads of {DIM}, RoPE on the last {ROPE} "
                  f"(interleaved), the step ending at position {KV_LEN - 1}")
            g = torch.Generator().manual_seed(a.seed)
            ours = []
            for case in CASES:
                good, line, outs = check(lib, case, g, cos, sin)
                ok &= good
                ours += outs
                print(f"QPREP-DEVICE-CHECK {case.name} ({case.threads} threads): {'ok' if good else 'FAIL'} {line}")
            if a.time:
                print("\n".join(timing(lib, torch.Generator().manual_seed(a.seed), cos, sin, "this tree")))
            if a.baseline:
                base = Path(tmp) / "base"
                shutil.copytree(TASKS / "common", base / "common")
                shutil.copytree(TASKS / "hopper", base / "hopper")
                (base / "hopper" / Path(HEADER).name).write_bytes(subprocess.run(
                    ["git", "show", f"{a.baseline}:{HEADER}"], check=True, capture_output=True,
                    cwd=HERE.parents[3]).stdout)
                old = build(compiler, arch, Path(tmp) / "base.so", tasks=base)
                g = torch.Generator().manual_seed(a.seed)
                theirs = []
                for case in CASES:
                    q, w = inputs(case, g)
                    theirs += list(run(old, case, q, w, cos, sin)[:2])
                same = sum(bool((x.view(torch.uint8) == y.view(torch.uint8)).all())
                           for x, y in zip(ours, theirs, strict=False))
                exact = same == len(ours) == len(theirs)
                ok &= exact
                print(f"QPREP-DEVICE-CHECK bit-exact vs {a.baseline}: {same} of {len(ours)} case outputs identical "
                      f"({'ok' if exact else 'FAIL'})")
                if a.time:
                    base_g = torch.Generator().manual_seed(a.seed)
                    print("\n".join(timing(old, base_g, cos, sin, f"baseline {a.baseline}")))
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"QPREP-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"QPREP-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases at R 1, 5, 8: v41_index_q_prep's FP4 "
          f"bytes and weights equal the CPU runtime's bit for bit, dead rows untouched")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

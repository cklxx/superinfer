"""LOGITS-DEVICE-CHECK: the V4.1 indexer's per-page logits (v41_index_logits) on a CUDA device at the release's shape.

    python -m superinfer.mpk.adapters.mirage.logits_device_check [--baseline REF] [--time]

Builds logits_device_harness.cu (runtime/tasks/hopper/v41_index_hopper.cuh) for the local card at the release's
shape (index_n_heads 32 of index_head_dim 128, config.json; pages of 64 index-K tokens) and runs the tasks on grid
(pages, rows) over seeded FP4 q and k (the CPU runtime's `_pack_fp4` of random bf16 rows: the index byte layout) and
bf16 head weights, at 256 threads (the Hopper worker) and 128, against the CPU runtime's scores
(adapters/cpu/runtime.py `_fp4_scores`, the release reference's bf16 expression): the bf16 logits must be equal bit
for bit; rows past the step's num_tokens untouched. Cases: 18 pages x 1 row, 6 rows (the DSpark verify pass) of 4
pages with 5 live, 128 threads, a page with negative and zero scores (the relu), rows whose 32-element blocks span
2^-20 to 2^20 (scale exponents far apart: the block terms round to fp32, so their order shows) with head weights +-1
that cancel (the group and rank sums round, so theirs does), and blocks at 2^-66..2^-58, whose terms straddle 2^-126:
the harness builds with -use_fast_math as the megakernel does, so they flush to 0 as the CPU's `_ftz` says.

`--baseline REF` builds the same harness against REF's header (`git show REF:...`) and runs every case on it with the
same inputs: the bf16 logits must be bit-identical. `--time` prints `LOGITS-TASK-TIME: <cycles> cycles` (clock64 of
one warm task, thread 0, one page and one row) for this tree and the baseline. Last line `LOGITS-DEVICE-CHECK:
PASS|FAIL`, or `LOGITS-DEVICE-CHECK: SKIP <why>` without nvcc or a device. The task is SIMT only.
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

import torch

from superinfer.mpk.adapters.cpu.runtime import _fp4_scores, _pack_fp4
from superinfer.mpk.adapters.mirage.hc_device_check import RELEASE, TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "logits_device_harness.cu"
HEADER = "superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_index_hopper.cuh"
PAGE = 64
SENTINEL = 7.0


@dataclass(frozen=True)
class Case:
    name: str
    pages: int
    rows: int = 1
    live: int = 1
    threads: int = 256
    kind: str = "random"  # random, mixed (negative and zero scores), wide (block scales far apart, cancelling
    # heads), tiny (block terms around the fp32 normal limit)


CASES = (Case("18 pages, 1 row", 18), Case("4 pages, 6 rows, 5 live", 4, 6, 5),
         Case("4 pages, 6 rows, 128 threads", 4, 6, 6, threads=128), Case("mixed signs", 2, kind="mixed"),
         Case("block scales 2^-20..2^20, cancelling heads", 18, 6, 6, kind="wide"),
         Case("block scales 2^-66..2^-58: products near 2^-126 flush", 4, 2, 2, kind="tiny"))


def build(compiler: str, arch: str, heads: int, dim: int, out: Path, tasks: Path = TASKS) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-use_fast_math", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{tasks / 'hopper'}", f"-I{tasks / 'common'}",
           f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}", f"-DLG_HEADS={heads}", f"-DLG_DIM={dim}",
           str(HARNESS), "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.logits_run.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 5 + [ctypes.c_int,
                                                                           ctypes.POINTER(ctypes.c_longlong)]
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def _fp4(rows: int, dim: int, g: torch.Generator, lo: int = 0, hi: int = 0) -> torch.Tensor:
    """FP4 rows of randn, each block of 32 times 2^[lo, hi]."""
    x = torch.randn(rows, dim, generator=g)
    x = x * torch.pow(2.0, torch.randint(lo, hi + 1, (rows, dim // 32), generator=g).float()).repeat_interleave(32, 1)
    return _pack_fp4(x.bfloat16().float(), dim)


def inputs(case: Case, heads: int, dim: int, g: torch.Generator) -> tuple[torch.Tensor, ...]:
    wide = case.kind == "wide"
    span = {"wide": (-20, 20), "tiny": (-66, -58)}.get(case.kind, (0, 0))
    q = _fp4(case.rows * heads, dim, g, *span).reshape(case.rows, heads, dim)
    k = _fp4(case.pages * PAGE, dim, g, *span)
    w = (torch.randn(case.rows, heads, generator=g) * 2.0 ** -6).bfloat16().float()
    if wide:  # +-1 by head: the heads cancel, so the sums' roundings reach the bf16 logits
        w = torch.ones(case.rows, heads)
        w[:, 1::2] = -1.0
    scale = torch.zeros(case.pages * PAGE)  # k_scale: not read
    if case.kind == "mixed":
        k[::3] = _pack_fp4(torch.zeros(1, dim), dim)  # zero scores
        w[:, ::2] *= -1  # negative weights: negative logits
    return q, w, k, scale


def run(lib: ctypes.CDLL, case: Case, x: tuple[torch.Tensor, ...], reps: int = 1) -> tuple[torch.Tensor, int]:
    q, w, k, scale = x
    out = torch.full((case.rows, case.pages * PAGE), SENTINEL).bfloat16()
    cycles = ctypes.c_longlong(0)
    rc = lib.logits_run(case.threads, case.pages, case.rows, case.live, _p(q), _p(w), _p(k), _p(scale), _p(out),
                        reps, ctypes.byref(cycles))
    if rc != 0:
        raise RuntimeError(f"logits_run({case.name}): CUDA error {rc}")
    return out, cycles.value


def reference(x: tuple[torch.Tensor, ...]) -> torch.Tensor:
    q, w, k, _ = x
    return torch.stack([_fp4_scores(q[t], w[t], k) for t in range(q.shape[0])])  # [rows, tokens]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=RELEASE, help="config.json: index_n_heads, index_head_dim")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", help="also run every case at this git ref's header: bit-identical logits")
    p.add_argument("--time", action="store_true", help="clock64 cycles of one warm task")
    a = p.parse_args(argv)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"LOGITS-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    cfg = json.loads(a.config.read_text())
    cfg = cfg.get("text_config", cfg)
    heads, dim = int(cfg["index_n_heads"]), int(cfg["index_head_dim"])
    ok = True

    def timing(lib: ctypes.CDLL, label: str) -> None:
        case = Case("timed", 1)
        cycles = run(lib, case, inputs(case, heads, dim, torch.Generator().manual_seed(a.seed)), 20)[1]
        print(f"LOGITS-TASK-TIME: {cycles} cycles ({label})")

    try:
        with tempfile.TemporaryDirectory(prefix="logits-device-check.") as tmp:
            lib = build(compiler, arch, heads, dim, Path(tmp) / "harness.so")
            print(f"LOGITS-DEVICE-CHECK: sm_{arch}; {heads} index heads of {dim}, pages of {PAGE} index-K tokens")
            g = torch.Generator().manual_seed(a.seed)
            ours = []
            for case in CASES:
                x = inputs(case, heads, dim, g)
                out, _ = run(lib, case, x)
                want = reference(x)[:case.live].bfloat16().view(torch.int16)
                bad = int((out[:case.live].view(torch.int16) != want).sum())
                dead = bool((out[case.live:] == SENTINEL).all())
                good = bad == 0 and dead
                ok &= good
                ours.append(out)
                rest = "untouched" if dead else "WRITTEN"
                print(f"LOGITS-DEVICE-CHECK {case.name} ({case.threads} threads): {'ok' if good else 'FAIL'} "
                      f"{bad} of {want.numel()} logits differ from the CPU's bits; rows past the step {rest}")
            if a.time:
                timing(lib, "this tree")
            if a.baseline:
                base = Path(tmp) / "base"
                shutil.copytree(TASKS / "common", base / "common")
                shutil.copytree(TASKS / "hopper", base / "hopper")
                (base / "hopper" / Path(HEADER).name).write_bytes(subprocess.run(
                    ["git", "show", f"{a.baseline}:{HEADER}"], check=True, capture_output=True,
                    cwd=HERE.parents[3]).stdout)
                old = build(compiler, arch, heads, dim, Path(tmp) / "base.so", tasks=base)
                g = torch.Generator().manual_seed(a.seed)
                same = sum(bool((run(old, c, inputs(c, heads, dim, g))[0].view(torch.int16) == mine.view(torch.int16))
                                .all()) for c, mine in zip(CASES, ours, strict=True))
                ok &= same == len(CASES)
                print(f"LOGITS-DEVICE-CHECK bit-identical to {a.baseline}: {same} of {len(CASES)} cases "
                      f"({'ok' if same == len(CASES) else 'FAIL'})")
                if a.time:
                    timing(old, f"baseline {a.baseline}")
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"LOGITS-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"LOGITS-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases: v41_index_logits against the CPU "
          f"runtime's FP4 scores (_fp4_scores), bit for bit")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

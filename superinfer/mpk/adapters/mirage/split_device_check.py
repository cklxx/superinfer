"""SPLIT-DEVICE-CHECK: the V4.1 attention split (v41_sparse_mla_split) on a CUDA device, against float64.

    python -m superinfer.mpk.adapters.mirage.split_device_check [--time] [--baseline REF]

Builds split_device_harness.cu (runtime/tasks/hopper/v41_sparse_mla_hopper.cuh) for the local card at head_dim 512,
RoPE on the last 64 lanes (interleaved, fp32 tables as the release's), 16 heads (a world-4 rank) at tiles of 64 rows
(the 4096-context plan's) and 13, 18 and 9 (the release's odd shares: the last score and PV steps run past the tile),
and 64 heads at 64 rows (four head tiles), and runs R 4 token rows (3 of them live: row 3 must stay untouched) of a
pass ending at position 4351, at 256 threads (the Hopper worker) and 128. Each live row's tasks are checked against
the split's arithmetic in float64 on the same bf16 inputs: q rotated (pair i = lanes (448 + 2i, 449 + 2i)),
s_r = scale q . row_r over the valid rows, p_r = exp(s_r - max), partial = sum p_r row_r / sum p_r, lse = max +
log sum p_r, and partial 0, lse -inf for a tile with no valid row:
  partial  max |d| at most 2^-15 of the tile's largest |row| value
  lse      max |d| at most 2^-15 (1 + |lse|)
Cases: every row valid; peaked scores (q 8x the others', the softmax far from uniform); half the rows masked, a
masked row all NaN (the split must not read it into anything); every row masked.

`--time` prints `SPLIT-TASK-TIME <shape>: warm <cycles> cold <cycles> cycles` (clock64 of task (0, 0), thread 0, mean
of 20 launches; cold: a 256 MB write before each launch flushes L2), for this tree and with `--baseline REF` for REF's
header too (`git show REF:...`; the outputs are not compared: the split moved to tensor cores, so its sums differ
from REF's fp32 FMA chains by rounding). Last line `SPLIT-DEVICE-CHECK: PASS|FAIL`, or `SPLIT-DEVICE-CHECK: SKIP
<why>` without nvcc or a device. mma.sync bf16: sm80+.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from superinfer.mpk.adapters.mirage.hc_device_check import TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "split_device_harness.cu"
HEADER = "superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_sparse_mla_hopper.cuh"
DIM, ROPE, KV_LEN, POSITIONS, ROWS, LIVE = 512, 64, 4352, 4352, 4, 3
TILES = 3  # tasks per token row
TOL = 2.0**-15


@dataclass(frozen=True)
class Case:
    name: str
    heads: int
    tile: int
    kind: str = "valid"  # valid, peaked (q x 8), masked (half the rows, NaN), none (every row masked)


SHAPES = ((16, 64), (16, 13), (16, 18), (16, 9), (64, 64))
CASES = tuple(
    Case(f"{h} heads, tile {t}, {k}", h, t, k)
    for h, t in SHAPES
    for k in (("valid", "peaked", "masked", "none") if (h, t) == (16, 64) else ("peaked", "masked"))
)


def build(compiler: str, arch: str, heads: int, tile: int, out: Path, tasks: Path = TASKS) -> ctypes.CDLL:
    cmd = [
        compiler,
        "-O3",
        "-use_fast_math",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        f"-I{tasks / 'hopper'}",
        f"-I{tasks / 'common'}",
        f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}",
        f"-DSP_HEADS={heads}",
        f"-DSP_DIM={DIM}",
        f"-DSP_TILE={tile}",
        f"-DSP_ROPE={ROPE}",
        str(HARNESS),
        "-o",
        str(out),
    ]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.split_run.argtypes = (
        [ctypes.c_int] * 6 + [ctypes.c_void_p] * 7 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong)]
    )
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def tables() -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 cos/sin [POSITIONS, ROPE / 2] at a V4.1-like base (the values only need to be a rotation)."""
    inv = 1.0 / (10000.0 ** (torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE))
    ang = torch.arange(POSITIONS, dtype=torch.float64)[:, None] * inv[None]
    return ang.cos().float(), ang.sin().float()


def inputs(case: Case, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = (torch.randn(ROWS, case.heads, DIM, generator=g) * (4.0 if case.kind == "peaked" else 0.5)).bfloat16()
    rows = torch.randn(ROWS, TILES, case.tile, DIM, generator=g).bfloat16()
    valid = torch.ones(ROWS, TILES, case.tile, dtype=torch.int32)
    if case.kind == "masked":
        valid = (torch.rand(ROWS, TILES, case.tile, generator=g) < 0.5).int()
        valid[..., 0] = 1  # a tile with a valid row (the "none" case covers none)
        rows[valid == 0] = float("nan")
    elif case.kind == "none":
        rows[:] = float("nan")
        valid[:] = 0
    return q, rows, valid


def run(
    lib: ctypes.CDLL, case: Case, x: tuple, cos: torch.Tensor, sin: torch.Tensor, threads: int, reps: int = 1, cold: bool = False
) -> tuple[torch.Tensor, torch.Tensor, int]:
    q, rows, valid = x
    partial = torch.full((ROWS, TILES, case.heads, DIM), -7.0)
    lse = torch.full((ROWS, TILES, case.heads), -7.0)
    cycles = ctypes.c_longlong(0)
    rc = lib.split_run(
        threads,
        ROWS,
        TILES,
        LIVE,
        KV_LEN,
        POSITIONS,
        _p(q),
        _p(rows),
        _p(valid),
        _p(cos),
        _p(sin),
        _p(partial),
        _p(lse),
        DIM**-0.5,
        reps,
        int(cold),
        ctypes.byref(cycles),
    )
    if rc != 0:
        raise RuntimeError(f"split_run({case.name}): CUDA error {rc}")
    return partial, lse, cycles.value


def reference(case: Case, x: tuple, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q, rows, valid = x
    parts, lses = [], []
    for t in range(LIVE):
        pos = KV_LEN - LIVE + t
        qt = q[t].double().clone()
        c, s = cos[pos].double(), sin[pos].double()
        a, b = qt[:, DIM - ROPE :: 2].clone(), qt[:, DIM - ROPE + 1 :: 2].clone()
        qt[:, DIM - ROPE :: 2], qt[:, DIM - ROPE + 1 :: 2] = a * c - b * s, b * c + a * s
        for j in range(TILES):
            keep = valid[t, j].bool()
            v = rows[t, j].double()[keep]
            if not keep.any():
                parts.append(torch.zeros(case.heads, DIM, dtype=torch.float64))
                lses.append(torch.full((case.heads,), -math.inf, dtype=torch.float64))
                continue
            sc = DIM**-0.5 * qt @ v.T
            m = sc.amax(-1, keepdim=True)
            p = (sc - m).exp()
            parts.append(p @ v / p.sum(-1, keepdim=True))
            lses.append(m[:, 0] + p.sum(-1).log())
    return (torch.stack(parts).reshape(LIVE, TILES, case.heads, DIM), torch.stack(lses).reshape(LIVE, TILES, case.heads))


def check(lib: ctypes.CDLL, case: Case, g: torch.Generator, cos: torch.Tensor, sin: torch.Tensor, threads: int) -> tuple[bool, str]:
    x = inputs(case, g)
    partial, lse, _ = run(lib, case, x, cos, sin, threads)
    want_p, want_l = reference(case, x, cos, sin)
    rows = x[1].double().nan_to_num(0.0)
    scale = rows.abs().amax(dim=(-1, -2))[:LIVE, :, None, None].clamp(min=1e-30)
    dp = float(((partial[:LIVE].double() - want_p).abs() / scale).max()) / TOL
    inf = torch.isinf(want_l)
    lse_ok = bool((torch.isinf(lse[:LIVE]) == inf).all() and (lse[:LIVE][inf] < 0).all())
    fin = ~inf
    rel = (lse[:LIVE].double()[fin] - want_l[fin]).abs() / (1 + want_l[fin].abs())
    dl = float(rel.max()) / TOL if rel.numel() else 0.0
    dead = bool((partial[LIVE:] == -7.0).all() and (lse[LIVE:] == -7.0).all())
    ok = dp <= 1 and dl <= 1 and lse_ok and dead and not partial[:LIVE].isnan().any()
    return ok, (
        f"partial {dp:.3f} of the bound, lse {dl:.3f}{'' if lse_ok else ' (-inf WRONG)'}; row {LIVE} {'untouched' if dead else 'WRITTEN'}"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time", action="store_true", help="clock64 cycles of one task, warm and cold L2")
    p.add_argument("--baseline", help="with --time: also time this git ref's header")
    a = p.parse_args(argv)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"SPLIT-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    cos, sin = tables()
    ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="split-device-check.") as tmp:
            libs = {s: build(compiler, arch, *s, Path(tmp) / f"h{s[0]}t{s[1]}.so") for s in SHAPES}
            print(
                f"SPLIT-DEVICE-CHECK: sm_{arch}; head_dim {DIM}, RoPE on the last {ROPE}, {LIVE} of {ROWS} token "
                f"rows live, the pass ending at position {KV_LEN - 1}"
            )
            g = torch.Generator().manual_seed(a.seed)
            for case in CASES:
                for threads in (256, 128):
                    good, line = check(libs[(case.heads, case.tile)], case, g, cos, sin, threads)
                    ok &= good
                    print(f"SPLIT-DEVICE-CHECK {case.name} ({threads} threads): {'ok' if good else 'FAIL'} {line}")
            if a.time:
                timed = {"this tree": libs}
                if a.baseline:
                    base = Path(tmp) / "base"
                    shutil.copytree(TASKS / "common", base / "common")
                    shutil.copytree(TASKS / "hopper", base / "hopper")
                    (base / "hopper" / Path(HEADER).name).write_bytes(
                        subprocess.run(
                            ["git", "show", f"{a.baseline}:{HEADER}"], check=True, capture_output=True, cwd=HERE.parents[3]
                        ).stdout
                    )
                    timed[f"baseline {a.baseline}"] = {
                        s: build(compiler, arch, *s, Path(tmp) / f"b{s[0]}t{s[1]}.so", tasks=base) for s in ((16, 64),)
                    }
                for label, by_shape in timed.items():
                    for s, lib in by_shape.items():
                        case = Case("timed", *s)
                        x = inputs(case, torch.Generator().manual_seed(a.seed))
                        warm = run(lib, case, x, cos, sin, 256, reps=21)[2]
                        cold = run(lib, case, x, cos, sin, 256, reps=21, cold=True)[2]
                        print(f"SPLIT-TASK-TIME {s[0]} heads, tile {s[1]}: warm {warm} cold {cold} cycles ({label})")
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"SPLIT-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(
        f"SPLIT-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases x 2 block sizes: v41_sparse_mla_split's "
        f"partial and lse against float64, masked rows NaN, row {LIVE} untouched"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

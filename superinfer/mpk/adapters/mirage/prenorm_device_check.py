"""PRENORM-DEVICE-CHECK: q_b_proj with q_a_norm as its prologue (v41_linear_packed_norm) on a CUDA device, at R = 1, 4, 8.

    python -m superinfer.mpk.adapters.mirage.prenorm_device_check

Builds prenorm_device_harness.cu (runtime/tasks/hopper/v41_linear_packed_norm_hopper.cuh) for the local card with
nvcc: the release's q_b_proj on this rank, FP8 [8192, 1280] over 128 column tasks of 64 rows (wire.py's grid), x with
q_a's row stride (the first 1280 of q_a_kv's 1792 columns; the other 512 hold large values the norm must not read).
Each case runs seeded inputs and random packed codes and checks:

  pair   against the two tasks it replaces on the same card, the rmsnorm task one row a task and then
         v41_linear_packed on its output: bit-identical (the prologue is rms_norm_hopper_impl itself)
  cpu    against adapters/cpu/runtime.py: rmsnorm (x * rsqrt(mean(x^2) + rms_norm_eps) * weight, rounded to BF16 at the
         op boundary as the device's) then `_matmul`, within one BF16 ulp of the row's largest |output| (2^-7 max
         |want|). Both take the config's rms_norm_eps, as wire passes it (patch 0028); the `small x` cases (|x| ~ 1e-5,
         mean(x^2) ~ 1e-10) are where the emitter's old fixed 1e-6 against the release's 1e-20 shows.
  rows   R rows with num_tokens of them live: a row t >= num_tokens stays untouched.

Prints one line per case and `PRENORM-DEVICE-CHECK: PASS|FAIL`, or `PRENORM-DEVICE-CHECK: SKIP <why>` without nvcc or
a device. --index-q tests the replicated index query projection [4096,1280] with 32-row tasks instead.
The default also compares q_b's 48-wide-task 80/64-row split with the uniform 64-row grid and the CPU reference;
--wide-tasks 96 selects the other shipped split, and --wide-tasks 0 checks only the uniform grid.
The harness runs on SM89 as well as SM90 (256 threads, as the Hopper worker).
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
from types import SimpleNamespace

import torch

from superinfer.mpk.adapters.cpu.runtime import _matmul
from superinfer.mpk.adapters.mirage.hc_device_check import RELEASE, TASKS, device_arch, nvcc
from superinfer.mpk.adapters.mirage.moe_device_check import SENTINEL, ulps
from superinfer.mpk.builders import packed
from superinfer.mpk.builders.packed_weight import PackedWeight

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "prenorm_device_harness.cu"
K, N, X_STRIDE = 1280, 8192, 1792  # q_lora_rank; a world-4 rank's q_b_proj rows; q_a_kv's width


@dataclass(frozen=True)
class Case:
    name: str
    rows: int  # R, the plan's rows (the task's BATCH)
    live: int  # num_tokens this step
    scale: float = 1.0  # of x


CASES = (Case("R 1", 1, 1), Case("R 4", 4, 4), Case("R 8", 8, 8), Case("R 8, 3 live", 8, 3),
         Case("R 8, 1 live (a decode step)", 8, 1), Case("R 1, small x", 1, 1, 1e-5), Case("R 4, small x", 4, 4, 1e-5),
         Case("R 5", 5, 5), Case("R 6, 4 live", 6, 4))


def build(compiler: str, arch: str, out: Path, *, n: int = N, tile: int = 64, wide_tasks: int = 0) -> ctypes.CDLL:
    cmd = [
        compiler,
        "-O2",
        "-std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        f"-I{TASKS / 'hopper'}",
        f"-I{TASKS / 'common'}",
        f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}",
        f"-DPK={K}",
        f"-DPN={n}",
        f"-DPROWS={tile}",
        f"-DPWIDE_TASKS={wide_tasks}",
        f"-DPX_STRIDE={X_STRIDE}",
        str(HARNESS),
        "-o",
        str(out),
    ]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.prenorm_run.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_float, ctypes.c_int]
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def weight(g: torch.Generator, n: int = N) -> PackedWeight:
    """Random E4M3 codes (0x7F / 0xFF, NaN, cleared) on a 32x32 scale grid."""
    codes = torch.randint(0, 256, (n, K), generator=g, dtype=torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0
    scale = torch.randint(118, 122, (n // 32, K // 32), generator=g, dtype=torch.uint8)
    return PackedWeight(packed.FP8, codes, scale, (n, K))


def check(
    lib: ctypes.CDLL,
    case: Case,
    w: PackedWeight,
    eps: float,
    g: torch.Generator,
    device_eps: float | None = None,
    split: bool = False,
) -> tuple[float, float, bool]:
    """(max |fused - pair|, the CPU ulp ratio, dead rows untouched) for one case."""
    n = w.shape[0]
    x = (case.scale * torch.randn(case.rows, X_STRIDE, generator=g)).bfloat16()
    x[:, K:] = 1e4  # q_a_kv's kv columns: outside the norm
    gamma = (1 + 0.25 * torch.randn(K, generator=g)).bfloat16()
    scale = w.row_scales()  # held: _p takes the address only
    dev_eps = eps if device_eps is None else device_eps
    outs = {}
    for fused in (1, 0, 2) if split else (1, 0):
        out = torch.full((case.rows, n), SENTINEL, dtype=torch.bfloat16)
        rc = lib.prenorm_run(case.rows, fused, _p(x), _p(gamma), _p(w.codes), _p(scale), _p(out), dev_eps, case.live)
        if rc != 0:
            raise RuntimeError(f"prenorm_run(fused={fused}): CUDA error {rc}")
        outs[fused] = out
    pair = outs[0]
    q_a = x[: case.live, :K].float()
    normed = (q_a * torch.rsqrt(q_a.pow(2).mean(-1, keepdim=True) + eps) * gamma.float()).bfloat16()
    op = SimpleNamespace(weights={"Wq.B": (n, K)}, repeat=1)
    want = _matmul(SimpleNamespace(weight=lambda op: w), op, normed)
    ratio = max(ulps(out[t].float(), want[t]) for out in outs.values() for t in range(case.live))
    diff = max(float((out.float() - pair.float()).abs().max()) for out in outs.values())
    if any(not torch.equal(out.view(torch.uint8), pair.view(torch.uint8)) for out in outs.values()):
        diff = diff or float("inf")  # signed-zero differences also violate byte identity
    dead = all(bool((out[case.live :] == SENTINEL).all()) for out in outs.values())
    return diff, ratio, dead


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=RELEASE, help="config.json: rms_norm_eps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device-eps", type=float, default=None, help="the device's eps instead of the config's (a mutant)")
    p.add_argument("--index-q", action="store_true", help="replicated index_q_proj: FP8 [4096,1280], 32 rows per CTA")
    p.add_argument(
        "--wide-tasks",
        type=int,
        choices=(0, 48, 96),
        help="q_b split: 48 (default) or 96 CTAs of 80 rows, remainder 64; 0 disables the split comparison",
    )
    a = p.parse_args(argv)
    if a.index_q and a.wide_tasks:
        p.error("--wide-tasks applies only to q_b_proj")
    if a.wide_tasks is None:
        a.wide_tasks = 0 if a.index_q else 48
    n, tile = (4096, 32) if a.index_q else (N, 64)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"PRENORM-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    cfg = json.loads(a.config.read_text())
    eps = float(cfg.get("text_config", cfg)["rms_norm_eps"])
    device_eps = a.device_eps
    ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="prenorm-device-check.") as tmp:
            lib = build(compiler, arch, Path(tmp) / "harness.so", n=n, tile=tile, wide_tasks=a.wide_tasks)
            g = torch.Generator().manual_seed(a.seed)
            w = weight(g, n)
            projection = "index_q_proj" if a.index_q else "q_b_proj"
            print(
                f"PRENORM-DEVICE-CHECK: sm_{arch}, 256 threads; {projection} FP8 [{n}, {K}], "
                f"x row stride {X_STRIDE}, tile {tile}, wide tasks {a.wide_tasks}, "
                f"rms_norm_eps {eps:g} (CPU), {eps if device_eps is None else device_eps:g} (device)"
            )
            for case in CASES:
                diff, ratio, dead = check(lib, case, w, eps, g, device_eps, split=bool(a.wide_tasks))
                good = diff == 0 and ratio <= 1 and dead
                ok &= good
                print(f"PRENORM-DEVICE-CHECK {case.name}: {'ok' if good else 'FAIL'} pair max |d| {diff:.3e}"
                      f"{'' if diff == 0 else ' (NOT bit-identical)'}; cpu {ratio:.2f} of one BF16 ulp; dead rows "
                      f"{'untouched' if dead else 'WRITTEN'}")
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"PRENORM-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"PRENORM-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases at R 1, 4, 5, 6, 8: v41_linear_packed_norm "
          "bit-identical to rmsnorm + v41_linear_packed, within one BF16 ulp of the CPU runtime, dead rows untouched")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

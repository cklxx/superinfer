"""KSTORE-DEVICE-CHECK: the V4.1 indexer's index-K store (v41_index_k_store) on a CUDA device, against the CPU runtime.

    python -m superinfer.mpk.adapters.mirage.kstore_device_check [--time]

Builds kstore_device_harness.cu (runtime/tasks/hopper/v41_index_k_store_hopper.cuh) for the local card at the
release's index shape (index_head_dim 128, RoPE on the last 64 lanes, interleaved, fp32 cos/sin tables as wire builds
them) with -use_fast_math as the megakernel, at compress ratios 1 and 2, and runs one task over a step of tokens
ending at position 1199 against the CPU runtime's _index_k_store on the same inputs: indexer.k_norm (_rmsnorm_rows),
RoPE at the compressed index * ratio (_rope_rows), then `_pack_fp4` (the release reference's FP4 cast, the index byte
layout). Every byte of every slot a token completes must equal the CPU's; slots none completes, and k_scale (not
written any more), keep their sentinel. Inputs: randn rows each at its own magnitude (2^-12 .. 2^12), a norm weight
around 1. The norm's fp32 statistics are summed in another order on the device and its rsqrtf is not correctly
rounded, so a row whose normed value sits on a bf16 rounding midpoint could round the other way; none does here (a
FAIL would name it). `--time` prints `KSTORE-TASK-TIME ratio <r>: <cycles> cycles` (clock64 of one warm task, thread
0, 8 tokens). Last line `KSTORE-DEVICE-CHECK: PASS|FAIL`, or `KSTORE-DEVICE-CHECK: SKIP <why>` without nvcc or a
device.
"""

from __future__ import annotations

import argparse
import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

from superinfer.mpk.adapters.cpu.runtime import _pack_fp4, _rmsnorm_rows, _rope_rows
from superinfer.mpk.adapters.mirage.hc_device_check import TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "kstore_device_harness.cu"
DIM, ROPE, SLOTS = 128, 64, 2048
KV_LEN, POSITIONS, EPS = 1200, 1300, 1e-6
SENTINEL = 0x5A


def build(compiler: str, arch: str, ratio: int, out: Path) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-use_fast_math", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{TASKS / 'hopper'}", f"-I{TASKS / 'common'}",
           f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}", f"-DKS_RATIO={ratio}", f"-DKS_SLOTS={SLOTS}",
           str(HARNESS), "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.kstore_run.argtypes = ([ctypes.c_int] * 4 + [ctypes.c_void_p] * 6 +
                               [ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong)])
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def inv_freq() -> torch.Tensor:
    return 1.0 / (10000.0 ** (torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE))


def run(lib: ctypes.CDLL, k_in: torch.Tensor, weight: torch.Tensor, reps: int = 1,
        threads: int = 256) -> tuple[torch.Tensor, torch.Tensor, int]:
    ang = torch.arange(POSITIONS, dtype=torch.float64)[:, None] * inv_freq()[None]
    cos, sin = ang.cos().float().contiguous(), ang.sin().float().contiguous()
    k_out = torch.full((SLOTS, DIM), SENTINEL, dtype=torch.uint8)
    k_scale = torch.full((SLOTS,), -7.0)
    cycles = ctypes.c_longlong(0)
    rc = lib.kstore_run(threads, k_in.shape[0], KV_LEN, POSITIONS, _p(k_in), _p(weight), _p(cos), _p(sin), _p(k_out),
                        _p(k_scale), EPS, reps, ctypes.byref(cycles))
    if rc != 0:
        raise RuntimeError(f"kstore_run: CUDA error {rc}")
    return k_out, k_scale, cycles.value


def reference(k_in: torch.Tensor, weight: torch.Tensor, ratio: int) -> dict[int, torch.Tensor]:
    """slot -> the CPU runtime's _index_k_store bytes for each token that completes one."""
    out = {}
    for t in range(k_in.shape[0]):
        p = KV_LEN - k_in.shape[0] + t
        if (p + 1) % ratio:
            continue
        row = _rmsnorm_rows(k_in[t:t + 1].float(), weight, EPS)
        row = _rope_rows(row, torch.tensor([p // ratio * ratio]), inv_freq())
        out[p // ratio] = _pack_fp4(row, DIM)[0]
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time", action="store_true", help="clock64 cycles of one warm task, 8 tokens")
    a = p.parse_args(argv)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"KSTORE-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    g = torch.Generator().manual_seed(a.seed)
    ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="kstore-device-check.") as tmp:
            print(f"KSTORE-DEVICE-CHECK: sm_{arch}; index head {DIM}, RoPE on the last {ROPE} (interleaved), the step "
                  f"ending at position {KV_LEN - 1}")
            for ratio in (1, 2):
                lib = build(compiler, arch, ratio, Path(tmp) / f"r{ratio}.so")
                for live, threads in ((600, 256), (8, 128)):
                    k_in = torch.randn(live, DIM, generator=g)
                    k_in = (k_in * torch.pow(2.0, torch.randint(-12, 13, (live, 1), generator=g).float())).bfloat16()
                    weight = (1 + 0.1 * torch.randn(DIM, generator=g)).bfloat16()
                    k_out, k_scale, _ = run(lib, k_in, weight, threads=threads)
                    want = reference(k_in, weight, ratio)
                    bad = [c for c, b in want.items() if not torch.equal(k_out[c], b)]
                    rest = [c for c in range(SLOTS) if c not in want]
                    dead = bool((k_out[rest] == SENTINEL).all() and (k_scale == -7.0).all())
                    good = not bad and dead
                    ok &= good
                    print(f"KSTORE-DEVICE-CHECK ratio {ratio}, {live} tokens ({threads} threads): "
                          f"{'ok' if good else 'FAIL'} {len(bad)} of {len(want)} stored rows differ from the CPU's "
                          f"bytes{f' (slots {bad[:5]})' if bad else ''}; other slots and k_scale "
                          f"{'untouched' if dead else 'WRITTEN'}")
                if a.time:
                    k_in = torch.randn(8, DIM, generator=g).bfloat16()
                    cycles = run(lib, k_in, torch.ones(DIM).bfloat16(), reps=20)[2]
                    print(f"KSTORE-TASK-TIME ratio {ratio}: {cycles} cycles")
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"KSTORE-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"KSTORE-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} ratios 1 and 2: v41_index_k_store's FP4 rows equal the "
          f"CPU runtime's bytes")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

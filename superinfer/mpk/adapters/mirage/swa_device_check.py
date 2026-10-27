"""SWA-DEVICE-CHECK: the V4.1 sliding-window KV store, unfused and fused into the gather (0039), on a CUDA device.

    python -m superinfer.mpk.adapters.mirage.swa_device_check [--baseline REF] [--time]

Builds swa_device_harness.cu (runtime/tasks/hopper/v41_swa_kv_store_hopper.cuh, v41_kv_store_gather_hopper.cuh) for
the local card at the release's shape (kv_lora 512, RoPE on the last 64 interleaved, q_a_kv stride 1792 with the KV
row from 1280, bf16 tables, a 128-row window, R_MAX 8) and runs a pass of R token rows ending at position 1099 at
256 threads (the Hopper worker) and 128. Each case checks the stored records against a torch replica of the store
(adapters/cpu/runtime.py's arithmetic: kv_norm with T rounding, interleaved RoPE, E4M3 with a power-of-two UE8M0
scale per 32 lanes): codes equal but for 1 in 1000 (an fp32 contraction may move a rounding), every scale equal, and
the slots outside the pass untouched; the fused task also gathers the window (rows, valid), which attn_device_check
compares with the unfused store and the gather byte for byte.

`--baseline REF` builds the same harness against REF's two headers (`git show REF:...`) and runs every case on it
with the same inputs: the ring (and the fused task's rows and valid) must be bit-identical. `--time` prints
`SWA-TASK-TIME <task> R <r>: <cycles> cycles` (clock64 of one warm task, thread 0: the unfused store; the fused
task's chunk that computes every pass row) for this tree and the baseline. Last line `SWA-DEVICE-CHECK: PASS|FAIL`,
or `SWA-DEVICE-CHECK: SKIP <why>` without nvcc or a device. The tasks are SIMT only.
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

from superinfer.mpk.adapters.mirage.hc_device_check import TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "swa_device_harness.cu"
HEADERS = tuple(f"superinfer/mpk/adapters/mirage/runtime/tasks/hopper/{n}"
                for n in ("v41_swa_kv_store_hopper.cuh", "v41_kv_store_gather_hopper.cuh"))
D, ROPE, STRIDE, KV_OFF, SLIDING, R_MAX = 512, 64, 1792, 1280, 128, 8
SLOTS, RECORD, KV_LEN, POSITIONS, EPS = SLIDING + R_MAX, D + D // 32, 1100, 1200, 1e-6
SENTINEL = 0xA5


@dataclass(frozen=True)
class Case:
    name: str
    fused: bool
    rows: int
    threads: int = 256


CASES = tuple(Case(f"{'fused' if f else 'store'} R {r}{', 128 threads' if t == 128 else ''}", f, r, t)
              for f in (False, True) for r, t in ((1, 256), (5, 256), (8, 256), (8, 128)))


def build(compiler: str, arch: str, out: Path, tasks: Path = TASKS) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{tasks / 'hopper'}", f"-I{tasks / 'common'}",
           f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}", str(HARNESS), "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.swa_run.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 7 + [ctypes.c_int,
                                                                        ctypes.POINTER(ctypes.c_longlong)]
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def tables() -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (10000.0 ** (torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE))
    ang = torch.arange(POSITIONS, dtype=torch.float64)[:, None] * inv[None]
    return ang.cos().bfloat16(), ang.sin().bfloat16()


def inputs(case: Case, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    x = (3 * torch.randn(case.rows, STRIDE, generator=g)).bfloat16()
    x[0, KV_OFF:KV_OFF + 32] *= 1e-6  # a group under the amax clamp
    return x, (1 + 0.1 * torch.randn(D, generator=g)).bfloat16()


def run(lib: ctypes.CDLL, case: Case, x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        reps: int = 1) -> tuple[list[torch.Tensor], int]:
    ring = torch.full((SLOTS, RECORD), SENTINEL, dtype=torch.uint8)
    rows = torch.zeros(case.rows, SLIDING, D).bfloat16()
    valid = torch.zeros(case.rows, SLIDING, dtype=torch.int32)
    cycles = ctypes.c_longlong(0)
    rc = lib.swa_run(int(case.fused), case.threads, case.rows, KV_LEN, POSITIONS, _p(x), _p(w), _p(cos), _p(sin),
                     _p(ring), _p(rows), _p(valid), reps, ctypes.byref(cycles))
    if rc != 0:
        raise RuntimeError(f"swa_run({case.name}): CUDA error {rc}")
    return ([ring, rows, valid] if case.fused else [ring]), cycles.value


def records(x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The store's arithmetic in torch: [rows, RECORD] uint8."""
    rows = x.shape[0]
    kv = x[:, KV_OFF:KV_OFF + D].float()
    r = torch.rsqrt((kv * kv).sum(-1, keepdim=True) / D + EPS)
    y = ((kv * r).bfloat16().float() * w.float()).bfloat16().float()
    pos = torch.arange(KV_LEN - rows, KV_LEN)
    c, s = cos[pos].float(), sin[pos].float()
    a, b = y[:, D - ROPE::2].clone(), y[:, D - ROPE + 1::2].clone()
    y[:, D - ROPE::2] = (a * c - b * s).bfloat16().float()
    y[:, D - ROPE + 1::2] = (a * s + b * c).bfloat16().float()
    g = y.reshape(rows, D // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    sf = ((amax / 448.0).view(torch.int32) + 0x007FFFFF & 0x7F800000).view(torch.float32)
    codes = (g * (1.0 / sf)).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).reshape(rows, D)
    scales = ((sf.view(torch.int32) >> 23) & 0xFF).to(torch.uint8).reshape(rows, D // 32)
    return torch.cat([codes, scales], dim=1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", help="also run every case at this git ref's headers: bit-identical outputs")
    p.add_argument("--time", action="store_true", help="clock64 cycles of one warm task at R = 1, 5, 8")
    a = p.parse_args(argv)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"SWA-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    cos, sin = tables()
    ok = True

    def timing(lib: ctypes.CDLL, label: str) -> None:
        g = torch.Generator().manual_seed(a.seed)
        for fused in (False, True):
            for r in (1, 5, 8):
                case = Case("timed", fused, r)
                cycles = run(lib, case, *inputs(case, g), cos, sin, reps=20)[1]
                print(f"SWA-TASK-TIME {'fused' if fused else 'store'} R {r}: {cycles} cycles ({label})")

    try:
        with tempfile.TemporaryDirectory(prefix="swa-device-check.") as tmp:
            lib = build(compiler, arch, Path(tmp) / "harness.so")
            print(f"SWA-DEVICE-CHECK: sm_{arch}; KV rows of {D} (RoPE on the last {ROPE}, interleaved), a "
                  f"{SLIDING}-row window, ring of {SLOTS}, the pass ending at position {KV_LEN - 1}")
            g = torch.Generator().manual_seed(a.seed)
            ours = []
            for case in CASES:
                x, w = inputs(case, g)
                outs, _ = run(lib, case, x, w, cos, sin)
                ring = outs[0]
                slots = torch.arange(KV_LEN - case.rows, KV_LEN) % SLOTS
                want = records(x, w, cos, sin)
                got = ring[slots]
                off = int((got[:, :D] != want[:, :D]).sum())
                scales_ok = bool((got[:, D:] == want[:, D:]).all())
                rest = torch.ones(SLOTS, dtype=torch.bool)
                rest[slots] = False
                clean = bool((ring[rest] == SENTINEL).all())
                good = off <= want[:, :D].numel() // 1000 and scales_ok and clean
                ok &= good
                ours.append(outs)
                print(f"SWA-DEVICE-CHECK {case.name}: {'ok' if good else 'FAIL'} codes {off} of {case.rows * D} off, "
                      f"scales {'equal' if scales_ok else 'DIFFER'}, other slots {'untouched' if clean else 'WRITTEN'}")
            if a.time:
                timing(lib, "this tree")
            if a.baseline:
                base = Path(tmp) / "base"
                shutil.copytree(TASKS / "common", base / "common")
                shutil.copytree(TASKS / "hopper", base / "hopper")
                for header in HEADERS:
                    (base / "hopper" / Path(header).name).write_bytes(subprocess.run(
                        ["git", "show", f"{a.baseline}:{header}"], check=True, capture_output=True,
                        cwd=HERE.parents[3]).stdout)
                old = build(compiler, arch, Path(tmp) / "base.so", tasks=base)
                g = torch.Generator().manual_seed(a.seed)
                same = 0
                for case, mine in zip(CASES, ours, strict=True):
                    theirs = run(old, case, *inputs(case, g), cos, sin)[0]
                    same += all(bool((x.view(torch.uint8) == y.view(torch.uint8)).all())
                                for x, y in zip(mine, theirs, strict=True))
                ok &= same == len(CASES)
                print(f"SWA-DEVICE-CHECK bit-identical to {a.baseline}: {same} of {len(CASES)} cases "
                      f"({'ok' if same == len(CASES) else 'FAIL'})")
                if a.time:
                    timing(old, f"baseline {a.baseline}")
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"SWA-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"SWA-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases at R 1, 5, 8: the stored KV records "
          f"against the store's arithmetic in torch, the rest of the ring untouched")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

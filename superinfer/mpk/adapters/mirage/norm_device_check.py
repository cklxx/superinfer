"""NORM-DEVICE-CHECK: q_a_norm at R > 1 on a CUDA device, against the CPU runtime's rmsnorm, on the narrow q_a view.

    python -m superinfer.mpk.adapters.mirage.norm_device_check [--rows 8]

q_a is the first q_lora_rank (1280) columns of q_a_kv, whose rows are q_lora_rank + head_dim (1792) apart. Builds
norm_device_harness.cu (runtime/tasks/hopper/rmsnorm_hopper.cuh) for the local card and normalises R rows of q_a two
ways: one task over the R rows (wire's rows-bounded rmsnorm, which the task steps by its width, not the view's
stride) and one row a task (grid R, each task's input the view's row; what wire registers for a strided input). Each
row must be within one BF16 ulp of its largest |output| of adapters/cpu/runtime.py's rmsnorm on the same q_a_kv.
PASS needs the per-row layout to match at every live count (R, 3, 1); the one-task layout is printed for the record
(it reads row t from inside row 0's kv part for t >= 1). Last line `NORM-DEVICE-CHECK: PASS|FAIL`, or
`NORM-DEVICE-CHECK: SKIP <why>` without nvcc or a device.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from superinfer.mpk.adapters.cpu.runtime import _rmsnorm
from superinfer.mpk.adapters.mirage.hc_device_check import RELEASE, TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "norm_device_harness.cu"


def build(compiler: str, arch: str, out: Path, rows: int, width: int, stride: int) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{TASKS / 'hopper'}", f"-I{TASKS / 'common'}",
           f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}", f"-DNORM_ROWS={rows}", f"-DNORM_WIDTH={width}",
           f"-DNORM_STRIDE={stride}", str(HARNESS), "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.norm_run.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_float, ctypes.c_int, ctypes.c_int]
    return lib


def ulps(got: torch.Tensor, want: torch.Tensor) -> float:
    """max |got - want| over one BF16 ulp of the row's largest |want| (2^-7 max |want|)."""
    return float((got.double() - want.double()).abs().max()) / max(float(want.abs().max()) * 2**-7, 2**-133)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    cfg = json.loads(RELEASE.read_text())
    cfg = cfg.get("text_config", cfg)
    width, eps = cfg["q_lora_rank"], float(cfg["rms_norm_eps"])
    stride = width + cfg["head_dim"]
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"NORM-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    g = torch.Generator().manual_seed(a.seed)
    q_a_kv = torch.randn(a.rows, stride, generator=g).bfloat16()
    q_a_kv[:, width:] *= 8  # the kv part apart from q_a: a row read from it is far off
    weight = (torch.rand(width, generator=g) + 0.5).bfloat16()
    rt = SimpleNamespace(cfg={"q_lora_rank": width, "rms_norm_eps": eps}, weight=lambda op: weight)
    op = SimpleNamespace(inputs=("q_a",), outputs=("q_a_norm",))
    want = _rmsnorm(rt, op, {"q_a_kv": q_a_kv}, 0, 0)["q_a_norm"]
    ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="norm-device-check.") as tmp:
            lib = build(compiler, arch, Path(tmp) / "harness.so", a.rows, width, stride)
            for per_row, label in ((1, "one row a task"), (0, "one task over the rows")):
                for live in sorted({a.rows, 3, 1}, reverse=True):
                    out = torch.zeros(a.rows, width, dtype=torch.bfloat16)
                    rc = lib.norm_run(ctypes.c_void_p(q_a_kv.data_ptr()), ctypes.c_void_p(weight.data_ptr()),
                                      ctypes.c_void_p(out.data_ptr()), eps, per_row, live)
                    if rc != 0:
                        raise RuntimeError(f"norm_run: CUDA error {rc}")
                    worst = max(ulps(out[t].float(), want[t]) for t in range(live))
                    good = worst <= 1
                    if per_row:
                        ok &= good
                    print(f"NORM-DEVICE-CHECK q_a_norm {label}, {live} of {a.rows} rows live: "
                          f"{'ok' if good else 'differs'}, {worst:.2f} of one BF16 ulp"
                          f"{'' if per_row else ' (wire before the fix; for the record)'}")
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"NORM-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"NORM-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} q_a_norm one row a task on the narrow q_a view "
          f"(width {width}, row stride {stride}) at R {a.rows}: within one BF16 ulp of the CPU runtime")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

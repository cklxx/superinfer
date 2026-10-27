"""HC-DEVICE-CHECK: the SM90 hyper-connection tasks on a CUDA device, against the CPU runtime's hc ops.

    python -m superinfer.mpk.adapters.mirage.hc_device_check [--config CONFIG] [--rows R] [--threads 128,256]

Builds hc_device_harness.cu (runtime/tasks/hopper/v41_hc_hopper.cuh, one block per task, the config's hc_mult and
hidden size) for the local card with nvcc, runs each task on seeded random inputs, and compares it with the op of the
same name in adapters/cpu/runtime.py on the same inputs, stored at the CPU runtime's widths (trunk and x BF16, mixes
fp32). The bound is one BF16 ulp of the CPU value (2^-7 |want|): the device sums in another order. The tasks are SIMT
only, so an SM89 card runs them. Prints one line per task and `HC-DEVICE-CHECK: PASS|FAIL` with the largest error,
or `HC-DEVICE-CHECK: SKIP <why>` without nvcc or a device.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from superinfer.mpk.adapters.cpu.runtime import _GLUE, _stored
from superinfer.mpk.builders.deepseek_v4_1 import hc_attrs

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "hc_device_harness.cu"
TASKS = HERE / "runtime" / "tasks"
RELEASE = HERE.parents[3] / "tests/server/models/checkpoints/deepseek_v4_1/config.json"


def nvcc() -> str | None:
    for root in (os.environ.get("CUDA_HOME"), None, str(Path.home() / ".cache/superinfer/cuda-12.8")):
        found = shutil.which("nvcc") if root is None else (Path(root) / "bin/nvcc")
        if found and Path(found).exists():
            return str(found)
    return None


def device_arch() -> str | None:
    """The first card's compute capability as nvcc spells it (89, 90a), or None without one."""
    try:
        cap = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], check=True,
                             capture_output=True, text=True).stdout.split()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None
    major, minor = cap.split(".")
    return f"{major}{minor}" + ("a" if major == "9" else "")


def build(compiler: str, arch: str, out: Path, *, batch: int, hc: int, hidden: int, iters: int) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{TASKS / 'hopper'}", f"-I{TASKS / 'common'}",
           f"-I{HERE / 'runtime/include/mirage/persistent_kernel'}", f"-DHC_BATCH={batch}", f"-DHC_MULT={hc}",
           f"-DHC_HIDDEN={hidden}", f"-DHC_ITERS={iters}", str(HARNESS), "-o", str(out)]
    host = os.environ.get("NVCC_CCBIN") or shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.hc_prenorm.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_float, ctypes.c_int]
    lib.hc_split.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_float, ctypes.c_float, ctypes.c_int]
    lib.hc_sinkhorn.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_int]
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def cpu_op(name: str, attrs: dict, env: dict, weights: dict | None = None) -> dict:
    """adapters/cpu/runtime.py's op `name` on `env`, each output stored at the CPU runtime's width."""
    rt = SimpleNamespace(weight=lambda op, key: weights[key.rsplit("_", 1)[1]])
    op = SimpleNamespace(name=name, attrs=dict(attrs, site="attn"))
    return {k: _stored(k, v) for k, v in _GLUE[name](rt, op, env, 0, 0).items()}


def worst(got: torch.Tensor, want: torch.Tensor) -> tuple[float, float]:
    """(max |got - want|, max of that over one BF16 ulp of want); the second <= 1 passes."""
    d = (got.double() - want.double()).abs()
    ulp = (want.double().abs() * 2**-7).clamp_min(2**-133)
    return float(d.max()), float((d / ulp).max())


def check(lib: ctypes.CDLL, attrs: dict, batch: int, hidden: int, threads: int, seed: int) -> list[tuple]:
    hc, mixes = attrs["hc_mult"], (2 + attrs["hc_mult"]) * attrs["hc_mult"]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, hidden, generator=g).bfloat16()
    trunk = torch.randn(batch, hc, hidden, generator=g).bfloat16()
    w = {"fn": torch.randn(mixes, hc * hidden, generator=g) * 0.02, "scale": torch.rand(3, generator=g) + 0.5,
         "base": torch.randn(mixes, generator=g)}
    m = torch.randn(batch, mixes, generator=g)
    pre = torch.rand(batch, hc, generator=g)
    post = torch.rand(batch, hc, generator=g) * 2
    comb = torch.randn(batch, hc, hc, generator=g)
    rows = []

    def run(fn: str, *args: Any) -> None:
        rc = getattr(lib, fn)(*args, threads)
        if rc != 0:
            raise RuntimeError(f"{fn}: CUDA error {rc}")

    want = cpu_op("hc_expand", attrs, {"x": x})
    got = {"hc_trunk": torch.empty_like(trunk), "hc_pre_mix": torch.empty(batch, hc)}
    run("hc_expand", _p(x), _p(got["hc_trunk"]), _p(got["hc_pre_mix"]))
    rows += [("hc_expand", k, *worst(got[k], want[k])) for k in want]

    want = cpu_op("hc_pre_apply", attrs, {"hc_trunk": trunk, "hc_pre_mix": pre})["x"]
    out = torch.empty(batch, hidden, dtype=torch.bfloat16)
    run("hc_pre_apply", _p(trunk), _p(pre), _p(out))
    rows.append(("hc_pre_apply", "x", *worst(out, want)))

    want = cpu_op("hc_prenorm", attrs, {"hc_trunk": trunk}, w)["hc_mixes"]
    out = torch.empty(batch, mixes)
    run("hc_prenorm", _p(trunk), _p(w["fn"]), _p(out), attrs["norm_eps"])
    rows.append(("hc_prenorm", "hc_mixes", *worst(out, want)))

    want = cpu_op("hc_split_mixes", attrs, {"hc_mixes": m}, w)
    got = {"hc_pre_mix": torch.empty(batch, hc), "hc_post_mix": torch.empty(batch, hc),
           "hc_comb": torch.empty(batch, hc, hc)}
    run("hc_split", _p(m), _p(w["scale"]), _p(w["base"]), *(_p(got[k]) for k in got), attrs["pre_eps"],
        attrs["post_mult"])
    rows += [("hc_split_mixes", k, *worst(got[k], want[k])) for k in want]

    want = cpu_op("hc_sinkhorn", attrs, {"hc_comb": comb})["hc_comb"]
    out = comb.clone()
    run("hc_sinkhorn", _p(out), attrs["sinkhorn_eps"])
    rows.append(("hc_sinkhorn", "hc_comb", *worst(out, want)))

    want = cpu_op("hc_post", attrs, {"x": x, "hc_trunk": trunk, "hc_post_mix": post, "hc_comb": comb})["hc_trunk"]
    out = torch.empty_like(trunk)
    run("hc_post", _p(x), _p(trunk), _p(post), _p(comb), _p(out))
    rows.append(("hc_post", "hc_trunk", *worst(out, want)))
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=RELEASE, help="config.json for hc_mult, hidden_size and the eps")
    p.add_argument("--rows", "--batch", dest="batch", type=int, default=2,
                   help="R, the trunk's rows (the plan's batch; DSpark multi-row runs R = 6)")
    p.add_argument("--threads", default="128,256", help="blockDim.x values, each a multiple of 32")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    t = cfg.get("text_config", cfg)
    attrs, hidden = hc_attrs(t), int(t["hidden_size"])
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"HC-DEVICE-CHECK: SKIP {'no nvcc (CUDA_HOME, PATH, ~/.cache/superinfer/cuda-12.8)' if compiler is None else 'no CUDA device (nvidia-smi)'}")
        return 0
    try:
        with tempfile.TemporaryDirectory(prefix="hc-device-") as tmp:
            lib = build(compiler, arch, Path(tmp) / "harness.so", batch=a.batch, hc=attrs["hc_mult"], hidden=hidden,
                        iters=attrs["iters"])
            if lib.hc_device_count() < 1:
                print("HC-DEVICE-CHECK: SKIP no CUDA device (cudaGetDeviceCount)")
                return 0
            rows = []
            for threads in (int(n) for n in a.threads.split(",")):
                for task, key, err, ulps in check(lib, attrs, a.batch, hidden, threads, a.seed):
                    rows.append((err, ulps))
                    print(f"HC-DEVICE-CHECK {task} {key} ({threads} threads): max |d| {err:.3e}, {ulps:.3f} BF16 ulp")
    except subprocess.CalledProcessError as exc:
        print(f"HC-DEVICE-CHECK: FAIL nvcc: {' '.join(exc.stderr.split())[:400]}")
        return 1
    except Exception as exc:  # one verdict line, whatever failed
        print(f"HC-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(exc).split())}")
        return 1
    err, ulps = max(r[0] for r in rows), max(r[1] for r in rows)
    ok = ulps <= 1.0
    print(f"HC-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} sm_{arch}, 6 hc tasks x {len(a.threads.split(','))} block "
          f"sizes, hc_mult {attrs['hc_mult']}, hidden {hidden}, R {a.batch} rows: max |d| {err:.3e}, "
          f"{ulps:.3f} BF16 ulp (bound 1)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""HC-DEVICE-CHECK: the SM90 hyper-connection tasks on a CUDA device, against the CPU runtime's hc ops.

    python -m superinfer.mpk.adapters.mirage.hc_device_check [--config CONFIG] [--rows R] [--active N] [--threads 128,256]

Builds hc_device_harness.cu (runtime/tasks/hopper/v41_hc_hopper.cuh, one block per task, the config's hc_mult and
hidden size) for the local card with nvcc, runs each task on seeded random inputs, and compares it with the op of
the same name in adapters/cpu/runtime.py on the same inputs, stored at the CPU runtime's widths (trunk and x BF16,
mixes fp32). A fused task is compared with its ops in turn: pre_apply_norm (patch 0021) hc_pre_apply then
rmsnorm_hopper; post_pre_apply[_norm] (0022) hc_post then those; prenorm_wide (0023) hc_prenorm over --split tasks
then hc_split_mixes; split_sinkhorn and prenorm_wide_sinkhorn (0034) those then hc_sinkhorn; ar_post[_norm] (0044,
MPK_HC_AR_POST: post_pre_apply per allreduce tile, then its norm task) must give post_pre_apply[_norm]'s bytes. The bound is one BF16
ulp of the CPU value (2^-7 |want|, at least 1e-6) per rounding the reference cannot pin (two for a fused norm: its
x, then its output): the device sums in another order. The tasks are SIMT only, so an SM89 card runs them. Prints
one line per task and `HC-DEVICE-CHECK: PASS|FAIL` with the largest error, or `HC-DEVICE-CHECK: SKIP <why>`
without nvcc or a device. --active N (< R) passes the tasks a step of N rows, as an R-row plan's step of fewer
tokens does (patch 0019): rows below N are checked as above, rows from N on must come back as they went in.
--time instead prints each task's kernel-only microseconds (`HC-TASK-TIME`), warm; with --cold each launch starts
from a flushed L2 (twice the card's L2 written between launches, untimed). --row-tasks runs pre_apply_norm,
split[_partial][_sinkhorn] and post_pre_apply[_norm] as an R-row plan does by default (patch 0035): one block per
row, BATCH 1, its operands offset to its row.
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

from superinfer.mpk.adapters.cpu.runtime import _GLUE, _KERNELS, _stored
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


def build(compiler: str, arch: str, out: Path, *, batch: int, hc: int, hidden: int, iters: int,
          split: int = 64) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{TASKS / 'hopper'}", f"-I{TASKS / 'common'}",
           f"-I{HERE / 'runtime/include/mirage/persistent_kernel'}", f"-DHC_BATCH={batch}", f"-DHC_MULT={hc}",
           f"-DHC_HIDDEN={hidden}", f"-DHC_ITERS={iters}", f"-DHC_SPLIT={split}", str(HARNESS), "-o", str(out)]
    host = os.environ.get("NVCC_CCBIN") or shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.hc_pre_apply_norm.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.hc_post_pre_apply.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.hc_ar_post.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.hc_norm_xq.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.hc_prenorm_wide.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_float] * 4 + [ctypes.c_int, ctypes.c_int]
    lib.hc_split_sinkhorn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_float] * 3 + [ctypes.c_int, ctypes.c_int]
    lib.hc_time.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.hc_prenorm.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.hc_split.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.hc_sinkhorn.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.hc_row_tasks.argtypes = [ctypes.c_int]
    lib.hc_cold.argtypes = [ctypes.c_int]
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def cpu_op(name: str, attrs: dict, env: dict, weights: dict | None = None) -> dict:
    """adapters/cpu/runtime.py's op `name` on `env`, each output stored at the CPU runtime's width."""
    rt = SimpleNamespace(weight=lambda op, key: weights[key.rsplit("_", 1)[1]])
    op = SimpleNamespace(name=name, attrs=dict(attrs, site="attn"))
    return {k: _stored(k, v) for k, v in _GLUE[name](rt, op, env, 0, 0).items()}


FLOOR = 1e-6  # the bound's floor: where fp32 sums cancel to near zero, the order of the sum shows, not an ulp


def worst(got: torch.Tensor, want: torch.Tensor) -> tuple[float, float]:
    """(max |got - want|, max of that over one BF16 ulp of want, at least FLOOR); the second <= 1 passes."""
    d = (got.double() - want.double()).abs()
    ulp = (want.double().abs() * 2**-7).clamp_min(FLOOR)
    return float(d.max()), float((d / ulp).max())


# --time: hc_time's order (hc_device_harness.cu)
HC_TIME_TASKS = ("hc_pre_apply", "hc_pre_apply_norm ROWS", "hc_prenorm", "hc_prenorm_partial (x SPLIT CTAs)",
                 "hc_split_mixes", "hc_split_partial", "hc_sinkhorn", "hc_split_partial_sinkhorn ROWS", "hc_post",
                 "hc_post_pre_apply_norm ROWS")
SENTINEL = 7.0  # what a row past the active ones holds before and after a task (exact in BF16)


# FP8 rows (patch 0047): the norm's xq and the SwiGLU W13's actq, the routed MoE's mma B
def fp8_row_bytes(k: int) -> int:
    """v41_fp8_row_bytes: K codes, then K / 32 scale bytes padded to 16."""
    return k + (k // 32 + 15) // 16 * 16


# a 32-group's code order in an FP8 row: byte 8 c + 4 h + i holds value 8 c + 2 i + h (the m16n8k32 B fragment)
FP8_ORDER = torch.tensor([8 * c + 2 * i + h for c in range(4) for h in range(2) for i in range(4)])


def fp8_rows(x: torch.Tensor) -> torch.Tensor:
    """x [..., K] -> uint8 [..., fp8_row_bytes(K)]: _act_quant's E4M3 codes in FP8_ORDER, then its UE8M0 scales."""
    k = x.shape[-1]
    blocks = x.to(torch.bfloat16).float().reshape(*x.shape[:-1], k // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    sf = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    sf = ((sf.view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    codes = (blocks / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)[..., FP8_ORDER]
    out = torch.zeros(*x.shape[:-1], fp8_row_bytes(k), dtype=torch.uint8)
    out[..., :k] = codes.reshape(*x.shape[:-1], k)
    out[..., k:k + k // 32] = (sf.view(torch.int32) >> 23).to(torch.uint8)[..., 0]
    return out


def fp8_decode(rows: torch.Tensor, k: int) -> torch.Tensor:
    """fp8_rows' inverse: the bf16 values the codes and scales stand for."""
    codes = rows[..., :k].reshape(*rows.shape[:-1], k // 32, 32)
    natural = torch.empty_like(codes)
    natural[..., FP8_ORDER] = codes
    scale = (rows[..., k:k + k // 32].to(torch.int32) << 23).view(torch.float32)[..., None]
    return (natural.view(torch.float8_e4m3fn).float() * scale).reshape(*rows.shape[:-1], k).bfloat16()


def check(lib: ctypes.CDLL, attrs: dict, batch: int, hidden: int, threads: int, seed: int,
          active: int | None = None) -> list[tuple]:
    n = batch if active is None else active
    hc, mixes = attrs["hc_mult"], (2 + attrs["hc_mult"]) * attrs["hc_mult"]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, hidden, generator=g).bfloat16()
    trunk = torch.randn(batch, hc, hidden, generator=g).bfloat16()
    w = {"fn": torch.randn(mixes, hc * hidden, generator=g) * 0.02, "scale": torch.rand(3, generator=g) + 0.5,
         "base": torch.randn(mixes, generator=g), "norm": (torch.rand(hidden, generator=g) + 0.5).bfloat16()}
    m = torch.randn(batch, mixes, generator=g)
    pre = torch.rand(batch, hc, generator=g)
    post = torch.rand(batch, hc, generator=g) * 2
    comb = torch.randn(batch, hc, hc, generator=g)
    rows = []

    def run(fn: str, *args: Any) -> None:
        rc = getattr(lib, fn)(*args, n, threads)
        if rc != 0:
            raise RuntimeError(f"{fn}: CUDA error {rc}")

    def blank(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.full(shape, SENTINEL, dtype=dtype)

    def compare(task: str, key: str, got: torch.Tensor, want: torch.Tensor, before: torch.Tensor,
                steps: int = 1) -> None:
        """Rows below n against the CPU op; rows from n on as they went in. `steps`: the BF16 roundings in the task
        that the reference cannot pin (a fused norm rounds its x, then its output), one ulp of bound each; the ulps
        reported are per step."""
        if not torch.equal(got[n:], before[n:]):
            raise RuntimeError(f"{task} {key}: wrote a row at or past the active {n} of {batch}")
        err, ulps = worst(got[:n], want[:n])
        rows.append((task, key, err, ulps / steps))

    def same_bytes(task: str, fused: dict, separate: dict) -> None:
        for key, value in fused.items():
            same = torch.equal(value.view(torch.uint8), separate[key].view(torch.uint8))
            rows.append((task, f"{key} bytes = unfused", 0.0 if same else float("inf"), 0.0 if same else float("inf")))

    want = cpu_op("hc_expand", attrs, {"x": x})
    got = {"hc_trunk": blank(*trunk.shape, dtype=torch.bfloat16), "hc_pre_mix": blank(batch, hc)}
    before = {k: v.clone() for k, v in got.items()}
    run("hc_expand", _p(x), _p(got["hc_trunk"]), _p(got["hc_pre_mix"]))
    for k in want:
        compare("hc_expand", k, got[k], want[k], before[k])

    want = cpu_op("hc_pre_apply", attrs, {"hc_trunk": trunk, "hc_pre_mix": pre})["x"]
    out = blank(batch, hidden, dtype=torch.bfloat16)
    before = out.clone()
    run("hc_pre_apply", _p(trunk), _p(pre), _p(out))
    compare("hc_pre_apply", "x", out, want, before)

    # pre_apply with its sub-layer's rmsnorm as the epilogue (patch 0021): the CPU's hc_pre_apply, stored, then its
    # rmsnorm_hopper op
    x_pre = cpu_op("hc_pre_apply", attrs, {"hc_trunk": trunk, "hc_pre_mix": pre})["x"]
    norm = SimpleNamespace(inputs={"x": None}, outputs={"x_norm": None})
    rt = SimpleNamespace(cfg={"rms_norm_eps": attrs["norm_eps"]}, weight=lambda op: w["norm"])
    want = _stored("x_norm", _KERNELS["rmsnorm_hopper"](rt, norm, {"x": x_pre}, 0, 0)["x_norm"])
    out = blank(batch, hidden, dtype=torch.bfloat16)
    before = out.clone()
    run("hc_pre_apply_norm", _p(trunk), _p(pre), _p(w["norm"]), _p(out), attrs["norm_eps"])
    compare("hc_pre_apply_norm", "x_norm", out, want, before, steps=2)

    want = cpu_op("hc_prenorm", attrs, {"hc_trunk": trunk}, w)["hc_mixes"]
    out = blank(batch, mixes)
    before = out.clone()
    run("hc_prenorm", _p(trunk), _p(w["fn"]), _p(out), attrs["norm_eps"])
    compare("hc_prenorm", "hc_mixes", out, want, before)

    # prenorm over the K-split tasks, then the split from their partials (patch 0023), without and with Sinkhorn in
    # the split's task (patch 0034): against the CPU prenorm, split_mixes and hc_sinkhorn in turn (the mixes stay fp32
    # between them, as the partials do)
    split = cpu_op("hc_split_mixes", attrs, {"hc_mixes": cpu_op("hc_prenorm", attrs, {"hc_trunk": trunk}, w)["hc_mixes"]},
                   w)
    sunk = dict(split, hc_comb=cpu_op("hc_sinkhorn", attrs, {"hc_comb": split["hc_comb"]})["hc_comb"])
    for task, want, sk_eps in (("hc_prenorm_wide", split, -1.0), ("hc_prenorm_wide_sinkhorn", sunk,
                                                                   attrs["sinkhorn_eps"])):
        got = {"hc_pre_mix": blank(batch, hc), "hc_post_mix": blank(batch, hc), "hc_comb": blank(batch, hc, hc)}
        before = {k: v.clone() for k, v in got.items()}
        run("hc_prenorm_wide", _p(trunk), _p(w["fn"]), _p(w["scale"]), _p(w["base"]), *(_p(got[k]) for k in got),
            attrs["norm_eps"], attrs["pre_eps"], attrs["post_mult"], sk_eps)
        for k in want:
            compare(task, k, got[k], want[k], before[k])
        if sk_eps < 0:
            separate_wide = {key: value.clone() for key, value in got.items()}
            run("hc_sinkhorn", _p(separate_wide["hc_comb"]), attrs["sinkhorn_eps"])
        else:
            same_bytes("hc_prenorm_wide_sinkhorn identity", got, separate_wide)

    # the split with Sinkhorn on its comb in the same task (patch 0034)
    split = cpu_op("hc_split_mixes", attrs, {"hc_mixes": m}, w)
    want = dict(split, hc_comb=cpu_op("hc_sinkhorn", attrs, {"hc_comb": split["hc_comb"]})["hc_comb"])
    got = {"hc_pre_mix": blank(batch, hc), "hc_post_mix": blank(batch, hc), "hc_comb": blank(batch, hc, hc)}
    before = {k: v.clone() for k, v in got.items()}
    run("hc_split_sinkhorn", _p(m), _p(w["scale"]), _p(w["base"]), *(_p(got[k]) for k in got), attrs["pre_eps"],
        attrs["post_mult"], attrs["sinkhorn_eps"])
    for k in want:
        compare("hc_split_sinkhorn", k, got[k], want[k], before[k])
    fused_split = {key: value.clone() for key, value in got.items()}

    want = cpu_op("hc_split_mixes", attrs, {"hc_mixes": m}, w)
    got = {"hc_pre_mix": blank(batch, hc), "hc_post_mix": blank(batch, hc), "hc_comb": blank(batch, hc, hc)}
    before = {k: v.clone() for k, v in got.items()}
    run("hc_split", _p(m), _p(w["scale"]), _p(w["base"]), *(_p(got[k]) for k in got), attrs["pre_eps"],
        attrs["post_mult"])
    for k in want:
        compare("hc_split_mixes", k, got[k], want[k], before[k])
    run("hc_sinkhorn", _p(got["hc_comb"]), attrs["sinkhorn_eps"])
    same_bytes("hc_split_sinkhorn identity", fused_split, got)

    want = cpu_op("hc_sinkhorn", attrs, {"hc_comb": comb})["hc_comb"]
    out = comb.clone()
    run("hc_sinkhorn", _p(out), attrs["sinkhorn_eps"])
    compare("hc_sinkhorn", "hc_comb", out, want, comb)

    want = cpu_op("hc_post", attrs, {"x": x, "hc_trunk": trunk, "hc_post_mix": post, "hc_comb": comb})["hc_trunk"]
    out = blank(*trunk.shape, dtype=torch.bfloat16)
    before = out.clone()
    run("hc_post", _p(x), _p(trunk), _p(post), _p(comb), _p(out))
    compare("hc_post", "hc_trunk", out, want, before)

    # post, then the next site's pre_apply on the trunk it stored, without and with the rmsnorm (patch 0022): trunk'
    # against the CPU hc_post, x against the CPU hc_pre_apply (then rmsnorm_hopper) of the trunk' the task stored, so
    # each step is held to its own bound (a trunk' value one rounding away would otherwise move x past it)
    for fused, weight in (("hc_post_pre_apply", None), ("hc_post_pre_apply_norm", w["norm"])):
        out, y = blank(*trunk.shape, dtype=torch.bfloat16), blank(batch, hidden, dtype=torch.bfloat16)
        before, before_y = out.clone(), y.clone()
        run("hc_post_pre_apply", _p(x), _p(trunk), _p(post), _p(comb), _p(pre),
            None if weight is None else _p(weight), _p(out), _p(y), attrs["norm_eps"])
        compare(fused, "hc_trunk", out, want, before)
        want_y = cpu_op("hc_pre_apply", attrs, {"hc_trunk": out, "hc_pre_mix": pre})["x"]
        if weight is not None:
            want_y = _stored("x_norm", _KERNELS["rmsnorm_hopper"](rt, norm, {"x": want_y}, 0, 0)["x_norm"])
        compare(fused, "x" if weight is None else "x_norm", y, want_y, before_y, steps=1 if weight is None else 2)
        # the same post in the allreduce's tiles, then its norm task (MPK_HC_AR_POST, patch 0044): the same bytes
        out2, y2 = blank(*trunk.shape, dtype=torch.bfloat16), blank(batch, hidden, dtype=torch.bfloat16)
        run("hc_ar_post", _p(x), _p(trunk), _p(post), _p(comb), _p(pre), None if weight is None else _p(weight),
            _p(out2), _p(y2), attrs["norm_eps"])
        for key, got, ref in (("hc_trunk", out2, out), ("x" if weight is None else "x_norm", y2, y)):
            same = torch.equal(got.view(torch.int16), ref.view(torch.int16))
            rows.append((fused.replace("hc_post_pre_apply", "hc_ar_post"), f"{key} bytes = {fused}'s",
                         float((got.double() - ref.double()).abs().max()), 0.0 if same else float("inf")))
    # the norm task with its xq output (patch 0047, MPK_MOE_MMA=fp8): x_norm as the CPU rmsnorm, xq its fp8_rows
    # (the codes and scales; the padding past them is no one's)
    y, xq = blank(batch, hidden, dtype=torch.bfloat16), torch.full((batch, fp8_row_bytes(hidden)), 0xA5, dtype=torch.uint8)
    before, before_q = y.clone(), xq.clone()
    run("hc_norm_xq", _p(x), _p(w["norm"]), _p(y), _p(xq), attrs["norm_eps"])
    compare("hc_norm xq", "x_norm", y, _stored("x_norm", _KERNELS["rmsnorm_hopper"](rt, norm, {"x": x}, 0, 0)["x_norm"]),
            before)
    if not torch.equal(xq[n:], before_q[n:]):
        raise RuntimeError(f"hc_norm xq: wrote an xq row at or past the active {n} of {batch}")
    k = hidden + hidden // 32
    ref = fp8_rows(y[:n])[:, :k]
    rows.append(("hc_norm xq", "xq bytes = fp8_rows(x_norm)", float((xq[:n, :k].int() - ref.int()).abs().max()),
                 0.0 if torch.equal(xq[:n, :k], ref) else float("inf")))
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=RELEASE, help="config.json for hc_mult, hidden_size and the eps")
    p.add_argument("--rows", "--batch", dest="batch", type=int, default=2,
                   help="R, the trunk's rows (the plan's batch; DSpark multi-row runs R = 6)")
    p.add_argument("--active", type=int, help="N < R: the tasks run a step of N rows (patch 0019's row count); rows "
                   "from N on must come back unchanged [R]")
    p.add_argument("--threads", default="128,256", help="blockDim.x values, each a multiple of 32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", type=int, default=64, help="G, the wide prenorm's tasks (MPK_HC_PRENORM_SPLIT) [64]")
    p.add_argument("--row-tasks", action="store_true", help="pre_apply_norm, split[_partial][_sinkhorn] and "
                   "post_pre_apply[_norm] as one task per row, R blocks (patch 0035)")
    p.add_argument("--time", action="store_true", help="instead of the check: kernel-only microseconds per launch of "
                   "each task at R rows, warmed up, one `HC-TASK-TIME <task> <us>` line each")
    p.add_argument("--cold", action="store_true", help="with --time: each launch after an L2 flush (warm otherwise)")
    a = p.parse_args(argv)
    if a.active is not None and not 1 <= a.active <= a.batch:
        print(f"HC-DEVICE-CHECK: FAIL --active {a.active} outside [1, R = {a.batch}]")
        return 1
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
                        iters=attrs["iters"], split=a.split)
            if lib.hc_device_count() < 1:
                print("HC-DEVICE-CHECK: SKIP no CUDA device (cudaGetDeviceCount)")
                return 0
            lib.hc_row_tasks(int(a.row_tasks))
            lib.hc_cold(int(a.cold))
            if a.time:
                for threads in (int(n) for n in a.threads.split(",")):
                    us = (ctypes.c_float * len(HC_TIME_TASKS))()
                    rc = lib.hc_time(ctypes.addressof(us), a.active or a.batch, threads, 200)
                    if rc != 0:
                        raise RuntimeError(f"hc_time: CUDA error {rc}")
                    for task, t in zip(HC_TIME_TASKS, us, strict=True):
                        task = task.replace("SPLIT", str(a.split))
                        task = task.replace(" ROWS", f" (x {a.batch} CTAs)" if a.row_tasks else "")
                        print(f"HC-TASK-TIME {task} {t:.1f} us (R {a.batch}, "
                              f"{a.active or a.batch} active, {threads} threads, sm_{arch}{', cold L2' if a.cold else ''})")
                print(f"HC-TASK-TIME: {len(HC_TIME_TASKS)} tasks timed, kernel only, warmed up"
                      f"{', each launch after an L2 flush' if a.cold else ''}")
                return 0
            rows = []
            for threads in (int(n) for n in a.threads.split(",")):
                for task, key, err, ulps in check(lib, attrs, a.batch, hidden, threads, a.seed, a.active):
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
    print(f"HC-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} sm_{arch}, 15 hc tasks x {len(a.threads.split(','))} block "
          f"sizes{', fused tasks one per row' if a.row_tasks else ''}, hc_mult {attrs['hc_mult']}, hidden {hidden}, "
          f"R {a.batch} rows"
          f"{'' if a.active is None else f' (step of {a.active}, rows past it unchanged)'}: max |d| {err:.3e}, "
          f"{ulps:.3f} BF16 ulp (bound 1)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

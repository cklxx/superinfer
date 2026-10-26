"""The V4.1 packed operand tasks on a CUDA device, against deepinfer's dequantisation followed by a BF16 GEMM.

8card-design task 1's acceptance, per op: the device output equals `dequantize_checkpoint_weight` (deepinfer's loader,
the independent reference) widened to BF16, then a BF16 GEMM (cuBLAS, FP32 accumulation, BF16 output), to within one
BF16 ulp of the reference value. tests/mpk/_packed_harness.cu runs the task impls of
superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_packed_linear_hopper.cuh, one block per task, with each
block's pointers offset as the MPK runtime offsets them. The kernels are SIMT, so this runs on any SM89+ card (the
E4M3 conversion is native from SM89); on an SM90 node it also proves the sm_90a build of the header.

    SUPERINFER_RUN_GPU=1 pytest tests/mpk/test_packed_device.py   # nvcc from CUDA_HOME, PATH or ~/.cache/superinfer
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from superinfer.mpk.builders import packed
from tests.mpk.test_glue6_device import ROOT, TASKS, THREADS, _nvcc

pytestmark = pytest.mark.gpu

HARNESS = Path(__file__).with_name("_packed_harness.cu")
BF16_NAN = 0x7FC0  # sentinel for output entries a task must not write


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    import torch

    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("needs a device toolchain: nvcc not found (CUDA_HOME, PATH, ~/.cache/superinfer/cuda-12.8)")
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    out = tmp_path_factory.mktemp("packed") / "harness.so"
    cmd = [nvcc, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", f"-gencode=arch=compute_{arch},code=sm_{arch}",
           f"-I{TASKS / 'hopper'}", f"-I{TASKS / 'common'}",
           f"-I{ROOT / 'superinfer/mpk/adapters/mirage/runtime/include/mirage/persistent_kernel'}", str(HARNESS), "-o",
           str(out)]
    if shutil.which("g++-14"):  # nvcc 12.8 rejects gcc 15
        cmd[1:1] = ["-ccbin", "g++-14"]
    subprocess.run(cmd, check=True, capture_output=True)
    return ctypes.CDLL(str(out))


_ALIVE: list = []


@pytest.fixture(autouse=True)
def _release():
    yield
    _ALIVE.clear()


def _p(t) -> ctypes.c_void_p:
    """The device pointer of `t`, kept alive until the test ends (a temporary freed before the launch would hand its
    memory to the next allocation)."""
    if t is None:
        return ctypes.c_void_p(0)
    _ALIVE.append(t)
    return ctypes.c_void_p(t.data_ptr())


def _weights(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    """Normal values whose magnitude varies by 2**-6 .. 2**3 across 32-row bands and 32-column groups, so neighbouring
    blocks get different scale exponents (a scale applied to the wrong block shows), plus an all-zero group."""
    w = rng.standard_normal((n, k)).astype(np.float32)
    w *= np.exp2(rng.integers(-6, 4, size=(n // 32, 1, k // 32, 1))).repeat(32, 1).repeat(32, 3).reshape(n, k)
    w[:32, :32] = 0.0
    return w


def _dequantizer():
    """deepinfer's `dequantize_checkpoint_weight`. Importing its module resolves `deepinfer.PLATFORM`, whose table knows
    SM90, SM100 and Ascend only; the dequantiser never reads it, so off those parts it is pinned to None."""
    import deepinfer

    try:
        from deepinfer.hugging_face.weights import dequantize_checkpoint_weight
    except ValueError as exc:
        if "Unsupported platform" not in str(exc):
            raise
        deepinfer.PLATFORM = None
        from deepinfer.hugging_face.weights import dequantize_checkpoint_weight
    return dequantize_checkpoint_weight


def _encode(fmt: str, w: np.ndarray):
    """(codes, scale grid, deepinfer's FP32 dequantisation) of `w` in `fmt`."""
    import torch

    dequantize_checkpoint_weight = _dequantizer()

    fp8 = fmt == packed.FP8
    codes, scale = (packed.quantize_fp8_block if fp8 else packed.quantize_fp4_row)(w)
    deq = dequantize_checkpoint_weight(torch.from_numpy(codes).view(torch.float8_e4m3fn if fp8 else torch.int8),
                                       torch.from_numpy(scale).view(torch.float8_e8m0fnu), fp4=not fp8)
    return torch.from_numpy(codes), torch.from_numpy(scale), deq


def _row_scales(fmt: str, codes, scale, shape):
    from superinfer.mpk.builders.packed_weight import PackedWeight

    return PackedWeight(fmt, codes, scale, tuple(shape)).row_scales()


def _ulp(t):
    """One BF16 ulp at |t|: 2**(exponent - 7), floored at the smallest normal."""
    import torch

    return torch.exp2(torch.floor(torch.log2(t.float().abs().clamp_min(2.0 ** -126))) - 7)


def _bound(dev, ref, x, deq, gemm=None) -> float:
    """Largest |dev - ref| in units of the allowed error, which is one BF16 ulp of the result plus FP32 summation:

    * one BF16 ulp of the larger of the two (each side rounds its FP32 sum to BF16 once); with a residual epilogue,
      one ulp of the GEMM value (that rounding, carried through the add) plus one of the sum;
    * 2**-24 * sqrt(K) * sum_k |x_k w_k|, the expected FP32 accumulation error of a K-term sum in any order. It only
      matters under cancellation: a V4.1-width row whose terms sum to 6000 in magnitude can land on 0.0015, where two
      FP32 orders differ by several BF16 ulps of the result (measured: 1.4e-5 apart, 2.3e-9 of the terms).
    """
    import torch

    d, r = dev.float(), ref.float()
    tol = _ulp(torch.maximum(d.abs(), r.abs())) if gemm is None else _ulp(gemm) + _ulp(r)
    k = x.shape[-1]
    terms = x.float().abs() @ deq.float().abs().to(x.device).T
    tol = tol + 2.0 ** -24 * k ** 0.5 * terms
    return float(((d - r).abs() / tol).max())


# variant -> (format, N, K, rows per task, batch, x row stride, residual)
LINEAR = {
    0: (packed.FP8, 1792, 5120, 32, 1, 5120, False),  # q_a_kv: [wq_a | wkv]
    1: (packed.FP8, 32768, 1280, 64, 1, 1792, False),  # q_b on the q_a narrow of q_a_kv
    2: (packed.FP8, 5120, 8192, 40, 1, 8192, True),  # wo_b + the residual stream
    3: (packed.FP8, 5120, 2304, 64, 4, 2304, True),  # shared expert w2, batch 4
    4: (packed.FP4, 4608, 5120, 24, 2, 5120, False),  # an FP4 dense operand, batch 2
}


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("variant", sorted(LINEAR))
def test_linear_matches_dequantise_then_bf16_gemm(lib, variant, threads):
    import torch

    fmt, n, k, rows, batch, xs, residual = LINEAR[variant]
    rng = np.random.default_rng(variant)
    codes, scale, deq = _encode(fmt, _weights(rng, n, k))
    s = _row_scales(fmt, codes, scale, (n, k))
    xfull = torch.from_numpy(rng.standard_normal((batch, xs)).astype(np.float32)).bfloat16().cuda()
    x = xfull[:, :k]
    res = torch.from_numpy(rng.standard_normal((batch, n)).astype(np.float32) * 4).bfloat16().cuda() if residual else None
    out = torch.full((batch, n), BF16_NAN, dtype=torch.int16).view(torch.bfloat16).cuda()

    code = lib.launch_linear(variant, n, _p(xfull), _p(codes.cuda()), _p(s.cuda()), _p(res), _p(out), threads)
    assert code == 0, f"CUDA error {code}"

    gemm = x @ deq.bfloat16().cuda().T  # the BF16 GEMM of the dequantised weight
    ref = (gemm.float() + res.float()).bfloat16() if residual else gemm
    assert not out.isnan().any(), "a row was not written"
    err = _bound(out, ref, x, deq, gemm if residual else None)
    print(f"variant {variant}: {float((out == ref).float().mean()):.4f} of outputs bit-equal, worst {err:.2f} of the bound")
    assert err <= 1.0, f"variant {variant}: {err} of the BF16-ulp bound from dequantise + bf16 gemm"


EXPERTS, TOPK = 16, 6
# variant -> (W13, N, K, batch, expert stride (grid.x))
MOE = {0: (True, 4608, 5120, 1, 5), 1: (False, 5120, 2304, 1, 4), 2: (False, 5120, 2304, 3, 4)}


def _routing(rng: np.random.Generator, batch: int):
    """Top-6 of 16 experts per token: routing [E, batch] = slot + 1 (0 unrouted); mask = active ids in a shuffled
    order, then their count, as v41_router_topk_hopper.cuh leaves them."""
    routing = np.zeros((EXPERTS, batch), dtype=np.int32)
    for b in range(batch):
        for slot, e in enumerate(rng.choice(EXPERTS, TOPK, replace=False)):
            routing[e, b] = slot + 1
    active = rng.permutation(np.flatnonzero(routing.any(axis=1)))
    mask = np.zeros(EXPERTS + 1, dtype=np.int32)
    mask[: active.size], mask[EXPERTS] = active, active.size
    return routing, mask


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("variant", sorted(MOE))
def test_moe_matches_dequantise_then_bf16_gemm(lib, variant, threads):
    import torch

    w13, n, k, batch, _stride = MOE[variant]
    rng = np.random.default_rng(10 + variant)
    parts = [_encode(packed.FP4, _weights(rng, n, k)) for _ in range(EXPERTS)]
    codes = torch.stack([p[0] for p in parts])
    s = torch.stack([_row_scales(packed.FP4, p[0], p[1], (n, k)) for p in parts])
    routing, mask = _routing(rng, batch)
    x = torch.from_numpy(rng.standard_normal((batch, k) if w13 else (batch, TOPK, k)).astype(np.float32))
    x = x.bfloat16().cuda()
    out = torch.full((batch, TOPK, n), BF16_NAN, dtype=torch.int16).view(torch.bfloat16).cuda()

    code = lib.launch_moe(variant, _p(x), _p(codes.cuda()), _p(s.cuda()), _p(torch.from_numpy(routing).cuda()),
                          _p(torch.from_numpy(mask).cuda()), _p(out), threads)
    assert code == 0, f"CUDA error {code}"

    for b in range(batch):
        for e in range(EXPERTS):
            slot = int(routing[e, b]) - 1
            if slot < 0:
                continue
            xb = x[b : b + 1] if w13 else x[b, slot : slot + 1]
            deq = parts[e][2].cuda()
            ref = xb @ deq.bfloat16().T
            err = _bound(out[b, slot : slot + 1], ref, xb, deq)
            assert err <= 1.0, f"token {b} expert {e} slot {slot}: {err} of the bound"
    assert not out.isnan().any(), "a routed slot was not written"


def test_moe_with_no_local_routed_rows_completes_and_writes_nothing(lib):
    """8card-design task 5's kernel half: a shard whose experts got no token. The task returns, the output is
    untouched; the runtime signals completion when the task returns."""
    import torch

    n, k = 5120, 2304
    codes = torch.zeros((EXPERTS, n, k // 2), dtype=torch.uint8).cuda()
    s = torch.full((EXPERTS, n, k // 32), 127, dtype=torch.uint8).cuda()
    routing = torch.zeros((EXPERTS, 1), dtype=torch.int32).cuda()
    mask = torch.zeros(EXPERTS + 1, dtype=torch.int32).cuda()
    x = torch.ones((1, TOPK, k), dtype=torch.bfloat16).cuda()
    out = torch.full((1, TOPK, n), BF16_NAN, dtype=torch.int16).view(torch.bfloat16).cuda()
    assert lib.launch_moe(1, _p(x), _p(codes), _p(s), _p(routing), _p(mask), _p(out), 128) == 0
    assert out.isnan().all()


# expert parallelism (patch 0005): variant -> (W13, N, K, batch); the rank holds experts [EP_LO, EP_LO + EP_LOCAL)
EP_LO, EP_LOCAL = 8, 4
MOE_EP = {3: (True, 4608, 5120, 1), 4: (False, 5120, 2304, 2)}


@pytest.mark.parametrize("variant", sorted(MOE_EP))
def test_moe_on_an_expert_shard_computes_its_experts_and_zeroes_the_rest(lib, variant):
    """8card-design task 5: routing over all 16 experts, weights for 4. A selected expert this rank holds matches
    dequantise + BF16 GEMM; one held elsewhere gets exact zeros, so the combine counts it on its own rank only."""
    import torch

    w13, n, k, batch = MOE_EP[variant]
    rng = np.random.default_rng(30 + variant)
    parts = [_encode(packed.FP4, _weights(rng, n, k)) for _ in range(EP_LOCAL)]
    codes = torch.stack([p[0] for p in parts]).cuda()
    s = torch.stack([_row_scales(packed.FP4, p[0], p[1], (n, k)) for p in parts]).cuda()
    routing = np.zeros((EXPERTS, batch), dtype=np.int32)
    for b in range(batch):  # every token picks two held experts and four held elsewhere
        chosen = [*rng.choice(np.arange(EP_LO, EP_LO + EP_LOCAL), 2, replace=False),
                  *rng.choice(np.r_[0:EP_LO, EP_LO + EP_LOCAL:EXPERTS], TOPK - 2, replace=False)]
        for slot, e in enumerate(rng.permutation(chosen)):
            routing[e, b] = slot + 1
    active = rng.permutation(np.flatnonzero(routing.any(axis=1)))
    mask = np.zeros(EXPERTS + 1, dtype=np.int32)
    mask[: active.size], mask[EXPERTS] = active, active.size
    x = torch.from_numpy(rng.standard_normal((batch, k) if w13 else (batch, TOPK, k)).astype(np.float32))
    x = x.bfloat16().cuda()
    out = torch.full((batch, TOPK, n), BF16_NAN, dtype=torch.int16).view(torch.bfloat16).cuda()
    assert lib.launch_moe(variant, _p(x), _p(codes), _p(s), _p(torch.from_numpy(routing).cuda()),
                          _p(torch.from_numpy(mask).cuda()), _p(out), 128) == 0
    held = zeroed = 0
    for b in range(batch):
        for e in range(EXPERTS):
            slot = int(routing[e, b]) - 1
            if slot < 0:
                continue
            if not EP_LO <= e < EP_LO + EP_LOCAL:
                assert (out[b, slot].view(torch.int16) == 0).all(), f"token {b} expert {e}: not exact +0"
                zeroed += 1
                continue
            xb = x[b : b + 1] if w13 else x[b, slot : slot + 1]
            deq = parts[e - EP_LO][2].cuda()
            assert _bound(out[b, slot : slot + 1], xb @ deq.bfloat16().T, xb, deq) <= 1.0, f"token {b} expert {e}"
            held += 1
    assert (held, zeroed) == (2 * batch, (TOPK - 2) * batch)


def test_moe_shard_with_no_selected_expert_completes_with_zeros(lib):
    """Task 5's case on a shard: the router picked 6 experts, none of them this rank's. The task completes and
    every slot is exact zero (the runtime signals completion when the task returns)."""
    import torch

    n, k = 4608, 5120
    codes = torch.zeros((EP_LOCAL, n, k // 2), dtype=torch.uint8).cuda()
    s = torch.full((EP_LOCAL, n, k // 32), 127, dtype=torch.uint8).cuda()
    routing = torch.zeros((EXPERTS, 1), dtype=torch.int32)
    picked = [0, 1, 2, 3, 13, 15]  # none in [8, 12)
    for slot, e in enumerate(picked):
        routing[e, 0] = slot + 1
    mask = torch.zeros(EXPERTS + 1, dtype=torch.int32)
    mask[: len(picked)], mask[EXPERTS] = torch.tensor(picked), len(picked)
    x = torch.ones((1, k), dtype=torch.bfloat16).cuda()
    out = torch.full((1, TOPK, n), BF16_NAN, dtype=torch.int16).view(torch.bfloat16).cuda()
    assert lib.launch_moe(3, _p(x), _p(codes), _p(s), _p(routing.cuda()), _p(mask.cuda()), _p(out), 128) == 0
    assert (out.view(torch.int16) == 0).all()

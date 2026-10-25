"""The six V4.1 SM90 glue task headers on a CUDA device, against the numpy references.

The headers (superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_*.cuh) are SIMT CUDA, so these checks run on any SM80+ card;
tests/mpk/_glue6_harness.cu wraps each task impl in a __global__ and offsets pointers per block the way the MPK
runtime partitions tensors over grid.x. On an SM90 node they also prove the sm_90a build.

    SUPERINFER_RUN_GPU=1 pytest tests/mpk/test_glue6_device.py   # nvcc from CUDA_HOME, PATH or ~/.cache/superinfer
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from superinfer.mpk.builders import v41_attention as att
from superinfer.mpk.builders.v41_moe import route_tokens

pytestmark = pytest.mark.gpu

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "superinfer/mpk/adapters/mirage/runtime/tasks"
HARNESS = Path(__file__).with_name("_glue6_harness.cu")
THREADS = (128, 256)  # MPK worker widths: H100 builds and MIRAGE_GRACE_HOPPER builds


def _nvcc() -> str | None:
    for home in (os.environ.get("CUDA_HOME"), str(Path.home() / ".cache/superinfer/cuda-12.8")):
        if home and (Path(home) / "bin/nvcc").exists():
            return str(Path(home) / "bin/nvcc")
    return shutil.which("nvcc")


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    import torch

    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("needs a device toolchain: nvcc not found (CUDA_HOME, PATH, ~/.cache/superinfer/cuda-12.8)")
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    out = tmp_path_factory.mktemp("glue6") / "harness.so"
    cmd = [nvcc, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", f"-gencode=arch=compute_{arch},code=sm_{arch}",
           f"-I{TASKS / 'hopper'}", f"-I{TASKS / 'common'}",
           f"-I{ROOT / 'superinfer/mpk/adapters/mirage/runtime/include/mirage/persistent_kernel'}", str(HARNESS), "-o", str(out)]
    if shutil.which("g++-14"):  # nvcc 12.8 rejects gcc 15
        cmd[1:1] = ["-ccbin", "g++-14"]
    subprocess.run(cmd, check=True, capture_output=True)
    return ctypes.CDLL(str(out))


def _dev(a: np.ndarray, dtype):
    import torch

    return torch.from_numpy(np.ascontiguousarray(a)).to(dtype).cuda()


_ALIVE: list = []  # every tensor whose pointer went to a launch lives until the test ends


@pytest.fixture(autouse=True)
def _release():
    yield
    _ALIVE.clear()


def _p(t) -> ctypes.c_void_p:
    if t is None:
        return ctypes.c_void_p(0)
    _ALIVE.append(t)
    return ctypes.c_void_p(t.data_ptr())


def _ok(code: int) -> None:
    assert code == 0, f"CUDA error {code}"


def _bf16(rng: np.random.Generator, *shape: int, scale: float = 1.0) -> np.ndarray:
    return att.bf16_round((rng.standard_normal(shape) * scale).astype(np.float32))


# -- router_topk -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("variant,experts,k,stride,rows", [(0, 384, 6, 384, 1), (0, 384, 6, 384, 2), (1, 24, 3, 32, 3)])
@pytest.mark.parametrize("threads", THREADS)
def test_router_topk_matches_route_tokens(lib, variant, experts, k, stride, rows, threads):
    import torch

    rng = np.random.default_rng(variant * 10 + rows)
    logits = _bf16(rng, rows, stride, scale=2.0)
    bias = (rng.standard_normal(experts) * 0.1).astype(np.float32)
    cfg = dict(hidden_size=experts, num_hidden_layers=1, n_routed_experts=experts, num_experts_per_tok=k,
               moe_intermediate_size=1, n_shared_experts=1, scoring_func="sqrtsoftplus", norm_topk_prob=True,
               routed_scaling_factor=1.5, topk_method="noaux_tc")
    ref = route_tokens(logits[:, :experts], np.eye(experts), cfg, correction_bias=bias)

    w = torch.full((rows, k), -1.0, device="cuda")
    idx = torch.full((experts, rows), -7, dtype=torch.int32, device="cuda")
    act = torch.full((experts + 1,), -7, dtype=torch.int32, device="cuda")
    _ok(lib.launch_router(variant, _p(_dev(logits, torch.bfloat16)), _p(_dev(bias, torch.float32)), _p(w), _p(idx),
                          _p(act), rows, ctypes.c_float(1.5), threads))
    np.testing.assert_allclose(w.cpu().numpy(), ref.weights, rtol=2e-6, atol=1e-7)
    np.testing.assert_array_equal(idx.cpu().numpy(), ref.routing_indices)
    np.testing.assert_array_equal(act.cpu().numpy(), ref.expert_mask)


# -- attn_inverse_rope -----------------------------------------------------------------------------------------------

def _inverse_rope_ref(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, heads: int, head_dim: int, rot: int,
                      interleaved: bool) -> np.ndarray:
    """x * conj(e^{i theta}) on the last `rot` lanes of each head, as complex numbers."""
    h = x.reshape(heads, head_dim).astype(np.float64)
    tail = h[:, head_dim - rot:]
    if interleaved:
        z = tail[:, 0::2] + 1j * tail[:, 1::2]
    else:
        z = tail[:, : rot // 2] + 1j * tail[:, rot // 2:]
    z = z * (cos.astype(np.float64) - 1j * sin.astype(np.float64))
    out = h.copy()
    if interleaved:
        out[:, head_dim - rot::2], out[:, head_dim - rot + 1::2] = z.real, z.imag
    else:
        out[:, head_dim - rot: head_dim - rot // 2], out[:, head_dim - rot // 2:] = z.real, z.imag
    return att.bf16_round(out.reshape(-1).astype(np.float32))


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("variant", [0, 1])
def test_inverse_rope_is_the_conjugate_rotation_of_the_last_lanes(lib, variant, threads):
    import torch

    heads, hd, rot, interleaved, tokens, tdtype = ((64, 512, 64, True, 1, torch.float32) if variant == 0
                                                   else (4, 128, 32, False, 2, torch.bfloat16))
    rng = np.random.default_rng(3 + variant)
    x = _bf16(rng, tokens, heads * hd)
    max_pos = 300
    freq = 10000.0 ** (-np.arange(rot // 2) * 2 / rot)
    ang = np.arange(max_pos)[:, None] * freq[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    if tdtype == torch.bfloat16:
        cos, sin = att.bf16_round(cos), att.bf16_round(sin)
    kv_len = 2 * 64 + 17  # three pages, 17 rows in the last
    out = torch.zeros((tokens, heads * hd), dtype=torch.bfloat16, device="cuda")
    meta = [_dev(np.array(v, dtype=np.int32), torch.int32) for v in ([0, tokens], [0, 3], [17])]
    _ok(lib.launch_rope(variant, _p(_dev(x, torch.bfloat16)), _p(_dev(cos, tdtype)), _p(_dev(sin, tdtype)), _p(out),
                        *map(_p, meta), 1, threads))
    got = out.float().cpu().numpy()
    for t in range(tokens):
        pos = kv_len - tokens + t
        want = _inverse_rope_ref(x[t], cos[pos], sin[pos], heads, hd, rot, interleaved)
        np.testing.assert_allclose(got[t], want, rtol=8e-3, atol=1e-6)  # one bf16 ulp at most
        assert (got[t].reshape(heads, hd)[:, : hd - rot] == x[t].reshape(heads, hd)[:, : hd - rot]).all()


# -- attend_split + attend_merge -------------------------------------------------------------------------------------

@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("variant,sink", [(0, True), (1, False), (2, True)])
def test_split_and_merge_equal_the_reference_attention(lib, variant, sink, threads):
    import torch

    heads, hd, tile, splits, merge_variant = {0: (64, 512, 64, 10, 0), 1: (64, 512, 64, 2, 1),
                                              2: (4, 256, 16, 3, 2)}[variant]
    split_variant = 0 if hd == 512 else 1
    width = tile * splits
    rng = np.random.default_rng(11 + variant)
    q = _bf16(rng, 1, heads, hd)
    latent = rng.standard_normal((width, hd)).astype(np.float32)
    pages = -(-width // 64)
    records = att.quantize_kv_records(np.concatenate([latent, np.zeros((pages * 64 - width, hd), np.float32)]))
    cache = records.reshape(pages, 64, 1, -1)
    rows = att.dequantize_kv_records(records[:width], hd)  # FP8 x 2^e: exact in bf16
    assert (att.bf16_round(rows) == rows).all()
    indices = np.arange(width, dtype=np.int32)[None, :]
    attn_sink = (rng.standard_normal(heads) * 2).astype(np.float32) if sink else None
    scale = hd ** -0.5

    partial = torch.full((splits, heads, hd), np.nan, device="cuda")
    lse = torch.full((splits, heads), np.nan, device="cuda")
    _ok(lib.launch_split(split_variant, _p(_dev(q[0], torch.bfloat16)), _p(_dev(rows, torch.bfloat16)), _p(partial),
                         _p(lse), ctypes.c_float(scale), splits, threads))
    out = torch.zeros(heads * hd, dtype=torch.bfloat16, device="cuda")
    sink_t = _dev(attn_sink, torch.float32) if sink else None
    _ok(lib.launch_merge(merge_variant, _p(partial), _p(lse), _p(sink_t), _p(out), threads))

    want, want_lse = att._ref_attend_topk(q, cache, indices, softmax_scale=scale, attn_sink=attn_sink)
    tiled = att.attend_topk(q, cache, indices, softmax_scale=scale, attn_sink=attn_sink, kv_tile=tile)
    got = out.float().cpu().numpy().reshape(heads, hd)
    np.testing.assert_allclose(got, want[0], rtol=1e-2, atol=2e-3)
    np.testing.assert_allclose(got, tiled[0], rtol=1e-2, atol=2e-3)
    split_lse = torch.logsumexp(lse, dim=0).cpu().numpy()
    np.testing.assert_allclose(split_lse, want_lse[0], rtol=1e-5, atol=1e-4)


# -- index_logits + index_topk ---------------------------------------------------------------------------------------

def _index_inputs(rng: np.random.Generator, pages: int):
    q = att.fp8_encode(rng.standard_normal((32, 128)) * 4)
    weights = (rng.standard_normal(32) * 0.3).astype(np.float32)
    codes, scale = att.quantize_per_row(rng.standard_normal((pages, 64, 128)).astype(np.float32))
    return q, weights, codes, scale


@pytest.mark.parametrize("threads", THREADS)
def test_index_logits_match_the_reference_per_token(lib, threads):
    import torch

    pages = 18
    rng = np.random.default_rng(5)
    q, weights, codes, scale = _index_inputs(rng, pages)
    out = torch.zeros(pages * 64, dtype=torch.bfloat16, device="cuda")
    _ok(lib.launch_logits(_p(_dev(q, torch.uint8)), _p(_dev(weights, torch.float32)), _p(_dev(codes, torch.uint8)),
                          _p(_dev(scale, torch.float32)), _p(out), pages, threads))
    keys = att.fp8_decode(codes.reshape(-1, 128)) * scale.reshape(-1)[:, None]
    want = att._index_logits(att.fp8_decode(q), weights, keys)
    got = out.float().cpu().numpy()
    np.testing.assert_allclose(got, want, rtol=8e-3, atol=1e-6)  # fp32 vs fp64 sums: one bf16 ulp at most
    assert (got == want).mean() > 0.99


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("variant,n,topk,valid", [(0, 1152, 512, 1152), (1, 1152, 512, 1000), (2, 256, 512, 200)])
def test_index_topk_orders_like_the_reference_with_ties(lib, variant, n, topk, valid, threads):
    import torch

    rng = np.random.default_rng(7 + variant)
    # few distinct values: many ties at the threshold; both signs of zero
    logits = att.bf16_round(rng.integers(-6, 7, n).astype(np.float32) * 0.25)
    logits[rng.choice(n, 40, replace=False)] = -0.0
    logits[valid:] = 1e30  # past NUM_VALID: must never be picked
    out = torch.full((topk,), -7, dtype=torch.int32, device="cuda")
    _ok(lib.launch_topk(variant, _p(_dev(logits, torch.bfloat16)), _p(out), threads))
    pos, _ = att._ordered_topk(logits[:valid], np.arange(valid), topk)
    want = np.full(topk, -1, dtype=np.int32)
    want[: len(pos)] = pos
    np.testing.assert_array_equal(out.cpu().numpy(), want)


@pytest.mark.parametrize("threads", THREADS)
def test_logits_then_topk_equal_index_topk_end_to_end(lib, threads):
    import torch

    pages, topk = 18, 512
    rng = np.random.default_rng(9)
    q, weights, codes, scale = _index_inputs(rng, pages)
    logits = torch.zeros(pages * 64, dtype=torch.bfloat16, device="cuda")
    _ok(lib.launch_logits(_p(_dev(q, torch.uint8)), _p(_dev(weights, torch.float32)), _p(_dev(codes, torch.uint8)),
                          _p(_dev(scale, torch.float32)), _p(logits), pages, threads))
    out = torch.zeros(topk, dtype=torch.int32, device="cuda")
    _ok(lib.launch_topk(0, _p(logits), _p(out), threads))
    want, _ = att.index_topk(q[None], (codes, scale), np.arange(pages, dtype=np.int32)[None], topk,
                             weights=weights[None], lengths=np.array([pages * 64]))
    got = out.cpu().numpy()
    # logits equal the fp64 reference to the last bf16 bit for >99% of tokens; the selected set may differ
    # only where a near-threshold logit rounded the other way
    assert len(set(got.tolist()) ^ set(want[0].tolist())) <= 4

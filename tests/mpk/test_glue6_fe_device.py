"""The five V4.1 SM90 front-end glue task headers on a CUDA device, against DeepInfer's unfused references.

swa_kv_store, kv_gather, index_q_prep, index_k_store and kv_compress (superinfer/mpk/adapters/mirage/runtime/tasks/
hopper/v41_*.cuh) are SIMT CUDA, so these checks run on any SM80+ card; tests/mpk/_glue6_fe_harness.cu runs each
task impl as one block, as the MPK runtime runs these one-task kinds. The references are
superinfer/kernels/fused/reference.py (DeepInfer's fused_norm_rope_hadamard_cast_store_kvcache_ref chain: bf16
RMSNorm, bf16 RoPE, tile_kernels per_token_cast with power-of-two scales) and, for the compressor,
compress_and_update_state_decode_ref's softmax pooling; they run in torch on the same device.

    SUPERINFER_RUN_GPU=1 pytest tests/mpk/test_glue6_fe_device.py   # nvcc from CUDA_HOME, PATH or ~/.cache/superinfer
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

from superinfer.kernels.fused import reference as ref
from superinfer.mpk.builders import v41_attention as att
from tests.mpk.test_glue6_device import ROOT, TASKS, THREADS, _nvcc

pytestmark = pytest.mark.gpu

HARNESS = Path(__file__).with_name("_glue6_fe_harness.cu")
EPS = 1e-6
MAX_POS = 2048


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    import shutil

    import torch

    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("needs a device toolchain: nvcc not found (CUDA_HOME, PATH, ~/.cache/superinfer/cuda-12.8)")
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    out = tmp_path_factory.mktemp("glue6fe") / "harness.so"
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
    if t is None:
        return ctypes.c_void_p(0)
    _ALIVE.append(t)
    return ctypes.c_void_p(t.data_ptr())


def _ok(code: int) -> None:
    assert code == 0, f"CUDA error {code}"


def _tables(rot: int):
    """(cos, sin) fp32 [MAX_POS, rot / 2] on the device, and DeepInfer's cos_sin_cache [MAX_POS, rot]."""
    import torch

    freq = 10000.0 ** (-np.arange(rot // 2) * 2 / rot)
    ang = np.arange(MAX_POS)[:, None] * freq[None, :]
    cos = torch.tensor(np.cos(ang), dtype=torch.float32, device="cuda")
    sin = torch.tensor(np.sin(ang), dtype=torch.float32, device="cuda")
    return cos, sin, torch.cat([cos, sin], dim=1)


def _meta(kv_len: int, tokens: int = 1) -> list:
    """qo_indptr, paged_kv_indptr, last_page_len of request 0 with kv_len tokens in 64-row pages."""
    import torch

    pages = -(-kv_len // 64)
    return [torch.tensor(v, dtype=torch.int32, device="cuda")
            for v in ([0, tokens], [0, pages], [kv_len - (pages - 1) * 64])]


def _bf16(rng: np.random.Generator, *shape: int, scale: float = 1.0, offset: float = 0.0):
    import torch

    x = rng.standard_normal(shape) * scale + offset
    return torch.tensor(x, dtype=torch.float32, device="cuda").to(torch.bfloat16)


def _record(x, cos_sin, pos: int, weight, rot: int, neox: bool):
    """DeepInfer's [E4M3 codes | UE8M0 per 32] record of one bf16 row: norm, RoPE at `pos`, per_token_cast."""
    import torch

    codes, sf = ref.norm_rope_cast_ref(x.reshape(1, 1, -1), torch.tensor([pos], device="cuda"), cos_sin[:, :rot],
                                       norm_weight=weight, eps=EPS, neox=neox, group=32)
    exp = (sf.view(torch.int32) >> 23) & 0xFF
    return torch.cat([codes.view(torch.uint8), exp.to(torch.uint8)], dim=1)[0]


def _assert_codes(got, want) -> None:
    """E4M3 codes and scale bytes equal; a code may differ by one step only where the device's rsqrtf and the
    reference's rsqrt land on different sides of a bf16 rounding boundary (counted, at most 1 in 256)."""
    got, want = got.cpu().numpy(), want.cpu().numpy()
    diff = got != want
    assert diff.mean() <= 1 / 256, (diff.sum(), np.flatnonzero(diff)[:8])
    assert (np.abs(got[diff].astype(int) - want[diff].astype(int)) <= 1).all()


# -- swa_kv_store ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("variant,kv_len", [(0, 145), (0, 1), (1, 40)])
def test_swa_store_writes_deepinfers_record_at_the_ring_slot(lib, variant, kv_len, threads):
    import torch

    d, rot, stride, off, window, neox = (512, 64, 1792, 1280, 128, False) if variant == 0 else (256, 32, 320, 0, 16, True)
    rng = np.random.default_rng(variant * 100 + kv_len)
    q_a_kv = _bf16(rng, 1, stride, scale=3.0)
    q_a_kv[0, off + 32:off + 64] = 0  # an all-zero group: its scale comes from the 1e-4 amax clamp
    weight = _bf16(rng, d, scale=0.1, offset=1.0)
    cos, sin, cos_sin = _tables(rot)
    record = d + d // 32
    cache = torch.full((window, record), 0xAB, dtype=torch.uint8, device="cuda")
    _ok(lib.launch_swa_store(variant, _p(q_a_kv), _p(weight), _p(cos), _p(sin), _p(cache), *map(_p, _meta(kv_len)),
                             ctypes.c_float(EPS), threads))
    pos = kv_len - 1
    want = _record(q_a_kv[0, off:off + d], cos_sin, pos, weight, rot, neox)
    _assert_codes(cache[pos % window], want)
    others = torch.ones(window, dtype=torch.bool)
    others[pos % window] = False
    assert (cache[others] == 0xAB).all()  # one slot per token, the rest of the ring untouched


# -- kv_gather -------------------------------------------------------------------------------------------------------

def _random_records(rng: np.random.Generator, n: int) -> np.ndarray:
    return att.quantize_kv_records(rng.standard_normal((n, 512)).astype(np.float32) * 2)


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("kv_len", [1000, 70])
def test_gather_dequantizes_the_window_then_the_topk_records(lib, kv_len, threads):
    import torch

    rng = np.random.default_rng(kv_len)
    swa = _random_records(rng, 128)
    cache_c = _random_records(rng, 18 * 64)
    topk = rng.permutation(18 * 64)[:512].astype(np.int32)
    topk[[3, 100]] = -1
    topk[200] = 18 * 64  # outside the cache: a zero row, not a read past it
    rows = torch.full((640, 512), np.nan, dtype=torch.bfloat16, device="cuda")
    _ok(lib.launch_gather(0, _p(torch.tensor(swa, device="cuda")), _p(torch.tensor(topk, device="cuda")),
                          _p(torch.tensor(cache_c, device="cuda")), _p(rows), *map(_p, _meta(kv_len)), threads))
    n = min(128, kv_len)
    want = np.zeros((640, 512), np.float32)
    want[:n] = att.dequantize_kv_records(swa[[(kv_len - n + i) % 128 for i in range(n)]], 512)
    valid = (topk >= 0) & (topk < 18 * 64)
    want[128:][valid] = att.dequantize_kv_records(cache_c[topk[valid]], 512)
    np.testing.assert_array_equal(rows.float().cpu().numpy(), want)  # FP8 x 2^e is exact in bf16


@pytest.mark.parametrize("threads", THREADS)
def test_gather_on_a_window_only_layer_shorter_than_the_window(lib, threads):
    import torch

    rng = np.random.default_rng(3)
    swa = _random_records(rng, 128)
    for kv_len in (100, 37, 260):
        rows = torch.full((100, 512), np.nan, dtype=torch.bfloat16, device="cuda")
        _ok(lib.launch_gather(1, _p(torch.tensor(swa, device="cuda")), None, None, _p(rows), *map(_p, _meta(kv_len)),
                              threads))
        n = min(100, kv_len)
        want = np.zeros((100, 512), np.float32)
        want[:n] = att.dequantize_kv_records(swa[[(kv_len - n + i) % 128 for i in range(n)]], 512)
        np.testing.assert_array_equal(rows.float().cpu().numpy(), want)


# -- index_q_prep ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("interleaved", [True, False])
def test_index_q_prep_ropes_casts_per_head_and_folds_the_scales(lib, interleaved, threads):
    import torch

    rng = np.random.default_rng(int(interleaved))
    q_in = _bf16(rng, 1, 32 * 128, scale=2.0) * torch.tensor(np.repeat(2.0 ** rng.integers(-6, 6, 32), 128),
                                                             dtype=torch.bfloat16, device="cuda")
    q_in[0, 5 * 128:6 * 128] = 0  # an all-zero head: its scale comes from the 1e-4 amax clamp
    w_in = _bf16(rng, 1, 32, scale=0.5)
    cos, sin, cos_sin = _tables(64)
    q_out = torch.zeros((1, 32 * 128), dtype=torch.uint8, device="cuda")
    w_out = torch.full((1, 32), np.nan, dtype=torch.float32, device="cuda")
    kv_len = 777
    _ok(lib.launch_q_prep(int(interleaved), _p(q_in), _p(w_in), _p(cos), _p(sin), _p(q_out), _p(w_out),
                          *map(_p, _meta(kv_len)), threads))
    codes, sf = ref.norm_rope_cast_ref(q_in.reshape(1, 32, 128), torch.tensor([kv_len - 1], device="cuda"), cos_sin,
                                       neox=not interleaved, group=128)
    # no norm on the index query: every step but RoPE is exact, so the codes match bit for bit
    assert torch.equal(q_out, codes.view(torch.uint8))
    assert torch.equal(w_out, w_in.float() * sf)


# -- index_k_store ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("ratio,kv_len", [(2, 300), (2, 301), (1, 301)])
def test_index_k_store_writes_the_completed_compressed_slot_only(lib, ratio, kv_len, threads):
    import torch

    rng = np.random.default_rng(ratio * 1000 + kv_len)
    k_in = _bf16(rng, 1, 128, scale=3.0)
    weight = _bf16(rng, 128, scale=0.1, offset=1.0)
    cos, sin, cos_sin = _tables(64)
    k_out = torch.full((18 * 64, 128), 0xAB, dtype=torch.uint8, device="cuda")
    k_scale = torch.full((18 * 64,), -1.0, dtype=torch.float32, device="cuda")
    _ok(lib.launch_k_store(ratio, _p(k_in), _p(weight), _p(cos), _p(sin), _p(k_out), _p(k_scale),
                           *map(_p, _meta(kv_len)), ctypes.c_float(EPS), threads))
    pos = kv_len - 1
    if (pos + 1) % ratio:  # mid-block: nothing stored
        assert (k_out == 0xAB).all() and (k_scale == -1.0).all()
        return
    c = pos // ratio
    codes, sf = ref.norm_rope_cast_ref(k_in.reshape(1, 1, 128), torch.tensor([c * ratio], device="cuda"), cos_sin,
                                       norm_weight=weight, eps=EPS, neox=False, group=128)
    _assert_codes(k_out[c], codes.view(torch.uint8)[0])
    assert float(k_scale[c]) == float(sf[0, 0])
    k_scale[c] = -1.0
    k_out[c] = 0xAB
    assert (k_out == 0xAB).all() and (k_scale == -1.0).all()


# -- kv_compress -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("ratio", [2, 1])
def test_compress_pools_normalizes_and_stores_the_completed_row(lib, ratio, threads):
    import torch

    rng = np.random.default_rng(ratio)
    width = 1024 if ratio == 2 else 512
    weight = _bf16(rng, 512, scale=0.1, offset=1.0)
    cos, sin, cos_sin = _tables(64)
    state = torch.zeros((2, 2, 512), dtype=torch.float32, device="cuda")
    cache_c = torch.full((18 * 64, 528), 0xAB, dtype=torch.uint8, device="cuda")
    kv_c = torch.full((1, 512), np.nan, dtype=torch.bfloat16, device="cuda")
    first = 600  # pos 600 opens a C2 block, pos 601 closes it
    steps = [_bf16(rng, 1, width, scale=2.0) for _ in range(2)]
    for i, proj in enumerate(steps):
        _ok(lib.launch_compress(ratio, _p(proj), _p(weight), _p(cos), _p(sin), _p(state if ratio == 2 else None),
                                _p(cache_c), _p(kv_c), *map(_p, _meta(first + i + 1)), ctypes.c_float(EPS), threads))
        if ratio == 2 and i == 0:
            assert (cache_c == 0xAB).all() and torch.isnan(kv_c.float()).all()  # an open block stores nothing
    pos = first + 1
    c = pos // ratio
    if ratio == 2:  # compress_and_update_state_decode_ref
        score = torch.cat([s[:, :512] for s in steps]).float()
        latent = torch.cat([s[:, 512:] for s in steps]).float()
        row = (latent * score.softmax(dim=0)).sum(dim=0).to(torch.bfloat16)
    else:
        row = steps[1][0]
    want_kv_c, _ = ref.rmsnorm_ref(row.reshape(1, 512), weight, EPS)
    got_kv_c = kv_c.float()
    np.testing.assert_allclose(got_kv_c.cpu().numpy(), want_kv_c.float().cpu().numpy(), rtol=8e-3, atol=0)
    assert (got_kv_c == want_kv_c.float()).float().mean() > 0.99
    _assert_codes(cache_c[c], _record(row, cos_sin, c * ratio, weight, 64, False))
    cache_c[c] = 0xAB
    if ratio == 1:  # C1: the first step completed a row too
        cache_c[c - 1] = 0xAB
    assert (cache_c == 0xAB).all()

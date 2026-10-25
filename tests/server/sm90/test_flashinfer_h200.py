"""H200 acceptance of `flashinfer_mla_sparse_sm90`: the real FlashInfer FA3 kernel against the torch path.

    SUPERINFER_RUN_GPU=1 .venv/bin/pytest -q -s -m gpu tests/server/sm90/test_flashinfer_h200.py

Accept when every test passes; the printed timings are the prefill/decode evidence for the report.
"""

from __future__ import annotations

import importlib.util
import os
import time

import pytest

from ._support import ROOT

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.environ.get("SUPERINFER_RUN_GPU") != "1", reason="requires opt-in H200 runtime"),
]

HEADS, DIM, TOPK = 64, 512, 512


@pytest.fixture(scope="module")
def backend():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    import deepinfer
    from deepinfer.platform import PlatformGPU

    platform = PlatformGPU()
    print("\n" + platform.profile.kernels.reason("attention"))
    assert platform.profile.kernels["attention"] == "flashinfer_mla_sparse_sm90", "flashinfer_mla_sparse not detected"
    previous = deepinfer.__dict__.get("PLATFORM")
    deepinfer.PLATFORM = platform
    spec = importlib.util.spec_from_file_location("h200_flashinfer_attention", ROOT / "deepinfer/model_executor/layers/attention_backend.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield torch, module
    deepinfer.PLATFORM = previous


def timed(torch, fn, repeat=10):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeat * 1e3


def sparse_inputs(torch, rows, tokens, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((rows, HEADS, DIM), generator=g, device="cuda").to(torch.bfloat16)
    indices = torch.randint(0, tokens, (rows, TOPK), generator=g, device="cuda", dtype=torch.int32)
    indices[:, -7:] = -1
    lengths = torch.randint(1, TOPK + 1, (rows,), generator=g, device="cuda", dtype=torch.int32)
    lengths[0] = 0
    sink = torch.randn((HEADS,), generator=g, device="cuda")
    return q, indices, lengths, sink


def test_prefill_matches_torch_and_is_faster(backend):
    torch, m = backend
    q, indices, lengths, sink = sparse_inputs(torch, 1024, 8192, 0)
    kv = torch.randn((8192, 1, DIM), device="cuda").to(torch.bfloat16)
    out, lse = m.prefill_attn_varlen_sparse(q, kv, indices, DIM ** -0.5, attn_sink=sink, index_length=lengths)
    ref, ref_lse = m.torch_sparse_prefill(q, kv, indices, DIM ** -0.5, sink, lengths)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-3)
    fast = timed(torch, lambda: m.flashinfer_sparse_attention(q, kv, indices, DIM ** -0.5, sink, lengths))
    slow = timed(torch, lambda: m.torch_sparse_prefill(q, kv, indices, DIM ** -0.5, sink, lengths))
    print(f"prefill rows=1024 topk={TOPK} heads={HEADS}: flashinfer {fast:.3f} ms, torch {slow:.3f} ms")
    assert fast < slow


def test_decode_matches_torch(backend):
    torch, m = backend
    blocks, page = 128, 64
    q, indices, lengths, sink = sparse_inputs(torch, 64, blocks * page, 1)
    values = torch.randn((blocks, page, DIM), device="cuda")
    cache = torch.empty((blocks, page, 1, DIM + 16), dtype=torch.uint8, device="cuda")
    cache[:, :, 0, :DIM].copy_(values.to(torch.float8_e4m3fn).view(torch.uint8))
    cache[:, :, 0, DIM:].fill_(126)
    args = (q, cache, DIM, indices, object(), DIM ** -0.5)
    out, lse = m.decode_mla_mqa_sparse(*args, attn_sink=sink, index_length=lengths)
    ref, ref_lse = m.torch_sparse_decode(q, cache, indices, DIM ** -0.5, sink, lengths, head_dim_v=DIM)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-3)
    fast = timed(torch, lambda: m.flashinfer_sparse_decode(q, cache, indices, DIM ** -0.5, sink, lengths, head_dim_v=DIM))
    slow = timed(torch, lambda: m.torch_sparse_decode(q, cache, indices, DIM ** -0.5, sink, lengths, head_dim_v=DIM))
    print(f"decode eager batch=64 topk={TOPK} heads={HEADS}: flashinfer {fast:.3f} ms, torch {slow:.3f} ms")

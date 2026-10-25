"""V4.1 `attention` on SM90: the resolver's choice and the `superinfer.kernels.attention` entry point."""

import sys
import types

import numpy as np
import pytest

from deepinfer.platform import build_profile, detect_capabilities, platform_facts
from superinfer.kernels import attention
from superinfer.kernels.attention.reference import sparse_attention_ref


def test_sm90_attention_resolves_to_flashinfer_when_flashinfer_mla_imports(monkeypatch):
    sm90 = platform_facts("sm90")
    package = types.ModuleType("flashinfer")
    mla = types.ModuleType("flashinfer.mla")
    mla.BatchMLAPagedAttentionWrapper = mla.MLAPlanMetadata = object
    package.mla = mla
    monkeypatch.setitem(sys.modules, "flashinfer", package)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", mla)
    present = detect_capabilities(sm90)
    assert "flashinfer_mla_sparse" in present
    assert build_profile("sm90", capabilities=present).kernels["attention"] == "flashinfer_mla_sparse_sm90"
    assert attention.SHIPPED == "flashinfer"

    monkeypatch.setitem(sys.modules, "flashinfer", None)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", None)
    absent = detect_capabilities(sm90)
    assert "flashinfer_mla_sparse" not in absent
    assert build_profile("sm90", capabilities=absent).kernels["attention"] == "torch_sparse_attention"


def test_attention_entry_raises_named_error_without_the_module(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    query, kv = torch.zeros(1, 64, 512, dtype=torch.bfloat16), torch.zeros(4, 1, 512, dtype=torch.bfloat16)
    indices = torch.zeros(1, 4, dtype=torch.int32)
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", None)
    with pytest.raises(attention.AttentionKernelUnavailable, match="flashinfer.mla"):
        attention.sparse_attention(query, kv, indices, 0.1, impl="flashinfer")
    monkeypatch.setenv("SUPERINFER_FLASHMLA_CUTLASS", str(tmp_path))
    from superinfer.kernels.upstream.flashmla.flash_mla import flash_mla_interface

    flash_mla_interface.load_cuda.cache_clear()
    with pytest.raises(attention.AttentionKernelUnavailable, match="superinfer_flash_mla_sm90"):
        attention.sparse_attention(query, kv, indices, 0.1, impl="flashmla")
    assert not attention.available("flashinfer") and not attention.available("flashmla")


@pytest.mark.gpu
@pytest.mark.parametrize("impl", attention.IMPLEMENTATIONS)
def test_sm90_sparse_attention_matches_numpy_reference(impl):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an SM90 device")
    if not attention.available(impl):
        pytest.skip(f"{impl} is not built in this process")
    rows, heads, dim, slots, topk = 48, 64, 512, 4096, 512
    g = torch.Generator().manual_seed(0)
    query = torch.randn(rows, heads, dim, generator=g).bfloat16()
    kv = torch.randn(slots, 1, dim, generator=g).bfloat16()
    indices = torch.stack([torch.randperm(slots, generator=g)[:topk] for _ in range(rows)]).int()
    indices[::5, ::3] = -1  # dead entries anywhere in a row
    indices[1::7, -9:] = slots + 3  # out of range counts as dead
    indices[2] = -1  # a row with no live entry
    lengths = torch.randint(1, topk + 1, (rows,), generator=g).int()
    sink = torch.randn(heads, generator=g)
    scale = dim**-0.5
    out, lse = attention.sparse_attention(
        query.cuda(), kv.cuda(), indices.cuda(), scale, sink.cuda(), lengths.cuda(), impl=impl
    )
    ref_out, ref_lse = sparse_attention_ref(
        query.float().numpy(), kv.float().numpy(), indices.numpy(), scale, sink.numpy(), lengths.numpy()
    )
    np.testing.assert_allclose(out.float().cpu().numpy(), ref_out, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(lse.cpu().numpy(), ref_lse, atol=1e-2, rtol=1e-3)

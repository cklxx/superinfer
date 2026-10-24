from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

from ._support import ROOT


@pytest.fixture(autouse=True)
def runtime_dependencies():
    global torch, PlatformGPU, resolve_precision_profile
    torch = pytest.importorskip("torch")
    from deepinfer.platform import PlatformGPU, resolve_precision_profile


def backend(monkeypatch, architecture="sm90"):
    import deepinfer

    platform = PlatformGPU()
    platform.precision_profile = resolve_precision_profile(architecture)
    monkeypatch.setitem(deepinfer.__dict__, "PLATFORM", platform)
    calls = []
    if architecture == "sm100":

        def prefill(*args, **kwargs):
            calls.append(("flash_mla_sparse_fwd", args, kwargs))
            q = args[0]
            return torch.ones_like(q), None, torch.zeros(q.shape[:2])

        def decode(**kwargs):
            calls.append(("flash_mla_with_kvcache", (), kwargs))
            q = kwargs["q"]
            return torch.ones_like(q), torch.zeros((*q.shape[:3], 1))

        flash = types.ModuleType("flash_mla")
        flash.flash_mla_sparse_fwd = prefill
        flash.flash_mla_with_kvcache = decode
        flash.fused_norm_rope_attn_rope_cast = object()
        interface = types.ModuleType("flash_mla.flash_mla_interface")
        interface.FlashMLASchedMeta = type("FlashMLASchedMeta", (), {})
        monkeypatch.setitem(sys.modules, "flash_mla", flash)
        monkeypatch.setitem(sys.modules, "flash_mla.flash_mla_interface", interface)
    else:
        monkeypatch.setitem(sys.modules, "flash_mla", None)
        monkeypatch.setitem(sys.modules, "flash_mla.flash_mla_interface", None)
    spec = importlib.util.spec_from_file_location("sm90_test_attention", ROOT / "deepinfer/model_executor/layers/attention_backend.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls


def make_cache(values, exponent=127):
    # Physical blocks have a padded outer stride, as in the engine arena.
    cache = torch.empty_strided((3, 4, 1, 528), (4 * 528 + 64, 528, 528, 1), dtype=torch.uint8)
    records = cache[:, :, 0]
    data = torch.zeros((3, 4, 512))
    data[:, :, 0] = torch.tensor(values).reshape(3, 4)
    records[:, :, :512].copy_(data.to(torch.float8_e4m3fn).view(torch.uint8))
    records[:, :, 512:].fill_(exponent)
    return cache, data.reshape(12, 512) * 2.0 ** (exponent - 127)


@pytest.mark.parametrize("sink", [False, True])
def test_sparse_prefill_sink_lengths_and_invalid_rows(monkeypatch, sink):
    sink = torch.tensor([0.0, 1.0]) if sink else None
    m, calls = backend(monkeypatch)
    q = torch.zeros((3, 2, 512), dtype=torch.bfloat16)
    q[:, :, 0] = torch.tensor([[1.0, 0.5], [0.25, 1.0], [1.0, 1.0]])
    kv = torch.zeros((5, 1, 512), dtype=torch.bfloat16)
    kv[:, 0, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    indices = torch.tensor([[3, 0, -1], [1, 4, 2], [-1, -1, -1]], dtype=torch.int32)
    lengths = torch.tensor([2, 1, 0], dtype=torch.int32)
    out, lse = m.prefill_attn_varlen_sparse(q, kv, indices, 0.5, attn_sink=sink, index_length=lengths)
    expected = torch.zeros_like(out)
    for row, ids in enumerate([[3, 0], [1], []]):
        for head in range(2):
            scores = [float(q[row, head, 0]) * float(kv[i, 0, 0]) * 0.5 for i in ids]
            denominator = sum(math.exp(v) for v in scores) + (math.exp(float(sink[head])) if sink is not None else 0)
            if denominator:
                expected[row, head, 0] = sum(math.exp(v) * float(kv[i, 0, 0]) for i, v in zip(ids, scores)) / denominator
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert torch.isneginf(lse[2]).all() and not calls
    assert m.FlashMLASchedMeta is object


@pytest.mark.parametrize("extra", [False, True])
def test_paged_decode_matches_prefill_with_extra_cache(monkeypatch, extra):
    m, _ = backend(monkeypatch)
    cache, values = make_cache(range(1, 13))
    ca, extra_values = make_cache(range(12, 0, -1), 128)
    q = torch.zeros((2, 2, 512), dtype=torch.bfloat16)
    q[:, :, 0] = 0.125
    idx = torch.tensor([[9, 1, -1], [0, 7, 3]], dtype=torch.int32)
    lengths = torch.tensor([2, 1], dtype=torch.int32)
    extra_idx = torch.tensor([[2, 8], [6, -1]], dtype=torch.int32)
    extra_lengths = torch.tensor([1, 0], dtype=torch.int32)
    kwargs = dict(key_cache_extra=ca, indices_in_kvcache_extra=extra_idx, index_length_extra=extra_lengths) if extra else {}
    output, lse = m.decode_mla_mqa_sparse(q, cache, 512, idx, object(), 0.5, attn_sink=torch.zeros(2), index_length=lengths, **kwargs)
    combined = values
    full_idx = idx.clone()
    full_idx[torch.arange(3)[None, :] >= lengths[:, None]] = -1
    if extra:
        combined = torch.cat((values, extra_values))
        fixed = extra_idx.clone() + 12
        fixed[(extra_idx < 0) | (torch.arange(2)[None, :] >= extra_lengths[:, None])] = -1
        full_idx = torch.cat((full_idx, fixed), 1)
    expected, expected_lse = m.torch_sparse_prefill(q, combined[:, None, :].to(torch.bfloat16), full_idx, 0.5, torch.zeros(2))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)


def test_sm100_calls_and_metadata_type_unchanged(monkeypatch):
    m, calls = backend(monkeypatch, "sm100")
    q = torch.zeros((1, 64, 512), dtype=torch.bfloat16)
    idx = torch.zeros((1, 8), dtype=torch.int32)
    kv = torch.zeros((8, 1, 512), dtype=torch.bfloat16)
    m.prefill_attn_varlen_sparse(q, kv, idx, 0.5)
    sched = m.FlashMLASchedMeta()
    cache, _ = make_cache(range(1, 13))
    m.decode_mla_mqa_sparse(q, cache, 512, idx, sched, 0.5, batch_invariant=True)
    assert [c[0] for c in calls] == ["flash_mla_sparse_fwd", "flash_mla_with_kvcache"]
    assert calls[0][2]["topk_length"] is None
    assert calls[1][2]["tile_scheduler_metadata"] is sched
    assert calls[1][2]["enable_batch_invariant"] is True
    assert calls[1][2]["is_fp8_kvcache"] is True


def test_fused_and_fp4_cache_refusal(monkeypatch):
    m, _ = backend(monkeypatch)
    q = torch.zeros((1, 2, 512), dtype=torch.bfloat16)
    idx = torch.zeros((1, 8), dtype=torch.int32)
    with pytest.raises(ValueError, match="before weight permutation"):
        m.prefill_attn_varlen_sparse(q, torch.zeros((1, 1, 512)), idx, 0.5, fused_norm_rope_cast_kwargs={})
    with pytest.raises(ValueError, match="disable FP4 KV"):
        m.decode_mla_mqa_sparse(q, torch.zeros((1, 4, 1, 288), dtype=torch.uint8), 512, idx, object(), 0.5)


def test_metadata_modules_share_selected_schedule_type():
    import ast

    for file in ["input_metadata.py", "dflash.py"]:
        tree = ast.parse((ROOT / "deepinfer/model_executor/input_metadata" / file).read_text())
        imports = [
            node for node in tree.body if isinstance(node, ast.ImportFrom) and any(a.name == "FlashMLASchedMeta" for a in node.names)
        ]
        assert len(imports) == 1 and imports[0].module == "deepinfer.model_executor.layers.attention_backend"

from __future__ import annotations

import contextlib
import dataclasses
import types
from typing import NamedTuple

import pytest

from ._support import definitions


@pytest.fixture(autouse=True)
def runtime_dependencies():
    global torch, AttrDict, build_profile
    torch = pytest.importorskip("torch")
    from deepinfer.attrdict import AttrDict
    from deepinfer.platform import build_profile


def indexer(monkeypatch, architecture="sm90", extra_capabilities=()):
    profile = build_profile(architecture)
    if extra_capabilities:
        profile = build_profile(architecture, capabilities=profile.platform.capabilities | set(extra_capabilities))
    platform = types.SimpleNamespace(profile=profile, fp8_sf_type=torch.int32, is_npu=False)
    cache = definitions(
        monkeypatch,
        "deepinfer/model_executor/layers/tilelang_ops/cache_common.py",
        {"KVCacheFormat", "KVCacheTensors", "FP4_INDEX_KV_FORMAT", "FP8_FLOAT32_SF_INDEX_KV_FORMAT", "split_kv_cache"},
        dataclass=dataclasses.dataclass,
        NamedTuple=NamedTuple,
        torch=torch,
        cast=lambda _type, x: x,
    )
    calls = []

    def call(name):
        def run(*args, **kwargs):
            calls.append((name, args, kwargs))
            return torch.zeros((args[0][0].shape[0], 16)) if isinstance(args[0], tuple) else object()

        return run

    dg = types.SimpleNamespace(
        **{
            name: call(name)
            for name in [
                "fp8_fp4_mqa_logits",
                "fp8_fp4_paged_mqa_logits",
                "fp8_fp4_sparse_mqa_logits",
                "fp8_fp4_paged_sparse_mqa_logits",
                "get_paged_mqa_logits_metadata",
            ]
        },
        get_num_sms=lambda: 1,
    )
    timer = types.SimpleNamespace(record=lambda *a, **k: contextlib.nullcontext())

    def topk(scores, k, *, end, output_idx=None, output_idx_offset=None, **kwargs):
        scores = scores.clone()
        scores[torch.arange(scores.shape[1])[None, :] >= end[:, None]] = -torch.inf
        count = min(k, scores.shape[1])
        values, idx = torch.topk(scores, count, dim=1)
        idx[torch.isneginf(values)] = -1
        idx = idx.to(torch.int32)
        if output_idx_offset is not None:
            idx = torch.where(idx >= 0, idx + output_idx_offset[:, None], idx)
        idx = torch.sort(torch.where(idx < 0, 2**30, idx), dim=1).values
        idx[idx == 2**30] = -1
        if count < k:
            idx = torch.nn.functional.pad(idx, (0, k - count), value=-1)
        if output_idx is not None:
            output_idx.copy_(idx)
        return None, idx

    def convert(idx, block_size, lens, tables):
        original = idx[:, 0].long()
        safe = original.clamp_min(0)
        physical = tables.gather(1, safe // block_size) * block_size + safe % block_size
        idx[:, 0].copy_(torch.where(original >= 0, physical, -1).int())

    def compact(blocks, lens, bs):
        counts = (lens[:, None] - blocks * bs).clamp(0, bs)
        return counts.masked_fill(blocks < 0, 0).sum(1).int()

    def restore(indices, blocks, bs, offset=None):
        safe = indices.clamp_min(0).long()
        ids = blocks.gather(1, safe // bs) * bs + safe % bs
        if offset is not None:
            ids += offset[:, None]
        indices.copy_(torch.where(indices >= 0, ids, -1).int())

    module = definitions(
        monkeypatch,
        "deepinfer/model_executor/models/v4_modules/index_attn.py",
        {
            "_align_mqa_weights",
            "non_mx_index_query",
            "candidate_token_indices",
            "torch_candidate_mqa_logits",
            "_torch_candidate_mqa_chunk",
            "gather_candidate_logits",
            "MQA",
        },
        torch=torch,
        nn=torch.nn,
        PLATFORM=platform,
        deep_gemm=dg,
        topk=topk,
        convert_kv_index=convert,
        FP4_INDEX_KV_FORMAT=cache.FP4_INDEX_KV_FORMAT,
        FP8_FLOAT32_SF_INDEX_KV_FORMAT=cache.FP8_FLOAT32_SF_INDEX_KV_FORMAT,
        split_kv_cache=cache.split_kv_cache,
        get_enable_timer_layer=lambda x: (1, 1, [1]),
        cuda_timer=timer,
        cuda_graph_timer=timer,
        get_candidate_compact_lens=compact,
        restore_candidate_indices_inplace=restore,
        cast=lambda _type, x: x,
    )
    obj = module.MQA.__new__(module.MQA)
    torch.nn.Module.__init__(obj)
    obj.profile = profile
    obj.cache_format = cache.FP4_INDEX_KV_FORMAT if profile.cache.index_kv == "fp4" else cache.FP8_FLOAT32_SF_INDEX_KV_FORMAT
    obj.ratio_key = "1"
    obj.layer_idx = 0
    obj.n_head = 32
    obj.head_dim = 128
    obj.topk_tokens = 3
    obj.max_kv_len = 16
    obj.compute_chunk_size = 8
    obj.is_candidate_topk_source = False
    obj.use_candidate_topk = False
    return module, obj, cache, calls


def q_fixture():
    q = torch.zeros((2, 32, 128))
    q[:, 0, 0] = torch.tensor([1.0, -1.0])
    q[:, 1, 1] = 1.0
    w = torch.zeros((2, 32))
    w[:, 0] = 1.0
    w[:, 1] = 0.5
    return q.to(torch.float8_e4m3fn), w


def k_fixture():
    k = torch.zeros((16, 128))
    k[:, 0] = torch.arange(16).float() - 8
    k[:, 1] = torch.arange(16).remainder(4).float()
    return k.to(torch.float8_e4m3fn)


def test_query_scale_fold_and_weight_alignment(monkeypatch):
    m, _, _, _ = indexer(monkeypatch)
    q, w = q_fixture()
    scales = torch.arange(64).reshape(2, 32, 1).float() / 32 + 1
    (out, sf), weights = m.non_mx_index_query(q, scales, w.to(torch.bfloat16))
    assert out is q and sf is None and weights.dtype == torch.float32
    torch.testing.assert_close(weights, w * scales[:, :, 0])
    aligned = m._align_mqa_weights(torch.ones((2, 3)))
    assert aligned.shape == (2, 3) and aligned.stride(0) * aligned.element_size() % 16 == 0
    assert torch.equal(aligned, torch.ones((2, 3)))


@pytest.mark.parametrize("architecture", ["sm100", "sm90"])
def test_dense_native_dispatch_uses_profile_operands_and_metadata(monkeypatch, architecture):
    _, obj, _, calls = indexer(monkeypatch, architecture)
    q, w = q_fixture()
    qsf = torch.ones((2, 32), dtype=torch.int32) if architecture == "sm100" else None
    w = w.to(torch.bfloat16 if architecture == "sm100" else torch.float32)
    meta = types.SimpleNamespace(
        ks={"1": torch.tensor([0, 0], dtype=torch.int32)},
        ke={"1": torch.tensor([16, 16], dtype=torch.int32)},
        klen={"1": torch.tensor([16, 16], dtype=torch.int32)},
        mlp_relu_schedule_metadata={},
        query_indices=torch.tensor([0, 0], dtype=torch.int32),
        block_tables=torch.tensor([[1, 0], [1, 0]], dtype=torch.int32),
    )
    obj._compute_prefill_p_sum((q, qsf), (k_fixture(), torch.ones(16)), w, meta, slice(0, 2), None, 0, None)
    assert calls[-1][0] == "fp8_fp4_mqa_logits"
    assert calls[-1][1][0][1] is qsf or torch.equal(calls[-1][1][0][1], qsf)
    obj._get_decode_metadata(q.dtype, 64, meta, None, 0, None)
    assert ("indices" in calls[-1][2]) == (architecture == "sm100")
    cache = torch.zeros((1, 64, 1, 68 if architecture == "sm100" else 132), dtype=torch.uint8)
    obj._compute_decode_p_sum((q, qsf), cache, w, meta, object(), None, 0)
    assert calls[-1][0] == "fp8_fp4_paged_mqa_logits"
    assert ("indices" in calls[-1][2]) == (architecture == "sm100")


@pytest.mark.parametrize("starts", [[0, 0], [3, 5]])
def test_candidate_prefill_logits_and_selected_indices_match_bf16_reference(monkeypatch, starts):
    m, obj, _, calls = indexer(monkeypatch)
    q, w = q_fixture()
    k = k_fixture()
    sf = torch.ones(16)
    blocks = torch.tensor([[0, 2, -1], [1, 3, -1]], dtype=torch.int32)
    starts = torch.tensor(starts, dtype=torch.int32)
    lens = torch.tensor([10, 8], dtype=torch.int32)
    ends = starts + lens
    scores = m.torch_candidate_mqa_logits(q, (k, sf), w, blocks, 2, starts, ends)
    assert scores.stride(0) * scores.element_size() % 1024 == 0
    expected = torch.full_like(scores, -torch.inf)
    for row in range(2):
        for col in range(6):
            local = int(blocks[row, col // 2]) * 2 + col % 2
            if 0 <= local < int(lens[row]):
                key = k[int(starts[row]) + local].float()
                expected[row, col] = sum(max(float(torch.dot(q[row, h].float(), key)), 0) * float(w[row, h]) for h in range(32))
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)
    # Exercise the production top-k pipeline, including restored gathered offsets.
    obj.use_candidate_topk = True
    runtime = types.SimpleNamespace(
        block_candidate_idxs=blocks, candidate_topk_block=3, candidate_block_size_before_compress=2, candidate_mqa_lens=None
    )
    obj.kv_compress_ratio = 1
    meta = types.SimpleNamespace(ks={"1": starts}, ke={"1": ends}, klen={"1": lens})
    actual = obj._topk_prefill(q, None, w, k, sf, meta, runtime)
    vals, cols = expected.topk(3, dim=1)
    local = blocks.gather(1, cols // 2) * 2 + cols % 2
    expected_indices = torch.sort(local + starts[:, None], dim=1).values.int()
    assert torch.equal(actual, expected_indices)
    assert not calls  # SM100 sparse kernel and schedule are never selected.


@pytest.mark.parametrize("page_size", [4, 32, 128])
def test_paged_fp8_layout_and_candidate_indices(monkeypatch, page_size):
    m, obj, cache, calls = indexer(monkeypatch)
    obj.max_kv_len = page_size * 2
    # Block-wide sections: all FP8 data followed by all FP32 scales.
    raw = torch.zeros((2, page_size, 1, 132), dtype=torch.uint8)
    _, views = cache.split_kv_cache(raw, obj.cache_format)
    logical = torch.zeros((2, page_size, 128))
    logical[:, :, 0] = torch.arange(2 * page_size).reshape(2, page_size).remainder(16).float() - 8
    views.quantized_data.view(torch.uint8).copy_(logical.to(torch.float8_e4m3fn).view(torch.uint8))
    views.sf_data.fill_(1.0)
    q, w = q_fixture()
    tables = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
    meta = types.SimpleNamespace(
        klen={"1": torch.tensor([page_size + 2, page_size], dtype=torch.int32)}, block_tables=tables, query_indices=torch.tensor([0, 0])
    )
    blocks = torch.tensor([[0, 2], [0, 1]], dtype=torch.int32)
    out = obj._compute_decode_p_sum((q, None), raw, w, meta, None, blocks, 2)
    expected = torch.full_like(out, -torch.inf)
    for row in range(2):
        for col in range(4):
            local = int(blocks[row, col // 2]) * 2 + col % 2
            if local < int(meta.klen["1"][row]):
                key = logical[int(tables[row, local // page_size]), local % page_size]
                expected[row, col] = sum(max(float(torch.dot(q[row, h].float(), key)), 0) * float(w[row, h]) for h in range(32))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert not calls


def paged_fixture(cache, layout, page_size):
    """Two pages of FP8 index cache in block-wide sections, row tables, and lengths ending mid-page."""
    raw = torch.zeros((2, page_size, 1, 132), dtype=torch.uint8)
    _, views = cache.split_kv_cache(raw, layout)
    logical = torch.zeros((2, page_size, 128))
    logical[:, :, 0] = torch.arange(2 * page_size).reshape(2, page_size).remainder(16).float() - 8
    logical[:, :, 1] = torch.arange(2 * page_size).reshape(2, page_size).remainder(5).float()
    views.quantized_data.view(torch.uint8).copy_(logical.to(torch.float8_e4m3fn).view(torch.uint8))
    views.sf_data.copy_(torch.arange(2 * page_size).reshape(2, page_size, 1).remainder(3).float() * 0.5 + 0.5)
    tables = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
    meta = types.SimpleNamespace(
        klen={"1": torch.tensor([page_size + 5, page_size - 3], dtype=torch.int32)},
        block_tables=tables,
        query_indices=torch.tensor([0, 0]),
        mlp_relu_schedule_metadata={},
    )
    return raw, views, meta


def test_sm90_candidate_page64_gathers_from_the_deepgemm_dense_kernel(monkeypatch):
    m, obj, cache, calls = indexer(monkeypatch)
    obj.max_kv_len = 128
    raw, views, meta = paged_fixture(cache, obj.cache_format, 64)
    q, w = q_fixture()
    lens = meta.klen["1"]
    dense_blocks = torch.arange(2, dtype=torch.int32)[None, :].expand(2, -1)
    dense = m.torch_candidate_mqa_logits(
        q, (views.quantized_data, views.sf_data), w, dense_blocks, 64, torch.zeros_like(lens), lens, block_table=meta.block_tables
    )
    # Past each row's length the dense kernel leaves garbage; the gather must not read it as valid.
    dense = torch.where(torch.isneginf(dense), torch.full_like(dense, 123.0), dense)

    def paged_logits(q_paged, kv_cache, weights, context_lens, block_table, schedule, max_context_len, **kwargs):
        calls.append(("fp8_fp4_paged_mqa_logits", (q_paged, kv_cache), kwargs))
        assert kv_cache is raw and torch.equal(context_lens[:, 0], lens) and max_context_len == obj.max_kv_len
        assert schedule == "dense-schedule" and "indices" not in kwargs
        return dense

    m.deep_gemm.fp8_fp4_paged_mqa_logits = paged_logits
    m.deep_gemm.get_paged_mqa_logits_metadata = lambda *a, **kw: calls.append(("metadata", a, kw)) or "dense-schedule"
    blocks = torch.tensor([[0, 9, -1, 5], [7, 0, 2, -1]], dtype=torch.int32)
    schedule = obj._get_decode_metadata(q.dtype, 64, meta, blocks, 8, None)
    out = obj._compute_decode_p_sum((q, None), raw, w, meta, schedule, blocks, 8)
    expected = m.torch_candidate_mqa_logits(
        q, (views.quantized_data, views.sf_data), w, blocks, 8, torch.zeros_like(lens), lens, block_table=meta.block_tables
    )
    assert [c[0] for c in calls] == ["metadata", "fp8_fp4_paged_mqa_logits"]
    assert out.stride(0) == expected.stride(0) and out.stride(0) * out.element_size() % 1024 == 0
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("page_size,candidates", [(64, True), (128, True), (128, False), (32, False)])
def test_triton_indexer_capability_dispatches_the_reference_contract(monkeypatch, page_size, candidates):
    import superinfer.kernels.indexer.paged_decode as paged_decode

    m, obj, cache, calls = indexer(monkeypatch, extra_capabilities={"triton_indexer"})
    raw, views, meta = paged_fixture(cache, obj.cache_format, page_size)
    q, w = q_fixture()
    seen = []

    def triton_stub(*args, block_table=None):
        seen.append((args, block_table))
        return m.torch_candidate_mqa_logits(*args, block_table=block_table)

    monkeypatch.setattr(paged_decode, "triton_paged_mqa_logits", triton_stub, raising=False)
    blocks, block_size = (torch.tensor([[0, 9, -1, 5], [7, 0, 2, -1]], dtype=torch.int32), 8) if candidates else (None, 0)
    assert obj._get_decode_metadata(q.dtype, page_size, meta, blocks, block_size, None) is None
    out = obj._compute_decode_p_sum((q, None), raw, w, meta, None, blocks, block_size)
    (args, table), = seen
    assert table is meta.block_tables and args[3].dtype == torch.int32
    assert args[1][0].data_ptr() == views.quantized_data.data_ptr() and args[1][1].data_ptr() == views.sf_data.data_ptr()
    assert args[4] == (block_size if candidates else page_size)
    assert torch.equal(out, m.torch_candidate_mqa_logits(*args, block_table=table))
    assert not calls


def test_shared_prefill_index_cache_is_loaded_once(monkeypatch):
    m, obj, _, _ = indexer(monkeypatch)
    q, w = q_fixture()
    keys = k_fixture()
    scales = torch.ones(16)
    loads = []
    m.load_paged_kv_cache = lambda *a, **kw: (loads.append(kw) or keys, scales, None)
    obj.use_shared_index_k = True
    obj.store_index_k = True
    runtime = types.SimpleNamespace(loaded_prefill_index_kv=None)
    meta = types.SimpleNamespace(load_segments_ca={"1": object()}, total_k_compressed={"1": 16})
    result = obj._load_prefill_kv(torch.empty(0), meta, runtime)
    obj.store_index_k = False
    reused = obj._load_prefill_kv(torch.empty(0), meta, runtime)
    assert reused is result and len(loads) == 1 and loads[0]["layout"] is obj.cache_format


@pytest.mark.parametrize("architecture", ["sm100", "sm90"])
def test_constructor_and_query_cast_use_the_same_cache_profile(monkeypatch, architecture):
    m, _, cache, _ = indexer(monkeypatch, architecture)

    class IndexParameters(torch.nn.Module):
        n_head = 32
        head_dim = 128
        rope_dim = 32
        topk_tokens = 8
        kv_compress_ratio = 1

    m.MQAIndexer = IndexParameters
    m.AttrDict = AttrDict
    m.envs = types.SimpleNamespace(DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=1 << 20)
    rotary = types.SimpleNamespace(cos_sin_cache=torch.ones((2, 32)), rotary_dim=32, is_neox_style=False)
    obj = m.MQA(IndexParameters(), 0, AttrDict(runtime_max_model_len=2048), rotary, store_index_k=False)
    expected = cache.FP4_INDEX_KV_FORMAT if architecture == "sm100" else cache.FP8_FLOAT32_SF_INDEX_KV_FORMAT
    assert obj.cache_format is expected
    calls = []
    m.RopeArgs = lambda *a, **kw: (a, kw)
    m.CastArgs = types.SimpleNamespace(from_cache_format=lambda layout: layout)

    def fused(value, **kwargs):
        calls.append((value.shape, kwargs))
        return value, torch.ones((2, 32, 1))

    m.fused_norm_rope_hadamard_cast_store_kvcache = fused
    obj._quantize_q(torch.zeros((2, 32 * 128)), types.SimpleNamespace(positions=torch.arange(2)))
    assert calls[-1][0] == (2, 32, 128)
    assert calls[-1][1]["cast_args"] is expected

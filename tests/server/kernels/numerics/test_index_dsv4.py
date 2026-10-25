"""V4 MX logits and decode top-k through the engine's MQA adapters.

The MX options need SM100 and DeepGEMM; H200/SM90 and the local SM89 record
architecture skips. Inputs use the engine's FP4/UE8M0-32 layout, and the fp32
oracle decodes those exact bytes. Invalid logits are unspecified by DeepGEMM,
so only valid dense/sparse columns are compared.

The fixture pins optional fused capabilities off. The fused top-k option is
therefore selected directly on a small MQA stand-in, whose preceding logits
stage supplies deterministic scores; selection and physical-page remapping
still run the unmodified MQA._topk_decode and actual kernel. The unfused
option calls deep_select plus the engine's TileLang convert_kv_index, never a
replacement top-k implementation. Both paths compare exact physical slots.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import MethodType, SimpleNamespace

import pytest

from ._fixture import Tolerance, definitions, load_file, skip

pytestmark = pytest.mark.numerics

INDEX_SOURCE = "deepinfer/model_executor/models/v4_modules/index_attn.py"
HEADS, DIM, PAGE = 12, 128, 64
TOLERANCES = {
    ("index", "fp8_fp4_mqa_logits"): Tolerance(
        2.0**-5, "positive weights: six bf16 roundings (ReLU, three FMAs, two head sums) plus fp32 dot; shared FP4 bytes",
    ),
    ("candidate_index", "fp8_fp4_sparse_mqa_logits"): Tolerance(
        2.0**-5, "same 12-head bf16 reduction as dense MX logits; positive weights avoid cancellation and FP4 storage error is excluded",
    ),
    ("decode_index", "fp8_fp4_paged_sparse_mqa_logits"): Tolerance(
        2.0**-5, "same six bf16 roundings as dense MX logits; fp32 reference decodes the identical paged FP4 values and UE8M0 scales",
    ),
    ("index_topk", "triton_topk_remap"): Tolerance(
        0.0, "distinct fp32 scores uniquely select integer physical slots, which must match exactly including -1 padding",
    ),
    ("index_topk", "topk+convert_kv_index"): Tolerance(
        0.0, "top-k ordering and integer block-table remapping are exact for distinct fp32 scores",
    ),
}


def mx_adapter(env, monkeypatch, row, kernel):
    facts = {"page_size": PAGE, "candidates": True} if row == "decode_index" else {}
    selected = env.kernel(row, **facts)
    if env.capability < (10, 0):
        skip(row, kernel, f"MX FP4 index logits need SM100; profile selects {selected!r}", env.label)
    deep_gemm = env.require_deep_gemm(row, kernel)
    mod = definitions(
        monkeypatch, INDEX_SOURCE,
        {"_align_mqa_weights", "MQA._compute_prefill_p_sum", "MQA._get_sparse_prefill_metadata",
         "MQA._get_decode_metadata", "MQA._compute_decode_p_sum"},
        torch=env.torch, deep_gemm=deep_gemm, PLATFORM=env.platform,
    )
    layer = SimpleNamespace(profile=env.profile, ratio_key="4", max_kv_len=2048, n_head=HEADS)
    layer._get_sparse_prefill_metadata = MethodType(mod._get_sparse_prefill_metadata, layer)
    return mod, layer


def fp4_operand(env, shape, salt):
    """Prepare packed E2M1 input, independently decode its nibbles/scales in fp32."""
    from deep_gemm.utils import per_token_cast_to_fp4

    torch = env.torch
    value = env.randn(shape, salt, torch.bfloat16)
    packed, scales = per_token_cast_to_fp4(
        value.reshape(-1, DIM), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True,
    )
    packed = packed.reshape(*shape[:-1], DIM // 2).contiguous()
    scales = scales.reshape(shape[:-1]).contiguous()
    bits = packed.view(torch.uint8)
    codes = torch.stack((bits & 15, bits >> 4), dim=-1).reshape(shape).long()
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=env.device)
    decoded = magnitudes[codes & 7] * torch.where(codes < 8, 1.0, -1.0)
    exponent = scales.unsqueeze(-1).view(torch.uint8).float() - 127
    reference = (decoded.reshape(*shape[:-1], 4, 32) * torch.exp2(exponent)[..., None]).reshape(shape)
    return (packed, scales), reference


def mx_query(env, mod, rows, salt):
    query, reference = fp4_operand(env, (rows, HEADS, DIM), salt)
    # The SM100 kernel accumulates the head reduction in bf16. Positive weights
    # give a bounded relative rounding error while signed Q/K still exercise ReLU.
    weights = env.randn((rows, HEADS), salt + 1, env.torch.bfloat16, scale=HEADS**-0.5).abs() + 0.125
    return query, reference, mod._align_mqa_weights(weights)


def score_reference(torch, query, keys, weights):
    return (torch.einsum("qhd,qtd->qht", query.float(), keys.float()).relu() * weights.float()[..., None]).sum(1)


def candidate_blocks(env, lengths, block_size, count, salt):
    """Native metadata infers min(count, ceil(length/block)) valid prefix entries."""
    torch = env.torch
    total = int((lengths.max().item() + block_size - 1) // block_size)
    priorities = env.randn((len(lengths), total), salt)
    blocks = torch.full((len(lengths), count), -1, dtype=torch.int32, device=env.device)
    for row, length in enumerate(lengths.tolist()):
        available = (length + block_size - 1) // block_size
        take = min(count, available)
        if take:
            # Always include the last, potentially partial block. Other selected
            # blocks are sorted/unique as required by DeepGEMM's sparse schedule.
            chosen = priorities[row, :available - 1].argsort()[:take - 1]
            chosen = torch.cat((chosen, chosen.new_tensor([available - 1]))).sort().values
            blocks[row, :take] = chosen.int()
    return blocks


def compact_columns(torch, blocks, block_size, lengths):
    local = (blocks.long()[..., None] * block_size + torch.arange(block_size, device=blocks.device)).flatten(1)
    return local, (local >= 0) & (local < lengths[:, None])


@pytest.mark.kernel_role("deepseek_v4_1", "index", "fp8_fp4_mqa_logits")
def test_index_dsv4_index_fp8_fp4_mqa_logits(env, monkeypatch):
    row, kernel = "index", "fp8_fp4_mqa_logits"
    mod, layer = mx_adapter(env, monkeypatch, row, kernel)
    torch = env.torch
    query, q_ref, weights = mx_query(env, mod, 24, 101)
    keys, k_ref = fp4_operand(env, (512, DIM), 103)
    starts = torch.tensor([5] * 12 + [149] * 12, dtype=torch.int32, device=env.device)
    lengths = torch.tensor([137 + 5 * i for i in range(12)] * 2, dtype=torch.int32, device=env.device)
    metadata = SimpleNamespace(ks={"4": starts}, ke={"4": starts + lengths})
    layer.max_kv_len = int(lengths.max().item())
    # Nonzero chunk start catches missing query, weight, and metadata slicing.
    chunk = slice(8, 24)
    candidate = mod._compute_prefill_p_sum(layer, query, keys, weights, metadata, chunk, None, 0, None)
    columns = torch.arange(layer.max_kv_len, device=env.device)
    physical = starts[chunk, None].long() + columns
    reference = score_reference(torch, q_ref[chunk], k_ref[physical], weights[chunk])
    valid = columns[None, :] < lengths[chunk, None]
    env.check(row, kernel, reference[valid], candidate[valid],
              case="MXFP4 q=24 chunk=8:24 heads=12 dim=128 unaligned starts; 16-byte weights stride",
              tolerance=TOLERANCES[(row, kernel)])


@pytest.mark.kernel_role("deepseek_v4_1", "candidate_index", "fp8_fp4_sparse_mqa_logits")
def test_index_dsv4_candidate_index_fp8_fp4_sparse_mqa_logits(env, monkeypatch):
    row, kernel = "candidate_index", "fp8_fp4_sparse_mqa_logits"
    mod, layer = mx_adapter(env, monkeypatch, row, kernel)
    torch = env.torch
    query, q_ref, weights = mx_query(env, mod, 16, 111)
    keys, k_ref = fp4_operand(env, (1024, DIM), 113)
    starts = torch.arange(16, dtype=torch.int32, device=env.device) * 3 + 5
    lengths = torch.tensor([111, 255, 511, 513, 657, 785, 800, 811] * 2, dtype=torch.int32, device=env.device)
    block_size = 16
    blocks = candidate_blocks(env, lengths, block_size, 32, 114)
    metadata = SimpleNamespace(ks={"4": starts}, ke={"4": starts + lengths})
    runtime = SimpleNamespace(candidate_mqa_schedule_metadata={})
    chunk = slice(8, 16)
    candidate = mod._compute_prefill_p_sum(layer, query, keys, weights, metadata, chunk, blocks, block_size, runtime)
    local, valid = compact_columns(torch, blocks[chunk], block_size, lengths[chunk])
    physical = (starts[chunk, None] + local).clamp(0, 1023).long()
    reference = score_reference(torch, q_ref[chunk], k_ref[physical], weights[chunk])
    env.check(row, kernel, reference[valid], candidate[valid],
              case="MXFP4 q=16 chunk=8:16 candidates=32x16 unaligned starts, sparse and partial final blocks",
              tolerance=TOLERANCES[(row, kernel)])


@pytest.mark.kernel_role("deepseek_v4_1", "decode_index", "fp8_fp4_paged_sparse_mqa_logits")
def test_index_dsv4_decode_index_fp8_fp4_paged_sparse_mqa_logits(env, monkeypatch):
    row, kernel = "decode_index", "fp8_fp4_paged_sparse_mqa_logits"
    mod, layer = mx_adapter(env, monkeypatch, row, kernel)
    torch = env.torch
    query, q_ref, weights = mx_query(env, mod, 6, 121)
    (keys, scales), k_ref = fp4_operand(env, (48, PAGE, DIM), 123)
    # FP4 index pages have block-wide [packed values | UE8M0 scales] sections.
    arena = torch.empty((48, PAGE * 68), dtype=torch.uint8, device=env.device)
    arena[:, :PAGE * 64] = keys.view(torch.uint8).reshape(48, PAGE * 64)
    arena[:, PAGE * 64:] = scales.reshape(48, PAGE).view(torch.uint8)
    cache = arena.view(48, PAGE, 1, 68)
    request_ids = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int32, device=env.device)
    requests = env.randn((48,), 124).argsort().reshape(3, 16).int()
    tables = requests[request_ids.long()].contiguous()
    lengths = torch.tensor([63, 64, 511, 785, 786, 787], dtype=torch.int32, device=env.device)
    blocks = candidate_blocks(env, lengths, 16, 32, 125)
    metadata = SimpleNamespace(klen={"4": lengths}, block_tables=tables, query_indices=request_ids)
    runtime = SimpleNamespace(candidate_mqa_schedule_metadata={})
    schedule = mod._get_decode_metadata(layer, query[0].dtype, PAGE, metadata, blocks, 16, runtime)
    candidate = mod._compute_decode_p_sum(layer, query, cache, weights, metadata, schedule, blocks, 16)
    local, valid = compact_columns(torch, blocks, 16, lengths)
    safe = local.clamp_min(0)
    pages = tables.gather(1, safe // PAGE).long()
    reference = score_reference(torch, q_ref, k_ref[pages, safe % PAGE], weights)
    env.check(row, kernel, reference[valid], candidate[valid],
              case="MXFP4 batch=6 page64 nonmonotonic tables; repeated requests, 32x16 candidates, partial last blocks",
              tolerance=TOLERANCES[(row, kernel)])


def topk_adapter(env, monkeypatch, kernel):
    namespace = {"torch": env.torch, "get_enable_timer_layer": lambda _layer: (0, 0, [0]),
                 "cuda_graph_timer": SimpleNamespace(record=lambda *args, **kwargs: nullcontext())}
    if kernel == "topk+convert_kv_index":
        try:
            from deep_select.interface import topk
            import tilelang  # noqa: F401 -- required by the actual convert_kv_index factory
        except ImportError as exc:
            skip("index_topk", kernel, f"engine top-k/remap dependency is not importable ({exc})", env.label)
        ops = load_file("deepinfer/model_executor/layers/tilelang_ops/cuda/flash_mla_utils.py", "numerics_index_convert_ops")
        convert = definitions(monkeypatch, "deepinfer/model_executor/layers/tilelang_ops/flash_mla_utils.py",
                              {"convert_kv_index"}, torch=env.torch, ops=ops)
        namespace.update(topk=topk, convert_kv_index=convert.convert_kv_index)
    else:
        try:
            from superinfer.kernels.fused.topk import topk_remap  # noqa: F401 -- imported again by the MQA adapter
        except ImportError as exc:
            skip("index_topk", kernel, f"engine Triton top-k is not importable ({exc})", env.label)
    return definitions(monkeypatch, INDEX_SOURCE, {"MQA._topk_decode"}, **namespace)


def check_decode_topk(env, monkeypatch, kernel, width):
    selected = env.kernel("index_topk", candidates=False)
    mod = topk_adapter(env, monkeypatch, kernel)
    torch = env.torch
    rows, k = 4, 32
    # Integer ranks of deterministic random scores guarantee a unique selected
    # set; the unused tail is deliberately larger than every valid score.
    ranks = env.randn((rows, width), 131).argsort(-1).argsort(-1).float() - width / 2
    scores = torch.empty((rows, width + 256), dtype=torch.float32, device=env.device)[:, :width]
    scores.copy_(ranks)
    lengths = torch.tensor([0, 7, k - 1, width - 17], dtype=torch.int32, device=env.device)
    scores.masked_fill_(torch.arange(width, device=env.device)[None, :] >= lengths[:, None], 1e6)
    tables = env.randn((rows, width // PAGE), 132).argsort(-1).int() + 7
    metadata = SimpleNamespace(klen={"4": lengths}, block_tables=tables)
    layer = SimpleNamespace(
        ratio_key="4", layer_idx=0, topk_tokens=k, use_candidate_topk=False, is_candidate_topk_source=False,
        profile=SimpleNamespace(kernels=SimpleNamespace(select=lambda *args, **kwargs: kernel)),
        _get_candidate_inputs=lambda *_: (None, 0, lengths),
        _get_decode_metadata=lambda *_: None,
        _compute_decode_p_sum=lambda *_: scores,
    )
    # Only cache.shape[1] is needed after the preceding logits stage.
    cache = torch.empty((1, PAGE, 1, 1), dtype=torch.uint8, device=env.device)
    candidate = mod._topk_decode(layer, scores, None, scores, cache, metadata)
    reference = torch.full((rows, k), -1.0, dtype=torch.float32, device=env.device)
    for row, length in enumerate(lengths.tolist()):
        take = min(k, length)
        logical = scores[row, :length].topk(take).indices.sort().values
        reference[row, :take] = (tables[row, logical // PAGE] * PAGE + logical % PAGE).float()
    assert candidate.dtype == torch.int32
    env.check("index_topk", kernel, reference, candidate,
              case=f"width={width} k=32 page64 ends={lengths.tolist()} dirty tail, strided logits; profile={selected}",
              tolerance=TOLERANCES[("index_topk", kernel)])


@pytest.mark.kernel_role("deepseek_v4_1", "index_topk", "triton_topk_remap")
@pytest.mark.parametrize("width", [512, 8192], ids=["one-segment", "segment-merge"])
def test_index_dsv4_index_topk_triton_topk_remap(env, monkeypatch, width):
    check_decode_topk(env, monkeypatch, "triton_topk_remap", width)


@pytest.mark.kernel_role("deepseek_v4_1", "index_topk", "topk+convert_kv_index")
def test_index_dsv4_index_topk_topk_convert_kv_index(env, monkeypatch):
    check_decode_topk(env, monkeypatch, "topk+convert_kv_index", 512)

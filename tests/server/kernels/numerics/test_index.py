"""index, candidate_index, decode_index: the sparse indexer logits relu(q.k)*w summed over heads.

Inputs follow `MQA.forward` under the SM90 profile: FP8 query with per-(token, head) fp32 scales folded into the
weights (`non_mx_index_query`), weights row-aligned (`_align_mqa_weights`), FP8 keys with one fp32 scale per token
(`FP8_FLOAT32_SF_INDEX_KV_FORMAT` when paged). The reference uses the dequantized query and keys in fp32.

Candidate and decode cases call each mapped option's engine path directly, even when the pinned profile
selects another option. Torch and Triton cover every page/candidate case; the non-MX DeepGEMM paths use
page64 only, with candidate gather only when candidates are present, as required by `kernels.toml`.
The shared fixture's tolerances and their numerical justifications apply unchanged.
"""

from __future__ import annotations

import dataclasses
import importlib
from typing import NamedTuple

import pytest

from ._fixture import definitions, fp8_rows, no_runner, skip

pytestmark = pytest.mark.numerics

HEADS, DIM, PAGE = 32, 128, 64


def _require_triton(env, row, kernel):
    try:
        importlib.import_module("triton.language")
    except ImportError as exc:
        skip(row, kernel, f"Triton is not importable ({exc})", env.label)
    if env.capability < (8, 9):
        skip(row, kernel, f"Triton FP8 E4M3 inputs need SM89+; device is {env.label}", env.label)


def index_module(env, monkeypatch):
    return definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/index_attn.py",
                       {"_align_mqa_weights", "non_mx_index_query", "candidate_token_indices",
                        "torch_candidate_mqa_logits", "_torch_candidate_mqa_chunk", "gather_candidate_logits"},
                       torch=env.torch)


def query(env, mod, tokens: int, salt: int):
    """(fp8 q, folded aligned weights) as the engine feeds the kernel, and the fp32 (q, weights) of the reference."""
    torch = env.torch
    q = env.randn((tokens, HEADS, DIM), salt, torch.bfloat16)
    weights = env.randn((tokens, HEADS), salt + 1, scale=HEADS**-0.5)
    q8, q_sf, q_ref = fp8_rows(torch, q, DIM, power_of_two=False)
    (q_in, _), folded = mod.non_mx_index_query(q8, q_sf, weights)
    return q_in, mod._align_mqa_weights(folded), q_ref, weights


def logits(torch, q, keys, weights):
    """q [Q, H, D], keys [Q, T, D], weights [Q, H] -> [Q, T] in fp32."""
    return (torch.einsum("qhd,qtd->qht", q, keys).relu() * weights[..., None]).sum(1)


def compare_valid(env, row, kernel, reference, candidate, valid, case):
    torch = env.torch
    assert torch.isneginf(candidate[~valid]).all(), f"{row} [{kernel}]: invalid columns are not -inf"
    env.check(row, kernel, reference[valid], candidate[valid], case=case)


def test_index(env, monkeypatch):
    kernel = env.kernel("index")
    if kernel != "fp8_fp4_mqa_logits(non-MX)":
        no_runner(env, "index", kernel)
    torch = env.torch
    deep_gemm = env.require_deep_gemm("index", kernel)
    mod = index_module(env, monkeypatch)
    queries, tokens = 24, 400
    q_in, w_in, q_ref, w_ref = query(env, mod, queries, 1)
    k8, k_sf, k_ref = fp8_rows(torch, env.randn((tokens, DIM), 3, torch.bfloat16), DIM, power_of_two=True)
    # Two chunks of causal prefill against one gathered key sequence.
    ks = torch.tensor([0] * 12 + [150] * 12, dtype=torch.int32, device=env.device)
    ke = ks + torch.tensor([100 + 3 * i for i in range(12)] * 2, dtype=torch.int32, device=env.device)
    width = int((ke - ks).max())
    out = deep_gemm.fp8_fp4_mqa_logits((q_in, None), (k8, k_sf.reshape(-1).contiguous()), w_in, ks, ke, max_seqlen_k=width)
    columns = torch.arange(width, device=env.device)
    gather = (ks[:, None] + columns[None, :]).clamp(max=tokens - 1).long()
    reference = logits(torch, q_ref, k_ref[gather], w_ref)
    valid = columns[None, :] < (ke - ks)[:, None]
    env.check("index", kernel, reference[valid], out[:, :width][valid].float(),
              case=f"q={queries} kv={tokens} heads={HEADS} dim={DIM} two causal chunks")


def candidates(env, rows: int, count: int, blocks: int, salt: int):
    """Sequence-local candidate block ids per row, with -1 padding at the tail."""
    torch = env.torch
    g = env.gen(salt)
    out = torch.stack([torch.randperm(blocks, generator=g)[:count] for _ in range(rows)]).int()
    out[:, -2:] = -1
    return out.to(env.device)


def candidate_reference(torch, q_ref, w_ref, keys_of_row, blocks, block_size, lengths):
    """Compact candidate columns: block i of a row covers tokens blocks[i]*block_size + [0, block_size)."""
    local = (blocks.long()[..., None] * block_size + torch.arange(block_size, device=blocks.device)).flatten(1)
    valid = (local >= 0) & (local < lengths[:, None])
    keys = torch.stack([keys_of_row(i)[local[i].clamp(0, keys_of_row(i).shape[0] - 1)] for i in range(local.shape[0])])
    return logits(torch, q_ref, keys, w_ref), valid


@pytest.mark.parametrize("kernel", [
    pytest.param(kernel, id=kernel, marks=pytest.mark.kernel_role("deepseek_v4_1", "candidate_index", kernel))
    for kernel in ("torch_candidate_mqa_logits", "triton_candidate_mqa_logits")
])
def test_candidate_index(env, monkeypatch, kernel):
    if kernel == "triton_candidate_mqa_logits":
        _require_triton(env, "candidate_index", kernel)
    torch = env.torch
    mod = index_module(env, monkeypatch)
    queries, tokens, block = 20, 512, 16
    q_in, w_in, q_ref, w_ref = query(env, mod, queries, 11)
    k8, k_sf, k_ref = fp8_rows(torch, env.randn((tokens, DIM), 13, torch.bfloat16), DIM, power_of_two=True)
    # Unaligned starts into the gathered key sequence, as prefill chunks produce.
    ks = torch.tensor([5 * i for i in range(queries)], dtype=torch.int32, device=env.device)
    ke = ks + torch.tensor([200 + 7 * i for i in range(queries)], dtype=torch.int32, device=env.device)
    blocks = candidates(env, queries, 10, 16, 14)
    if kernel == "triton_candidate_mqa_logits":
        from superinfer.kernels.indexer.triton_mqa import triton_candidate_mqa_logits as candidate_logits
    else:
        candidate_logits = mod.torch_candidate_mqa_logits
    out = candidate_logits(q_in, (k8, k_sf.reshape(-1)), w_in, blocks, block, ks, ke)
    reference, valid = candidate_reference(torch, q_ref, w_ref, lambda i: k_ref[int(ks[i]):], blocks, block, ke - ks)
    compare_valid(env, "candidate_index", kernel, reference, out, valid,
                  case=f"q={queries} kv={tokens} candidates=10x{block} unaligned starts")


def paged_index_cache(env, monkeypatch, blocks: int, page: int, salt: int):
    """An FP8_FLOAT32_SF_INDEX_KV_FORMAT paged cache: [blocks, page, 1, DIM + 4] bytes, data then scales per
    block; returns the cache, the engine's typed views of it (`split_kv_cache`), and the fp32 keys per page."""
    torch = env.torch
    cache_common = definitions(monkeypatch, "deepinfer/model_executor/layers/tilelang_ops/cache_common.py",
                               {"KVCacheFormat", "KVCacheTensors", "FP8_FLOAT32_SF_INDEX_KV_FORMAT", "split_kv_cache"},
                               dataclass=dataclasses.dataclass, NamedTuple=NamedTuple, torch=torch, cast=lambda _t, x: x)
    k8, k_sf, k_ref = fp8_rows(torch, env.randn((blocks, page, DIM), salt, torch.bfloat16), DIM, power_of_two=True)
    arena = torch.empty((blocks, page * (DIM + 4)), dtype=torch.uint8, device=env.device)
    arena[:, :page * DIM] = k8.view(torch.uint8).reshape(blocks, page * DIM)
    arena[:, page * DIM:] = k_sf.reshape(blocks, page).contiguous().view(torch.uint8)
    cache = arena.view(blocks, page, 1, DIM + 4)
    _, views = cache_common.split_kv_cache(cache, cache_common.FP8_FLOAT32_SF_INDEX_KV_FORMAT)
    return cache, views, k_ref


DECODE_CASES = [(PAGE, False), (PAGE, True), (32, False), (128, True)]


@pytest.mark.parametrize(("kernel", "page", "with_candidates"), [
    pytest.param(kernel, page, with_candidates,
                 id=f"{kernel}-page{page}" + ("-candidates" if with_candidates else ""),
                 marks=pytest.mark.kernel_role("deepseek_v4_1", "decode_index", kernel))
    for kernel, cases in (
        ("torch_candidate_mqa_logits", DECODE_CASES),
        ("triton_paged_mqa_logits", DECODE_CASES),
        ("fp8_fp4_paged_mqa_logits", [(PAGE, False)]),
        ("fp8_paged_mqa_logits+candidate_gather", [(PAGE, True)]),
    )
    for page, with_candidates in cases
])
def test_decode_index(env, monkeypatch, kernel, page, with_candidates):
    if kernel == "triton_paged_mqa_logits":
        _require_triton(env, "decode_index", kernel)
    elif kernel in ("fp8_fp4_paged_mqa_logits", "fp8_paged_mqa_logits+candidate_gather"):
        deep_gemm = env.require_deep_gemm("decode_index", kernel)
    torch = env.torch
    mod = index_module(env, monkeypatch)
    batch, table_width, pool = 6, 5, 40
    q_in, w_in, q_ref, w_ref = query(env, mod, batch, 21)
    cache, views, k_ref = paged_index_cache(env, monkeypatch, pool, page, 23)
    g = env.gen(24)
    table = torch.randperm(pool, generator=g)[:batch * table_width].reshape(batch, table_width).int().to(env.device)
    lengths = torch.tensor([table_width * page - 9 * i - 1 for i in range(batch)], dtype=torch.int32, device=env.device)

    def keys_of_row(i):
        return k_ref[table[i].long()].reshape(table_width * page, DIM)

    case = f"batch={batch} page={page} lengths={lengths.tolist()}"
    if kernel == "fp8_fp4_paged_mqa_logits":
        schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths.unsqueeze(1), page, deep_gemm.get_num_sms())
        width = table_width * page
        out = deep_gemm.fp8_fp4_paged_mqa_logits((q_in.unsqueeze(1), None), cache, w_in, lengths.unsqueeze(1), table,
                                                 schedule, width)
        reference = logits(torch, q_ref, torch.stack([keys_of_row(i) for i in range(batch)]), w_ref)
        valid = torch.arange(width, device=env.device)[None, :] < lengths[:, None]
        env.check("decode_index", kernel, reference[valid], out[:, :width][valid].float(), case=case)
        return
    if with_candidates:
        block, blocks = 16, candidates(env, batch, 12, table_width * page // 16, 25)
        case += f" candidates=12x{block}"
    else:
        block, blocks = page, torch.arange(table_width, dtype=torch.int32, device=env.device)[None, :].expand(batch, -1)
    if kernel == "fp8_paged_mqa_logits+candidate_gather":
        schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths.unsqueeze(1), page, deep_gemm.get_num_sms())
        dense = deep_gemm.fp8_fp4_paged_mqa_logits((q_in.unsqueeze(1), None), cache, w_in, lengths.unsqueeze(1), table,
                                                   schedule, table_width * page)
        out = mod.gather_candidate_logits(dense, blocks, block, lengths)
    else:
        # The torch fallback or the Triton kernel, called as `MQA._compute_decode_p_sum` calls them.
        if kernel == "triton_paged_mqa_logits":
            from superinfer.kernels.indexer.paged_decode import triton_paged_mqa_logits as paged_logits
        else:
            paged_logits = mod.torch_candidate_mqa_logits
        out = paged_logits(q_in, (views.quantized_data, views.sf_data), w_in, blocks, block,
                           torch.zeros_like(lengths), lengths, block_table=table)
    reference, valid = candidate_reference(torch, q_ref, w_ref, keys_of_row, blocks, block, lengths)
    compare_valid(env, "decode_index", kernel, reference, out, valid, case=case)

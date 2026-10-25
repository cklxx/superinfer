# Copied from sgl-project/sglang@c00e7e12b64b587da336c4350b1d2484c7dffcd6 (Apache-2.0) and adapted; see NOTICE
"""SGLang's SM90 V4.1 paged decode index logits (`_fp4_index_logits_paged_kernel`), adapted to `decode_index`.

Upstream is the scorer SGLang runs for DeepSeek V4.1 decode on SM90 (`v41_indexer/scoring.py:decode_scores`,
`paged = get_platform().is_sm90`): BF16 queries `[B, H, 128]`, a FP4 index-K pool (64 packed e2m1 bytes plus
four ue8m0 exponents per slot), a per-request slot table, an optional candidate mask; one program per row and
a grid-stride loop of 64-position tiles over `min(cdiv(L, 64), cdiv(4 * SMs, B))` workers, BF16 MMA
`q[H, D] @ k[D, L]`, with the torch reference's BF16 rounding points.

Adapted here to the `torch_candidate_mqa_logits` contract (deepinfer/.../index_attn.py, decode branch):
- the FP4 decode in `_fp4_index_logits_tile` is replaced by the engine's FP8 E4M3 data view and FP32 per-token
  scale view; the BF16 rounding points are dropped, because the engine's reference is FP32 throughout;
- the slot of column `c` is the page `block_table[t, local // page]` of the sequence-local token
  `local = blocks[t, c // CAND_BLOCK] * CAND_BLOCK + c % CAND_BLOCK` (upstream: `req_table[req, c * RATIO] // RATIO`),
  so the compact candidate columns replace upstream's dense candidate mask;
- every column up to the 256-aligned row stride is written (`-inf` when invalid; upstream leaves columns past
  `lens` uninitialized), so a call is one launch; tiles with no valid column skip the loads and the MMA;
- per-row `starts`/`ends` replace `lens`; heads are padded to 16 for tl.dot; FP8 Q is upcast to BF16 exactly.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

INDEX_HEAD_DIM = 128
ROW_ALIGN = 256  # FP32 columns per 1024 B, the row alignment the decode top-k expects
BLOCK_L = 64


@triton.jit
def _fp8_index_logits_tile(
    q_ptr,
    w_ptr,
    kv_ptr,
    sf_ptr,
    b,
    page,
    off,
    valid,
    stride_kp,
    stride_ks,
    stride_sp,
    stride_ss,
    stride_qb,
    stride_qh,
    stride_wb,
    NUM_HEADS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    head_ok = offs_h < NUM_HEADS
    # K payload: [BLOCK_L, D] fp8, upcast exactly to bf16
    k = tl.load(
        kv_ptr + (page * stride_kp + off * stride_ks)[:, None] + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    scale = tl.load(sf_ptr + page * stride_sp + off * stride_ss, mask=valid, other=0.0)

    # queries: [H, D] bf16
    q = tl.load(
        q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + offs_d[None, :],
        mask=head_ok[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    acc = tl.dot(q, tl.trans(k))  # [H, BLOCK_L] fp32
    s = tl.maximum(acc * scale[None, :], 0.0)
    w = tl.load(w_ptr + b * stride_wb + offs_h, mask=head_ok, other=0.0).to(tl.float32)
    s = s * w[:, None]
    logit = tl.sum(s, axis=0)
    logit = tl.where(valid, logit, float("-inf"))
    return logit


@triton.jit
def _fp8_index_logits_paged_kernel(
    q_ptr,
    w_ptr,
    kv_ptr,
    sf_ptr,
    blocks_ptr,
    table_ptr,
    starts_ptr,
    ends_ptr,
    out_ptr,
    width,
    out_cols,
    stride_kp,
    stride_ks,
    stride_sp,
    stride_ss,
    blocks_stride,
    table_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    NUM_HEADS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CAND_BLOCK: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    n_vis = tl.load(ends_ptr + b) - tl.load(starts_ptr + b)
    for tile in range(tl.program_id(1), tl.cdiv(out_cols, BLOCK_L), tl.num_programs(1)):
        offs_l = tile * BLOCK_L + tl.arange(0, BLOCK_L)
        in_width = offs_l < width
        cand = tl.load(blocks_ptr + b * blocks_stride + offs_l // CAND_BLOCK, mask=in_width, other=-1)
        local = cand * CAND_BLOCK + offs_l % CAND_BLOCK
        valid = in_width & (cand >= 0) & (local < n_vis)
        local = tl.where(valid, local, 0)
        page = tl.load(table_ptr + b * table_stride + local // PAGE_SIZE, mask=valid, other=0).to(tl.int64)
        logit = tl.full([BLOCK_L], float("-inf"), tl.float32)
        if tl.max(valid.to(tl.int32), axis=0) > 0:
            logit = _fp8_index_logits_tile(
                q_ptr,
                w_ptr,
                kv_ptr,
                sf_ptr,
                b,
                page,
                local % PAGE_SIZE,
                valid,
                stride_kp,
                stride_ks,
                stride_sp,
                stride_ss,
                stride_qb,
                stride_qh,
                stride_wb,
                NUM_HEADS,
                H,
                D,
            )
        tl.store(out_ptr + b * out_stride + offs_l, logit, mask=offs_l < out_cols)


def fp8_index_logits_paged(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    starts: torch.Tensor,
    ends: torch.Tensor,
    block_table: torch.Tensor,
) -> torch.Tensor:
    """Score the candidate columns of each row directly from the paged FP8 index cache.

    The output has the 256-aligned row stride of the decode top-k; every column is initialized,
    -inf where the column has no visible token.
    """
    cache, sf = kv
    assert q.shape[-1] == INDEX_HEAD_DIM
    batch, heads, _ = q.shape
    width = blocks.shape[1] * block_size
    out_cols = (width + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
    out = torch.empty((batch, out_cols), dtype=torch.float32, device=q.device)
    if not batch or not out_cols:
        return out[:, :width]
    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    workers = min(triton.cdiv(out_cols, BLOCK_L), triton.cdiv(num_sms * 4, batch))
    _fp8_index_logits_paged_kernel[(batch, workers)](
        q,
        weights,
        cache,
        sf,
        blocks,
        block_table,
        starts,
        ends,
        out,
        width,
        out_cols,
        cache.stride(0),
        cache.stride(1),
        sf.stride(0),
        sf.stride(1),
        blocks.stride(0),
        block_table.stride(0),
        out.stride(0),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        NUM_HEADS=heads,
        H=max(16, triton.next_power_of_2(heads)),
        D=INDEX_HEAD_DIM,
        PAGE_SIZE=cache.shape[1],
        CAND_BLOCK=block_size,
        BLOCK_L=BLOCK_L,
        num_warps=4,
    )
    return out[:, :width]

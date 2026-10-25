# Copied from vllm-project/vllm@6f51433838b858a9cd0478b2ffee4d2c610a1712 (Apache-2.0) and adapted; see NOTICE
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's portable Triton paged FP8 MQA logits (`_fp8_paged_mqa_logits_decode_kernel`), adapted to `decode_index`.

Upstream scores every position of a row's paged context: FP8 Q `[B, NEXT_N, H, D]`, a block-flat FP8 cache
(`block_size * D` values, then `block_size` FP32 scales per page), FP32 weights, a page table, and writes the
dense logits; tiles are page-aligned (`BLOCK_KV | block_size`) and each row's tiles are split over `N_SPLITS`
programs. Upstream is in the ROCm file but is plain Triton with no AMD intrinsic.

Adapted here to the `torch_candidate_mqa_logits` contract (deepinfer/.../index_attn.py, decode branch):
- column `c` scores sequence-local token `blocks[t, c // CAND_BLOCK] * CAND_BLOCK + c % CAND_BLOCK`, so one kernel
  serves dense rows (`blocks = arange`, `CAND_BLOCK = page_size`) and compact candidate columns;
- the cache arrives as the engine's two strided views (data `[pages, page, 128]`, scales `[pages, page, 1]`);
- every column up to the 256-aligned row stride is written (`-inf` when invalid), so a call is one launch;
- rows are flat (`NEXT_N = 1`) with per-row `starts`/`ends`; Q may be BF16 (BF16 MMA) and heads are padded to 16;
- when a tile spans more than one page or candidate block, the page is looked up per column, and tiles with no
  valid column skip the loads and the MMA.
"""

import torch
import triton
import triton.language as tl

ROW_ALIGN = 256  # FP32 columns per 1024 B, the row alignment the decode top-k expects
BLOCK_KV = 64


@triton.jit
def _fp8_paged_mqa_logits_decode_kernel(
    q_ptr,  # fp8/bf16 [T, H, D]
    kv_val_ptr,  # fp8 [num_pages, page_size, D] view
    kv_scale_ptr,  # fp32 [num_pages, page_size, 1] view
    weights_ptr,  # fp32 [T, H]
    blocks_ptr,  # int32 [T, num_cand_blocks], -1 padded
    block_tables_ptr,  # int32 [T, max_blocks]
    starts_ptr,  # int32 [T]
    ends_ptr,  # int32 [T]
    logits_ptr,  # fp32 [T, out_cols]
    stride_q_t,
    stride_q_h,
    stride_w_row,
    stride_kv_page,
    stride_kv_slot,
    stride_sc_page,
    stride_sc_slot,
    stride_blocks,
    stride_bt_b,
    stride_logits_row,
    width,  # num_cand_blocks * CAND_BLOCK scored columns
    out_cols,  # width rounded up to ROW_ALIGN; columns >= width are -inf
    NUM_HEADS: tl.constexpr,
    HEADS: tl.constexpr,  # NUM_HEADS padded to a power of two >= 16 for tl.dot
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # paged-cache page size
    CAND_BLOCK: tl.constexpr,  # positions per candidate block (page size for dense rows)
    BLOCK_KV: tl.constexpr,  # columns per tile
    N_SPLITS: tl.constexpr,  # KV-tile parallelism factor (grid dim 1)
    FP8_MMA: tl.constexpr,
):
    # Grid (T, N_SPLITS): disjoint column tiles per program, no host sync.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    seq_len = tl.load(ends_ptr + row) - tl.load(starts_ptr + row)

    h = tl.arange(0, HEADS)
    d = tl.arange(0, HEAD_SIZE)
    head_ok = h < NUM_HEADS
    # keep q/kv fp8 -> fp8 MMA (f32 accum), not the slow f32 path
    q = tl.load(q_ptr + row * stride_q_t + h[:, None] * stride_q_h + d[None, :], mask=head_ok[:, None], other=0.0)
    if not FP8_MMA:
        q = q.to(tl.bfloat16)
    w = tl.load(weights_ptr + row * stride_w_row + h, mask=head_ok, other=0.0).to(tl.float32)  # [H]

    kv_col = tl.arange(0, BLOCK_KV)
    for kv_start in tl.range(split * BLOCK_KV, out_cols, N_SPLITS * BLOCK_KV):
        col = kv_start + kv_col
        if CAND_BLOCK % BLOCK_KV == 0 and BLOCK_SIZE % BLOCK_KV == 0:
            # Upstream's case: the tile is one candidate block slice inside one page, one table lookup.
            cand = tl.load(blocks_ptr + row * stride_blocks + kv_start // CAND_BLOCK, mask=kv_start < width, other=-1)
            pos0 = cand * CAND_BLOCK + kv_start % CAND_BLOCK
            tile_ok = (cand >= 0) & (pos0 < seq_len)
            pos = pos0 + kv_col
            mask_pos = tile_ok & (pos < seq_len)
            logical_blk = tl.where(tile_ok, pos0 // BLOCK_SIZE, 0)
            page = tl.load(block_tables_ptr + row * stride_bt_b + logical_blk, mask=tile_ok, other=0).to(tl.int64)
            pos_in_blk = pos - logical_blk * BLOCK_SIZE  # [BLOCK_KV] == pos % BLOCK_SIZE
        else:
            in_width = col < width
            cand = tl.load(blocks_ptr + row * stride_blocks + col // CAND_BLOCK, mask=in_width, other=-1)
            pos = cand * CAND_BLOCK + col % CAND_BLOCK
            mask_pos = in_width & (cand >= 0) & (pos < seq_len)
            tile_ok = tl.max(mask_pos.to(tl.int32), axis=0) > 0
            logical_blk = tl.where(mask_pos, pos // BLOCK_SIZE, 0)
            page = tl.load(block_tables_ptr + row * stride_bt_b + logical_blk, mask=mask_pos, other=0).to(tl.int64)
            pos_in_blk = pos - logical_blk * BLOCK_SIZE

        s = tl.full([BLOCK_KV], float("-inf"), tl.float32)
        if tile_ok:
            kv = tl.load(
                kv_val_ptr + (page * stride_kv_page + pos_in_blk * stride_kv_slot)[:, None] + d[None, :],
                mask=mask_pos[:, None],
                other=0.0,
            )  # [BLOCK_KV, D] fp8
            sc = tl.load(
                kv_scale_ptr + page * stride_sc_page + pos_in_blk * stride_sc_slot,
                mask=mask_pos,
                other=0.0,
            )  # [BLOCK_KV]
            if not FP8_MMA:
                kv = kv.to(tl.bfloat16)
            # fp8 upcasts exactly; the scale is positive, so it commutes with the relu.
            dots = tl.dot(kv, tl.trans(q))  # [BLOCK_KV, H]
            dots = tl.maximum(dots, 0.0)
            dots = dots * w[None, :]
            s = tl.sum(dots, axis=1)  # [BLOCK_KV]
            s = s * sc
            s = tl.where(mask_pos, s, float("-inf"))
        tl.store(logits_ptr + row * stride_logits_row + col, s, mask=col < out_cols)


def fp8_paged_mqa_logits_triton(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    starts: torch.Tensor,
    ends: torch.Tensor,
    block_table: torch.Tensor,
    *,
    fp8_mma: bool = True,
) -> torch.Tensor:
    """Triton paged MQA-logits for decode; one launch, no host sync, so it is safe to capture under a CUDA graph."""
    cache, scale = kv
    rows, num_heads, head_size = q.shape
    page_size = cache.shape[1]

    width = blocks.shape[1] * block_size
    out_cols = (width + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
    out_logits = torch.empty((rows, out_cols), dtype=torch.float32, device=q.device)
    if rows == 0 or out_cols == 0:
        return out_logits[:, :width]

    # Memory-bound over the KV range: split each row's keys across programs so
    # few-row / long-context launches still fill the GPU. Cap splits at the
    # device SM count. All terms are static at launch, so the grid stays CUDA-graph-safe.
    tiles_cap = (out_cols + BLOCK_KV - 1) // BLOCK_KV
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    N_SPLITS = max(1, min(sms, tiles_cap, 1024 // rows))
    _fp8_paged_mqa_logits_decode_kernel[(rows, N_SPLITS)](
        q,
        cache,
        scale,
        weights,
        blocks,
        block_table,
        starts,
        ends,
        out_logits,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        cache.stride(0),
        cache.stride(1),
        scale.stride(0),
        scale.stride(1),
        blocks.stride(0),
        block_table.stride(0),
        out_logits.stride(0),
        width,
        out_cols,
        NUM_HEADS=num_heads,
        HEADS=max(16, triton.next_power_of_2(num_heads)),
        HEAD_SIZE=head_size,
        BLOCK_SIZE=page_size,
        CAND_BLOCK=block_size,
        BLOCK_KV=BLOCK_KV,
        N_SPLITS=N_SPLITS,
        FP8_MMA=fp8_mma and q.dtype == torch.float8_e4m3fn,
        num_warps=4,
        num_stages=2,
    )
    return out_logits[:, :width]

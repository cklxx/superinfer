# Copied from vllm-project/vllm@6f51433838b858a9cd0478b2ffee4d2c610a1712 (Apache-2.0) and adapted; see NOTICE
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's Triton FP8 MQA-logits kernel, adapted to the `candidate_index` role (DeepSeek V4.1).

Upstream: `_fp8_paged_mqa_logits_decode_kernel` and `rocm_fp8_paged_mqa_logits_triton`
(`vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` L542-692, `_decode_cu_count` L3703). Upstream
scores every position `[0, seq_len)` of a block-flat paged cache; here a program scores the
compact candidate columns of `torch_candidate_mqa_logits`
(deepinfer/model_executor/models/v4_modules/index_attn.py):

    column c * B + j  ->  sequence-local token t = blocks[q, c] * B + j,
    valid iff 0 <= t < ends[q] - starts[q], key row starts[q] + t of the gathered sequence
    (or page block_table[q, t // page_size], row t % page_size), -inf elsewhere,

rows padded to a 256-column stride and returned as the `[:, :width]` view. Lines changed from
upstream carry an `adapted:` comment; the rest (grid, split heuristic, dot orientation, ReLU,
head-weighted sum, key scale after the sum) is upstream's.

Imports without torch or Triton; `triton_candidate_mqa_logits` is defined only when Triton imports.
"""

from __future__ import annotations

import functools
from typing import Any

try:  # adapted: vllm.triton_utils -> plain triton, optional so the CPU venv still imports
    import triton
    import triton.language as tl
except ImportError:
    triton = None

Tensor = Any  # torch.Tensor; torch is imported inside the functions
STRIDE_ALIGN = 256  # adapted: output rows padded like the torch fallback and DeepGEMM

if triton is not None:

    @triton.jit
    def _fp8_candidate_mqa_logits_kernel(
        q_ptr,  # adapted: fp8 or bf16 [T, H, D] (upstream fp8 [B, NEXT_N, H, D])
        kv_val_ptr,  # adapted: fp8 keys, [N, D] flat or [pages, page_size, D] paged
        kv_scale_ptr,  # adapted: fp32 per-token scales, [N] or [pages, page_size]
        weights_ptr,  # fp32 [T, H]
        blocks_ptr,  # adapted: int32 [T, C] sequence-local candidate block ids, -1 padded
        starts_ptr,  # adapted: int32 [T]; ctx_lens is ends - starts
        ends_ptr,  # adapted: int32 [T]
        block_tables_ptr,  # int32 [T, max_blocks] (paged only)
        logits_ptr,  # fp32 [T, padded]
        stride_q_t,
        stride_q_h,
        stride_w_row,
        stride_kv_page,  # adapted: separate key/scale strides instead of the fused block-flat layout
        stride_kv_row,
        stride_sc_page,
        stride_sc_row,
        stride_cand_row,
        stride_bt_b,
        stride_logits_row,
        width,  # adapted: C * B valid-or-not columns; upstream max_model_len
        padded,  # adapted: width rounded up to STRIDE_ALIGN, the columns this launch writes
        NUM_HEADS: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        CAND_BLOCK: tl.constexpr,  # adapted: candidate block size B
        PAGE_SIZE: tl.constexpr,  # paged-cache page size (upstream BLOCK_SIZE)
        PAGED: tl.constexpr,  # adapted: block table present
        UPCAST: tl.constexpr,  # adapted: 0 fp8 dot, 1 fp8 -> fp16 dot, 2 bf16 dot
        BLOCK_KV: tl.constexpr,  # columns per tile
        N_SPLITS: tl.constexpr,  # KV-tile parallelism factor (grid dim 1)
    ):
        # Grid (T, N_SPLITS): disjoint column tiles per program, no host sync.
        row = tl.program_id(0).to(tl.int64)
        split = tl.program_id(1)
        start = tl.load(starts_ptr + row)  # adapted: per-row key window [start, end)
        seq_len = tl.load(ends_ptr + row) - start

        h = tl.arange(0, NUM_HEADS)
        d = tl.arange(0, HEAD_SIZE)
        q = tl.load(q_ptr + row * stride_q_t + h[:, None] * stride_q_h + d[None, :])
        if UPCAST == 1:  # adapted: FP8 -> FP16 is exact, and FP16 MMA accumulates in full FP32 on SM89/SM90
            q = q.to(tl.float16)
        w = tl.load(weights_ptr + row * stride_w_row + h).to(tl.float32)  # [H]

        kv_col = tl.arange(0, BLOCK_KV)
        for kv_start in tl.range(split * BLOCK_KV, padded, N_SPLITS * BLOCK_KV):
            col = kv_start + kv_col
            # adapted: compact column -> sequence-local token through the candidate block id
            in_width = col < width
            block = tl.load(blocks_ptr + row * stride_cand_row + col // CAND_BLOCK, mask=in_width, other=-1)
            pos = block * CAND_BLOCK + col % CAND_BLOCK
            mask_pos = in_width & (pos >= 0) & (pos < seq_len)
            if PAGED:  # adapted: candidate columns cross pages, so the page lookup is per column
                page = tl.load(block_tables_ptr + row * stride_bt_b + pos // PAGE_SIZE, mask=mask_pos, other=0).to(tl.int64)
                pos_in_blk = (pos % PAGE_SIZE).to(tl.int64)
            else:
                page = tl.zeros_like(pos).to(tl.int64)
                pos_in_blk = (start + pos).to(tl.int64)

            kv = tl.load(
                kv_val_ptr + (page * stride_kv_page + pos_in_blk * stride_kv_row)[:, None] + d[None, :],
                mask=mask_pos[:, None],
                other=0.0,
            )  # [BLOCK_KV, D] fp8
            sc = tl.load(
                kv_scale_ptr + page * stride_sc_page + pos_in_blk * stride_sc_row,
                mask=mask_pos,
                other=0.0,
            )  # [BLOCK_KV]
            if UPCAST == 1:
                kv = kv.to(tl.float16)
            elif UPCAST == 2:  # adapted: BF16 Q
                kv = kv.to(tl.bfloat16)

            s = tl.dot(kv, tl.trans(q))  # [BLOCK_KV, H]
            s = tl.maximum(s, 0.0)
            s = s * w[None, :]
            s = tl.sum(s, axis=1)  # [BLOCK_KV]
            s = s * sc  # the scale commutes with ReLU because it is non-negative
            s = tl.where(mask_pos, s, float("-inf"))  # adapted: invalid columns are -inf, not left unwritten
            tl.store(logits_ptr + row * stride_logits_row + col, s, mask=col < padded)

    @functools.cache
    def _decode_cu_count(device: int) -> int:
        import torch

        return torch.cuda.get_device_properties(device).multi_processor_count  # adapted: the current device, not 0

    def triton_candidate_mqa_logits(
        q: Tensor,
        kv: tuple[Tensor, Tensor],
        weights: Tensor,
        blocks: Tensor,
        block_size: int,
        starts: Tensor,
        ends: Tensor,
        *,
        block_table: Tensor | None = None,
        fp8_mma: bool = False,
    ) -> Tensor:
        """`torch_candidate_mqa_logits`, one Triton launch: q [T, H, 128] FP8 or BF16, kv = (FP8 keys,
        FP32 per-token scales), weights [T, H] (row stride free), blocks [T, C] sequence-local ids.

        FP8 operands are upcast to FP16 for the dot by default; `fp8_mma=True` keeps upstream's FP8 x
        FP8 dot, which accumulates at reduced precision on SM89/SM90. BF16 Q runs a BF16 dot."""
        import torch

        keys, sf = kv
        rows, num_heads, head_size = q.shape
        assert q.dtype in (torch.float8_e4m3fn, torch.bfloat16), q.dtype
        assert keys.dtype == torch.float8_e4m3fn and keys.shape[-1] == head_size and keys.stride(-1) == 1, (keys.dtype, keys.shape)
        assert num_heads >= 16 and num_heads & (num_heads - 1) == 0 and q.stride(-1) == 1, q.shape
        assert weights.shape == (rows, num_heads) and weights.stride(-1) == 1, (weights.shape, weights.stride())
        blocks = blocks if blocks.stride(-1) == 1 else blocks.contiguous()
        width = blocks.shape[1] * block_size
        padded = triton.cdiv(width, STRIDE_ALIGN) * STRIDE_ALIGN
        out_logits = torch.empty((rows, padded), dtype=torch.float32, device=q.device)
        if rows == 0 or padded == 0:
            return out_logits[:, :width]
        if block_table is None:
            keys = keys.reshape(-1, head_size)
            sf = sf.reshape(-1)
            page_size, kv_strides, sc_strides, table, table_stride = 1, (0, keys.stride(0)), (0, sf.stride(0)), blocks, 0
        else:
            page_size = keys.shape[1]
            assert keys.ndim == 3 and sf.shape[:2] == keys.shape[:2], (keys.shape, sf.shape)
            assert block_table.stride(-1) == 1, block_table.stride()
            kv_strides, sc_strides = (keys.stride(0), keys.stride(1)), (sf.stride(0), sf.stride(1))
            table, table_stride = block_table, block_table.stride(0)

        BLOCK_KV = 64
        # Memory-bound over the column range: split each row's columns across programs so few-row
        # launches still fill the GPU, capped at the SM count (upstream heuristic).
        tiles_cap = triton.cdiv(padded, BLOCK_KV)
        N_SPLITS = max(1, min(max(1, _decode_cu_count(q.device.index or 0)), tiles_cap, 1024 // rows))
        _fp8_candidate_mqa_logits_kernel[(rows, N_SPLITS)](
            q,
            keys,
            sf,
            weights,
            blocks,
            starts,
            ends,
            table,
            out_logits,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            *kv_strides,
            *sc_strides,
            blocks.stride(0),
            table_stride,
            out_logits.stride(0),
            width,
            padded,
            NUM_HEADS=num_heads,
            HEAD_SIZE=head_size,
            CAND_BLOCK=block_size,
            PAGE_SIZE=page_size,
            PAGED=block_table is not None,
            UPCAST=2 if q.dtype == torch.bfloat16 else int(not fp8_mma),
            BLOCK_KV=BLOCK_KV,
            N_SPLITS=N_SPLITS,
            num_warps=4,
            num_stages=2,
        )
        return out_logits[:, :width]

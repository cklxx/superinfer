"""Hand-written Triton candidate MQA logits: a test and microbench reference, never the shipped path.

The shipped `candidate_index` kernel is the vLLM adaptation re-exported by `triton_mqa`; this one
stays as the second opinion it is checked and timed against (`handwritten_candidate_mqa_logits`).

Same call and same output as `torch_candidate_mqa_logits` (deepinfer/model_executor/models/
v4_modules/index_attn.py): compact columns `c * block_size + j` for candidate block `blocks[q, c]`,
sequence-local token `t = blocks[q, c] * block_size + j`, valid iff `0 <= t < ends[q] - starts[q]`,
key row `starts[q] + t` of the gathered sequence (or page `block_table[q, t // page_size]` when a
block table is given), -inf elsewhere, rows padded to a 256-column stride and returned as the
`[:, :width]` view.

One program owns one query row and `TILES` consecutive tiles of `BLOCK_T` columns. It loads the
query's `[H, 128]` tile and head weights once, then per tile gathers `BLOCK_T` key rows (128 FP8
bytes each, contiguous within a candidate block) and their FP32 scales, runs one `[H, 128] x
[128, BLOCK_T]` dot (FP16 operands, exact upcasts of FP8; BF16 for BF16 Q; FP8 MMA on request) into FP32, applies the key scale,
ReLU and the head-weighted sum, and stores one FP32 logit per column.

Imports without torch or Triton; `handwritten_candidate_mqa_logits` is defined only when Triton imports.
"""

from __future__ import annotations

import functools
from typing import Any

try:  # torch is imported inside the functions: superinfer keeps heavy imports out of module bodies
    import triton
    import triton.language as tl
except ImportError:  # the shared CPU venv: the build capability `triton_indexer` stays absent
    triton = None

Tensor = Any  # torch.Tensor; torch is imported inside the functions
STRIDE_ALIGN = 256  # column stride of the output rows, as the torch fallback and DeepGEMM pad them

if triton is not None:

    @triton.jit
    def _candidate_mqa_logits_kernel(
        q_ptr, w_ptr, k_ptr, sf_ptr, blocks_ptr, starts_ptr, ends_ptr, table_ptr, out_ptr,
        width, padded,
        stride_qt, stride_qh, stride_wt, stride_kp, stride_kr, stride_sp, stride_sr,
        stride_bt, stride_tt, stride_ot,
        H: tl.constexpr, D: tl.constexpr, BLOCK_SIZE: tl.constexpr, PAGE_SIZE: tl.constexpr,
        PAGED: tl.constexpr, UPCAST: tl.constexpr, BLOCK_T: tl.constexpr, TILES: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        first = tl.program_id(1) * TILES * BLOCK_T
        heads = tl.arange(0, H)
        dims = tl.arange(0, D)
        q = tl.load(q_ptr + row * stride_qt + heads[:, None] * stride_qh + dims[None, :])
        if UPCAST == 1:  # FP8 Q: FP8 -> FP16 is exact and a single cvt on SM89/SM90
            q = q.to(tl.float16)
        qt = tl.trans(q)  # [D, H]: the dot's B operand, loaded once
        w = tl.load(w_ptr + row * stride_wt + heads).to(tl.float32)
        start = tl.load(starts_ptr + row)
        length = tl.load(ends_ptr + row) - start
        for i in range(TILES):
            col = first + i * BLOCK_T + tl.arange(0, BLOCK_T)
            in_width = col < width
            block = tl.load(blocks_ptr + row * stride_bt + col // BLOCK_SIZE, mask=in_width, other=-1)
            t = block * BLOCK_SIZE + col % BLOCK_SIZE
            valid = in_width & (t >= 0) & (t < length)
            if PAGED:
                page = tl.load(table_ptr + row * stride_tt + t // PAGE_SIZE, mask=valid, other=0).to(tl.int64)
                key = t % PAGE_SIZE
            else:
                page = tl.zeros_like(t).to(tl.int64)
                key = start + t
            key = key.to(tl.int64)
            k = tl.load(k_ptr + (page * stride_kp + key * stride_kr)[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
            sf = tl.load(sf_ptr + page * stride_sp + key * stride_sr, mask=valid, other=0.0)
            if UPCAST == 1:
                k = k.to(tl.float16)
            elif UPCAST == 2:  # BF16 Q
                k = k.to(tl.bfloat16)
            scores = tl.dot(k, qt)  # [BLOCK_T, H] fp32; K is the A operand, straight from registers
            scores = tl.maximum(scores * sf[:, None], 0.0)
            logits = tl.sum(scores * w[None, :], axis=1)
            logits = tl.where(valid, logits, float("-inf"))
            tl.store(out_ptr + row * stride_ot + col, logits, mask=col < padded)

    @functools.cache
    def _sm_count(device: int) -> int:
        import torch

        return torch.cuda.get_device_properties(device).multi_processor_count

    def _launch_shape(rows: int, padded: int, block_t: int) -> tuple[int, int]:
        """(tiles per program, programs per row): long rows amortize the Q load over up to 8 tiles,
        but never so many that the grid falls under ~4 waves of the device's SMs."""
        tiles = triton.cdiv(padded, block_t)
        import torch

        target = 4 * _sm_count(torch.cuda.current_device())
        per_program = 8
        while per_program > 1 and rows * triton.cdiv(tiles, per_program) < target:
            per_program //= 2
        return per_program, triton.cdiv(tiles, per_program)

    def handwritten_candidate_mqa_logits(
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

        FP8 operands are upcast to FP16 for the dot by default: the upcast is exact and FP16 MMA
        accumulates in full FP32, while FP8 MMA (`fp8_mma=True`) accumulates at reduced precision on
        SM89/SM90. BF16 Q runs a BF16 dot."""
        import torch

        keys, sf = kv
        rows, heads, dim = q.shape
        assert q.dtype in (torch.float8_e4m3fn, torch.bfloat16), q.dtype
        assert keys.dtype == torch.float8_e4m3fn and keys.shape[-1] == dim and keys.stride(-1) == 1, (keys.dtype, keys.shape)
        assert heads >= 16 and heads & (heads - 1) == 0 and q.stride(-1) == 1, q.shape
        assert weights.shape == (rows, heads) and weights.stride(-1) == 1, (weights.shape, weights.stride())
        blocks = blocks if blocks.stride(-1) == 1 else blocks.contiguous()
        width = blocks.shape[1] * block_size
        padded = triton.cdiv(width, STRIDE_ALIGN) * STRIDE_ALIGN
        out = torch.empty((rows, padded), dtype=torch.float32, device=q.device)
        if rows == 0 or padded == 0:
            return out[:, :width]
        if block_table is None:
            keys = keys.reshape(-1, dim)
            sf = sf.reshape(-1)
            page_size, k_strides, sf_strides, table, table_stride = 1, (0, keys.stride(0)), (0, sf.stride(0)), blocks, 0
        else:
            page_size = keys.shape[1]
            assert keys.ndim == 3 and sf.shape[:2] == keys.shape[:2], (keys.shape, sf.shape)
            assert block_table.stride(-1) == 1, block_table.stride()
            k_strides, sf_strides = (keys.stride(0), keys.stride(1)), (sf.stride(0), sf.stride(1))
            table, table_stride = block_table, block_table.stride(0)
        block_t = 64  # SM89 sweep over 32/64/128 x 2/4/8 warps: docs/reports/index-idxc.md
        per_program, programs = _launch_shape(rows, padded, block_t)
        _candidate_mqa_logits_kernel[(rows, programs)](
            q, weights, keys, sf, blocks, starts, ends, table, out,
            width, padded,
            q.stride(0), q.stride(1), weights.stride(0), *k_strides, *sf_strides,
            blocks.stride(0), table_stride, out.stride(0),
            H=heads, D=dim, BLOCK_SIZE=block_size, PAGE_SIZE=page_size,
            PAGED=block_table is not None, UPCAST=2 if q.dtype == torch.bfloat16 else int(not fp8_mma), BLOCK_T=block_t,
            TILES=per_program,
            num_warps=4,
        )
        return out[:, :width]

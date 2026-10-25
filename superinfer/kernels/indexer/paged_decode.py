"""Triton paged MQA logits for the `decode_index` role (`triton_paged_mqa_logits`).

Fills the signature of `torch_candidate_mqa_logits` (deepinfer/.../index_attn.py) on its decode
branch: Q `[tokens, heads, 128]` FP8 E4M3 or BF16, the FP8 index cache split into data
`[pages, page_size, 128]` and FP32 per-token scales `[pages, page_size, 1]`, per-head weights with
the query scale folded in, candidate blocks of `block_size` sequence-local tokens, and a per-token
block table. The dense decode call passes `blocks = arange(table width)` and
`block_size = page_size`.

    out[t, c] = sum_h relu(q[t, h] . k[c] * sf[c]) * w[t, h]    for a valid column c, else -inf
    local(c)  = blocks[t, c // block_size] * block_size + c % block_size
    valid(c)  = blocks[t, c // block_size] >= 0 and local(c) < ends[t] - starts[t]
    k[c]      = cache[block_table[t, local // page_size], local % page_size]

The output keeps the reference's compact column order and its row stride (width rounded up to 256
FP32, i.e. 1024 B for the top-k); the padding columns hold -inf.
"""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # no triton: the symbols below stay undefined and triton_indexer is not detected
    triton = None

HEAD_DIM = 128
ROW_ALIGN = 256  # FP32 columns per 1024 B, the row alignment the decode top-k expects
BLOCK_N = 128
WAVES = 4  # target programs per SM when splitting a row's columns
NUM_WARPS = 4
NUM_STAGES = 1

if triton is not None:

    @triton.jit
    def _paged_mqa_logits_kernel(
        q_ptr,
        w_ptr,
        kv_ptr,
        sf_ptr,
        blocks_ptr,
        table_ptr,
        starts_ptr,
        ends_ptr,
        out_ptr,
        stride_qt,
        stride_qh,
        stride_wt,
        stride_kp,
        stride_ks,
        stride_sp,
        stride_ss,
        stride_bt,
        stride_tt,
        stride_ot,
        width,
        out_cols,
        tiles_per_program,
        NUM_HEADS: tl.constexpr,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        FP8_MMA: tl.constexpr,
    ):
        # One program: one token, `tiles_per_program` consecutive BLOCK_N column tiles. Q and the
        # weights stay in registers; each tile gathers BLOCK_N cache rows through the block table.
        token = tl.program_id(0).to(tl.int64)
        heads = tl.arange(0, HEADS)
        dims = tl.arange(0, D)
        head_ok = heads < NUM_HEADS
        q = tl.load(q_ptr + token * stride_qt + heads[:, None] * stride_qh + dims[None, :], mask=head_ok[:, None], other=0.0)
        if not FP8_MMA:
            q = q.to(tl.bfloat16)
        w = tl.load(w_ptr + token * stride_wt + heads, mask=head_ok, other=0.0).to(tl.float32)
        length = tl.load(ends_ptr + token) - tl.load(starts_ptr + token)
        first = tl.program_id(1) * tiles_per_program * BLOCK_N
        for tile in range(tiles_per_program):
            cols = first + tile * BLOCK_N + tl.arange(0, BLOCK_N)
            in_width = cols < width
            block = tl.load(blocks_ptr + token * stride_bt + cols // BLOCK_SIZE, mask=in_width, other=-1)
            local = block * BLOCK_SIZE + cols % BLOCK_SIZE
            valid = in_width & (block >= 0) & (local < length)
            page = tl.load(table_ptr + token * stride_tt + local // PAGE_SIZE, mask=valid, other=0).to(tl.int64)
            slot = local % PAGE_SIZE
            logits = tl.full([BLOCK_N], float("-inf"), tl.float32)
            if tl.max(valid.to(tl.int32), axis=0) > 0:  # all-invalid tiles (past a short row, -1 padding) skip the MMA
                k = tl.load(kv_ptr + (page * stride_kp + slot * stride_ks)[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
                sf = tl.load(sf_ptr + page * stride_sp + slot * stride_ss, mask=valid, other=0.0)
                if not FP8_MMA:
                    k = k.to(tl.bfloat16)
                scores = tl.dot(q, tl.trans(k))  # [HEADS, BLOCK_N], FP32 accumulate
                scores = tl.maximum(scores * sf[None, :], 0.0) * w[:, None]
                logits = tl.where(valid, tl.sum(scores, axis=0), float("-inf"))
            tl.store(out_ptr + token * stride_ot + cols, logits, mask=cols < out_cols)

    def triton_paged_mqa_logits(
        q: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        blocks: torch.Tensor,
        block_size: int,
        starts: torch.Tensor,
        ends: torch.Tensor,
        *,
        block_table: torch.Tensor | None = None,
        fp8_mma: bool = True,
    ) -> torch.Tensor:
        """Same contract as `torch_candidate_mqa_logits` with `block_table` (the decode branch)."""
        import torch

        if block_table is None:
            raise ValueError("triton_paged_mqa_logits covers the paged decode branch only; pass block_table")
        cache, sf = kv
        tokens, num_heads, head_dim = q.shape
        num_pages, page_size = cache.shape[:2]
        assert head_dim == HEAD_DIM and cache.shape[2] == HEAD_DIM, f"{q.shape=}, {cache.shape=}"
        assert q.dtype in (torch.float8_e4m3fn, torch.bfloat16), f"{q.dtype=}"
        assert cache.dtype == torch.float8_e4m3fn and sf.dtype == torch.float32, f"{cache.dtype=}, {sf.dtype=}"
        assert sf.shape[:2] == (num_pages, page_size) and sf[0, 0].numel() == 1, f"{sf.shape=}"
        assert q.stride(2) == 1 and cache.stride(2) == 1 and weights.stride(1) == 1, "inner dims must be contiguous"
        assert weights.shape == (tokens, num_heads), f"{weights.shape=}"
        assert blocks.shape[0] == block_table.shape[0] == tokens and blocks.stride(1) == 1 and block_table.stride(1) == 1
        for name, value in (("blocks", blocks), ("block_table", block_table), ("starts", starts), ("ends", ends)):
            assert value.dtype == torch.int32, f"{name}.dtype={value.dtype}"
        starts, ends = starts.contiguous(), ends.contiguous()

        width = blocks.shape[1] * block_size
        stride = (width + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
        out = torch.empty((tokens, stride), dtype=torch.float32, device=q.device)
        if tokens == 0 or stride == 0:
            return out[:, :width]
        tiles = triton.cdiv(stride, BLOCK_N)
        programs = WAVES * torch.cuda.get_device_properties(q.device).multi_processor_count
        splits = min(tiles, max(1, triton.cdiv(programs, tokens)))
        tiles_per_program = triton.cdiv(tiles, splits)
        splits = triton.cdiv(tiles, tiles_per_program)
        _paged_mqa_logits_kernel[(tokens, splits)](
            q,
            weights,
            cache,
            sf,
            blocks,
            block_table,
            starts,
            ends,
            out,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            cache.stride(0),
            cache.stride(1),
            sf.stride(0),
            sf.stride(1),
            blocks.stride(0),
            block_table.stride(0),
            out.stride(0),
            width,
            stride,
            tiles_per_program,
            NUM_HEADS=num_heads,
            HEADS=max(16, triton.next_power_of_2(num_heads)),
            D=HEAD_DIM,
            BLOCK_SIZE=block_size,
            PAGE_SIZE=page_size,
            BLOCK_N=BLOCK_N,
            FP8_MMA=fp8_mma and q.dtype == torch.float8_e4m3fn,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
        return out[:, :width]

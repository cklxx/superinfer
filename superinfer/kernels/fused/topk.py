"""Indexer top-k + block-table remap: the `index_topk` role (`triton_topk_remap`) on SM90.

`MQA._topk_decode` (deepinfer/model_executor/models/v4_modules/index_attn.py) selects the top
`index_topk` logical columns of `p_sum[:, :end]` and maps each through `block_tables` to a physical KV
slot. `topk_remap` is that, in one launch, and it runs SGLang's DeepSeek-V4 fused top-k + page-table
transform (superinfer/kernels/upstream/sglang_dsv4_topk, see its NOTICE): `sglang_v2` (topk_v2.cuh,
plus its routing-plan launch where the batch needs the persistent cluster pool) by default, `sglang_v1`
(topk_v1.cuh) behind the same call. bench/small/fused_topk_remap.py measures both; the default is the winner.

The output is the selected set, unordered (`deep_select.topk(sorted_index=True)` in the unfused chain
returns it ascending; every consumer reads it as a set of KV slots), with -1 in slots `[min(k, end), k)`.
Ties at the k-th score are filled arbitrarily.

Hand-written Triton below (`topk_remap_triton`, `remap`) is a reference for tests and the bench, not the
shipped path:

1. radix select, 4 passes of 8 bits over the order-preserving uint32 key of each fp32 score:
   each pass histograms the digit of the keys that match the prefix found so far and keeps the
   largest digit whose suffix count still covers the remaining k. The result is the exact key of
   the k-th largest score and the number of ties at that key to take;
2. one selection pass: keys above the threshold, plus the first ties in column order, compacted by
   a running prefix sum, so the output is in ascending column order (`sorted_index=True`);
3. each selected column goes through `block_tables` in registers and is stored as its physical
   slot; slots `[min(k, end), k)` are -1, as `convert_kv_index` leaves positions past `end`.

A row wider than two segments is split over programs: each selects the top k of its segment's
columns into a scratch candidate list (score and column, in column order), takes a ticket from a
per-row counter, and the program that draws the last ticket runs steps 1-3 over the candidates
and resets the counter. `segment` is the power of two in [2048, 8192] that spreads the rows over
the SMs while the merge list stays within 8192 candidates (docs/reports/opt-fuse.md). The counter
is a persistent per-device buffer that every call leaves at zero. `remap` is `convert_kv_index`
as one launch. Imports without torch, Triton or tvm-ffi.
"""

from __future__ import annotations

from typing import Any

try:
    import triton
    import triton.language as tl
except ImportError:  # the shared CPU venv: the build capability `triton_fused_small` stays absent
    triton = None

Tensor = Any  # torch.Tensor; torch is imported inside the functions
MAX_BLOCK = 8192  # columns one tile holds in registers; wider spans loop over tiles
MIN_SEGMENT, MAX_SEGMENT = 2048, 8192  # columns per program when a row is split
MAX_MERGE = 8192  # candidates the merging program selects from


if triton is not None:

    @triton.jit
    def _load(s_row, c_row, idx, n, base, INDIRECT: tl.constexpr):
        """(score, order-preserving uint32 key, column, valid) at `idx`: direct columns `base + idx` below
        `n`, or (INDIRECT) a candidate list whose column is -1 where the slot is empty."""
        if INDIRECT:  # written by other programs of this launch: bypass L1
            col = tl.load(c_row + idx, mask=idx < n, other=-1, cache_modifier=".cg")
            valid = col >= 0
            raw = tl.load(s_row + idx, mask=valid, other=0.0, cache_modifier=".cg")
        else:
            col = base + idx
            valid = idx < n
            raw = tl.load(s_row + idx, mask=valid, other=0.0)
        bits = raw.to(tl.uint32, bitcast=True)
        key = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
        return raw, key, col, valid

    @triton.jit
    def _threshold(s_row, c_row, n, take, INDIRECT: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
        """(prefix, prefix_mask, remaining): keys whose masked bits exceed `prefix` are in the top
        `take`, and so are the first `remaining` keys whose masked bits equal it."""
        lanes = tl.arange(0, BLOCK)
        bins = tl.arange(0, 256)
        prefix = tl.full((), 0, tl.uint32)
        prefix_mask = tl.full((), 0, tl.uint32)
        remaining = take
        done = take == 0
        if TILES == 1:  # the span stays in registers across the passes
            _, row_key, _, row_valid = _load(s_row, c_row, lanes, n, 0, INDIRECT)
        for p in tl.static_range(4):
            if not done:
                hist = tl.zeros((256,), tl.int32)
                for t in range(TILES):
                    if TILES == 1:
                        key, valid = row_key, row_valid
                    else:
                        _, key, _, valid = _load(s_row, c_row, t * BLOCK + lanes, n, 0, INDIRECT)
                    match = valid & ((key & prefix_mask) == prefix)
                    hist += tl.histogram(((key >> (24 - 8 * p)) & 0xFF).to(tl.int32), 256, mask=match)
                at_least = tl.sum(hist) - tl.cumsum(hist, axis=0) + hist  # matches with digit >= bin
                digit = tl.sum((at_least >= remaining).to(tl.int32)) - 1
                remaining -= tl.sum(tl.where(bins > digit, hist, 0))
                prefix |= digit.to(tl.uint32) << (24 - 8 * p)
                prefix_mask |= tl.full((), 0xFF, tl.uint32) << (24 - 8 * p)
                # every key in the threshold bucket is taken: the low bits cannot change the selection
                done = tl.sum(tl.where(bins == digit, hist, 0)) == remaining
        return prefix, prefix_mask, remaining

    @triton.jit
    def _emit(s_row, c_row, n, base, take, k, prefix, prefix_mask, remaining, out_s, out_c, bt_row,
              FINAL: tl.constexpr, REMAP: tl.constexpr, BLOCK_SIZE: tl.constexpr, INDIRECT: tl.constexpr,
              TILES: tl.constexpr, BLOCK: tl.constexpr, KBLOCK: tl.constexpr):
        """Compact the selected keys in column order into `out_c` (FINAL: remapped ids; else candidate
        columns with their scores in `out_s`), then -1 over slots `[take, k)`."""
        lanes = tl.arange(0, BLOCK)
        written = 0
        ties = 0
        for t in range(TILES):
            raw, key, col, valid = _load(s_row, c_row, t * BLOCK + lanes, n, base, INDIRECT)
            high = key & prefix_mask
            tie = valid & (high == prefix)
            tie_rank = ties + tl.cumsum(tie.to(tl.int32), axis=0) - 1
            pick = ((valid & (high > prefix)) | (tie & (tie_rank < remaining))) & (take > 0)
            pos = written + tl.cumsum(pick.to(tl.int32), axis=0) - 1
            if FINAL:
                if REMAP:
                    block = tl.load(bt_row + col // BLOCK_SIZE, mask=pick, other=0)
                    col = block * BLOCK_SIZE + col % BLOCK_SIZE
            else:
                tl.store(out_s + pos, raw, mask=pick)
            tl.store(out_c + pos, col.to(tl.int32), mask=pick)
            written += tl.sum(pick.to(tl.int32))
            ties += tl.sum(tie.to(tl.int32))
        for start in range(0, k, KBLOCK):
            slots = start + tl.arange(0, KBLOCK)
            tl.store(out_c + slots, tl.full((KBLOCK,), -1, tl.int32), mask=(slots >= take) & (slots < k))

    @triton.jit
    def _topk_remap_kernel(
        s_ptr, ends_ptr, bt_ptr, out_ptr, cand_s_ptr, cand_c_ptr, ticket_ptr,
        width, k, stride_s, stride_bt, stride_o,
        BLOCK_SIZE: tl.constexpr, REMAP: tl.constexpr, SEGS: tl.constexpr, SEG: tl.constexpr,
        TILES: tl.constexpr, BLOCK: tl.constexpr, MTILES: tl.constexpr, MBLOCK: tl.constexpr, KBLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s_row = s_ptr + row * stride_s
        out_row = out_ptr + row * stride_o
        bt_row = bt_ptr + row * stride_bt
        end = tl.minimum(tl.load(ends_ptr + row), width)
        take = tl.maximum(tl.minimum(k, end), 0)
        if SEGS == 1:
            prefix, mask, remaining = _threshold(s_row, s_row, end, take, False, TILES, BLOCK)
            _emit(s_row, s_row, end, 0, take, k, prefix, mask, remaining, out_row, out_row, bt_row,
                  True, REMAP, BLOCK_SIZE, False, TILES, BLOCK, KBLOCK)
        else:
            seg = tl.program_id(1)
            lo = seg * SEG
            seg_end = tl.minimum(tl.maximum(end - lo, 0), SEG)
            seg_take = tl.minimum(k, seg_end)
            slot = (row * SEGS + seg) * k
            prefix, mask, remaining = _threshold(s_row + lo, s_row, seg_end, seg_take, False, TILES, BLOCK)
            _emit(s_row + lo, s_row, seg_end, lo, seg_take, k, prefix, mask, remaining,
                  cand_s_ptr + slot, cand_c_ptr + slot, bt_row, False, REMAP, BLOCK_SIZE, False, TILES, BLOCK, KBLOCK)
            tl.debug_barrier()  # every thread's candidates precede the release below
            ticket = tl.atomic_add(ticket_ptr + row, 1, sem="acq_rel", scope="gpu")
            if ticket == SEGS - 1:  # the last segment of this row to finish merges
                cand_s = cand_s_ptr + row * SEGS * k
                cand_c = cand_c_ptr + row * SEGS * k
                prefix, mask, remaining = _threshold(cand_s, cand_c, SEGS * k, take, True, MTILES, MBLOCK)
                _emit(cand_s, cand_c, SEGS * k, 0, take, k, prefix, mask, remaining, out_row, out_row, bt_row,
                      True, REMAP, BLOCK_SIZE, True, MTILES, MBLOCK, KBLOCK)
                tl.atomic_xchg(ticket_ptr + row, 0, sem="relaxed", scope="gpu")

    @triton.jit
    def _remap_kernel(idx_ptr, bt_ptr, out_ptr, k, stride_i, stride_bt, stride_o, BLOCK_SIZE: tl.constexpr, KBLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        slots = tl.program_id(1) * KBLOCK + tl.arange(0, KBLOCK)
        inside = slots < k
        idx = tl.load(idx_ptr + row * stride_i + slots, mask=inside, other=-1)
        valid = idx >= 0
        block = tl.load(bt_ptr + row * stride_bt + idx // BLOCK_SIZE, mask=valid, other=0)
        tl.store(out_ptr + row * stride_o + slots, tl.where(valid, block * BLOCK_SIZE + idx % BLOCK_SIZE, -1), mask=inside)

    _TICKETS: dict[Any, Tensor] = {}

    def _tickets(rows: int, device: Any) -> Tensor:
        import torch

        buffer = _TICKETS.get(device)
        if buffer is None or buffer.numel() < rows:
            buffer = _TICKETS[device] = torch.zeros(max(rows, 64), dtype=torch.int32, device=device)
        return buffer

    def _segment(rows: int, width: int, k: int, device: Any) -> int:
        import torch

        sms = torch.cuda.get_device_properties(device).multi_processor_count
        spread = triton.next_power_of_2(triton.cdiv(width, max(1, sms // rows)))
        bounded = triton.next_power_of_2(triton.cdiv(width * k, MAX_MERGE))
        return min(max(spread, bounded, MIN_SEGMENT), MAX_SEGMENT)

    def _span(n: int) -> tuple[int, int, int]:
        block = min(triton.next_power_of_2(max(n, 1)), MAX_BLOCK)
        return block, triton.cdiv(n, block), 4 if block <= 1024 else 8 if block <= 2048 else 16

    def topk_remap_triton(scores: Tensor, k: int, ends: Tensor, block_tables: Tensor | None = None, block_size: int = 0,
                          segment: int | None = None) -> Tensor:
        """`[rows, width]` fp32 scores -> `[rows, k]` int32: the top-`min(k, ends[row])` columns of
        `[0, ends[row])` in ascending column order, mapped to physical slots through `block_tables`
        `[rows, max_blocks]` int32 when it is given, -1 padded. `segment` overrides the split heuristic."""
        import torch

        assert scores.ndim == 2 and scores.dtype == torch.float32 and scores.stride(-1) == 1
        rows, width = scores.shape
        assert ends.shape == (rows,) and ends.dtype == torch.int32 and ends.is_contiguous()
        remap = block_tables is not None
        if remap:
            assert block_tables.dtype == torch.int32 and block_tables.shape[0] == rows and block_tables.stride(-1) == 1
            assert block_size > 0
        out = torch.empty(rows, k, dtype=torch.int32, device=scores.device)
        seg = segment or _segment(rows, width, k, scores.device)
        segs = triton.cdiv(width, seg) if width > 2 * seg and seg >= 2 * k else 1
        block, tiles, warps = _span(seg if segs > 1 else width)
        mblock, mtiles, mwarps = _span(segs * k)
        if segs > 1:
            cand_s = torch.empty(rows * segs * k, dtype=torch.float32, device=scores.device)
            cand_c = torch.empty(rows * segs * k, dtype=torch.int32, device=scores.device)
            tickets = _tickets(rows, scores.device)
        else:
            cand_s = cand_c = tickets = out
        _topk_remap_kernel[(rows, segs)](
            scores, ends, block_tables if remap else ends, out, cand_s, cand_c, tickets,
            width, k, scores.stride(0), block_tables.stride(0) if remap else 0, out.stride(0),
            BLOCK_SIZE=block_size if remap else 1, REMAP=remap, SEGS=segs, SEG=seg,
            TILES=tiles, BLOCK=block, MTILES=mtiles, MBLOCK=mblock,
            KBLOCK=min(triton.next_power_of_2(k), 1024), num_warps=max(warps, mwarps) if segs > 1 else warps,
        )
        return out

    def remap(indices: Tensor, block_tables: Tensor, block_size: int) -> Tensor:
        """`convert_kv_index` as one launch (the remap half of the unfused baseline); -1 stays -1."""
        import torch

        rows, k = indices.shape
        out = torch.empty_like(indices)
        kblock = min(triton.next_power_of_2(k), 1024)
        _remap_kernel[(rows, triton.cdiv(k, kblock))](
            indices, block_tables, out, k, indices.stride(0), block_tables.stride(0), out.stride(0),
            BLOCK_SIZE=block_size, KBLOCK=kblock,
        )
        return out


IMPLS = ("sglang_v2", "sglang_v1")  # the default first


def topk_remap(scores: Tensor, k: int, ends: Tensor, block_tables: Tensor | None = None, block_size: int = 0,
               impl: str = IMPLS[0]) -> Tensor:
    """`[rows, width]` fp32 scores -> `[rows, k]` int32: the top-`min(k, ends[row])` columns of
    `[0, ends[row])`, unordered, mapped to physical slots through `block_tables` `[rows, max_blocks]` int32
    when it is given (`block_size` a power of two), -1 padded. `0 <= ends[row] <= width`; k <= 2048
    (`sglang_v1`: k <= 1024 and a block table)."""
    import torch

    from superinfer.kernels.upstream import sglang_dsv4_topk as sglang

    assert scores.ndim == 2 and scores.dtype == torch.float32 and scores.stride(-1) == 1
    rows = scores.shape[0]
    assert ends.shape == (rows,) and ends.dtype == torch.int32 and ends.is_contiguous()
    if block_tables is not None:
        assert block_tables.dtype == torch.int32 and block_tables.shape[0] == rows and block_tables.stride(-1) == 1
        assert block_size > 0 and block_size & (block_size - 1) == 0, f"block_size {block_size} is not a power of two"
    out = torch.empty(rows, k, dtype=torch.int32, device=scores.device)
    if impl == "sglang_v2":
        metadata = sglang.plan_topk_v2(ends)
        sglang.topk_transform_paged_v2(scores, ends, block_tables, out, max(block_size, 1), metadata)
    elif impl == "sglang_v1":
        assert block_tables is not None, "sglang_v1 always transforms through a page table"
        sglang.topk_transform_paged(scores, ends, block_tables, out, block_size)
    else:
        raise ValueError(f"impl {impl!r} not in {IMPLS}")
    return out

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark Markov position on one rank's vocabulary shard (CLAIMS.md).

Stock ``DSparkSpeculator._sample_sequential`` keeps ``markov_w2`` (V x r)
replicated and samples over the full vocabulary at every position. Here a rank
holds rows [v0, v0 + V/tp) of ``markov_w2`` and the matching base-logit shard.
Per position:

1. ``shard_position`` (one launch): ``bias = bf16(markov_w1[prev] @ w2_shard.T)``
   with fp32 accumulation, or a given ``bias`` (cuBLAS bits, for bitwise
   equality with stock); ``logits = bf16(base + bias)`` stored into the draft
   logits cache at the global columns; the Gumbel-max winner with noise keyed
   by the global vocabulary id, as ``gumbel_sample`` draws it. The last block
   of a row to finish reduces the blocks (lowest id on ties) and writes the
   rank's (value, id) into its slot of the exchange buffer.
2. The exchange: ranks hold zeros in the other slots, so a sum all-reduce of
   the fp32 buffer gathers every rank's pair (ids below 2**24 are exact).
3. ``global_pick`` (one launch): the winner over ranks (lowest id on ties),
   written to ``prev``, the draft-token column and, for the cuBLAS path, the
   next position's ``markov_w1`` row.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed

R = 256
BLOCK_V = 128
COMPILED = None  # last compiled shard kernel (regs / spills)


@triton.jit
def _shard_position_kernel(
    part_val_ptr,
    part_idx_ptr,
    num_blocks,
    counter_ptr,
    ex_ptr,
    rows,
    world,
    rank,
    cache_ptr,
    cache_stride0,
    cache_stride1,
    cache_col_ptr,
    base_ptr,
    base_stride,
    w1_ptr,
    w2_ptr,
    bias_ptr,
    prev_ptr,
    idx_map_ptr,
    temp_ptr,
    seeds_ptr,
    pos_ptr,
    vocab_start,
    shard_size,
    key_start,
    BLOCK_V: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCKS_POW2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    local = blk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = local < shard_size
    if HAS_BIAS:
        bias = tl.load(bias_ptr + row * shard_size + local, mask=mask, other=0.0)
        bias = bias.to(tl.float32)
    else:
        prev = tl.load(prev_ptr + row).to(tl.int64)
        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            e = tl.load(w1_ptr + prev * RANK + ks).to(tl.float32)
            w = tl.load(
                w2_ptr + local[:, None].to(tl.int64) * RANK + ks[None, :],
                mask=mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w * e[None, :], axis=1)
        bias = acc.to(tl.bfloat16).to(tl.float32)
    base = tl.load(base_ptr + row * base_stride + local, mask=mask, other=0.0)
    logits = (base.to(tl.float32) + bias).to(tl.bfloat16)

    req = tl.load(idx_map_ptr + row).to(tl.int64)
    valid = req >= 0
    col = tl.load(cache_col_ptr)
    tl.store(
        cache_ptr + req * cache_stride0 + col * cache_stride1 + vocab_start + local,
        logits,
        mask=mask & valid,
    )
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    # Stock mixes the cache column into the seed (gumbel_block_argmax).
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), col)
    pos = tl.load(pos_ptr + row)
    value, idx = gumbel_noised_argmax(
        tl.where(mask, logits.to(tl.float32), float("-inf")),
        key_start + local,
        mask,
        seed,
        pos,
        temp,
        IS_DRAFTING=True,
        USE_FP64=False,
    )
    part = row * num_blocks + blk
    tl.store(part_val_ptr + part, value)
    tl.store(part_idx_ptr + part, vocab_start + blk * BLOCK_V + idx)
    # The last block of this row reduces the row's blocks into the exchange.
    tl.debug_barrier()
    done = tl.atomic_add(counter_ptr + row, 1, sem="acq_rel", scope="gpu")
    if done == num_blocks - 1:
        offs = tl.arange(0, BLOCKS_POW2)
        vals = tl.load(
            part_val_ptr + row * num_blocks + offs,
            mask=offs < num_blocks,
            other=float("-inf"),
            volatile=True,
        )
        _, j = tl.max(
            vals, axis=0, return_indices=True, return_indices_tie_break_left=True
        )
        best = tl.load(part_val_ptr + row * num_blocks + j, volatile=True)
        best_id = tl.load(part_idx_ptr + row * num_blocks + j, volatile=True)
        tl.store(ex_ptr + row * world + rank, best)
        tl.store(ex_ptr + (rows + row) * world + rank, best_id.to(tl.float32))
        tl.store(counter_ptr + row, 0)


class ShardScratch:
    """Per-rank buffers reused across positions and graph replays."""

    def __init__(self, rows: int, shard: int, world: int, device: torch.device):
        self.blocks = triton.cdiv(shard, BLOCK_V)
        self.part_val = torch.empty(rows, self.blocks, device=device)
        self.part_idx = torch.empty(rows, self.blocks, dtype=torch.int64, device=device)
        self.counter = torch.zeros(rows, dtype=torch.int32, device=device)
        # [value / id, rows, world]; other ranks' slots stay 0 for the sum
        self.exchange = torch.zeros(2, rows, world, device=device)


def shard_position(
    scratch: ShardScratch,
    rank: int,
    base_shard: torch.Tensor,  # [rows, shard] bf16, this rank's base logits
    w1: torch.Tensor,  # [V, r] bf16 markov_w1 (replicated lookup table)
    w2_shard: torch.Tensor,  # [shard, r] bf16 rows of markov_w2
    prev: torch.Tensor,  # [rows] int64 previous token ids
    idx_map: torch.Tensor,  # [rows] request state index (-1 inert)
    temperature: torch.Tensor,  # [max_reqs]
    seeds: torch.Tensor,  # [max_reqs]
    pos: torch.Tensor,  # [rows] draw position (sample_pos - 1)
    cache: torch.Tensor,  # [max_reqs, cols, V] draft logits cache
    cache_col: torch.Tensor,  # scalar int32 column
    vocab_start: int,
    bias: torch.Tensor | None = None,
    key_start: int | None = None,
) -> None:
    """Writes this rank's (value, id) into ``scratch.exchange[:, :, rank]``.

    ``bias`` ([rows, shard] bf16, contiguous) skips the in-kernel GEMV, e.g. to
    take cuBLAS's bits for the shard instead of this kernel's summation order.
    ``key_start`` overrides the noise keys' offset (mutant tests only).
    """
    rows, shard = base_shard.shape
    world = scratch.exchange.shape[2]
    prev, idx_map, pos = prev.contiguous(), idx_map.contiguous(), pos.contiguous()
    assert w1.shape[1] == R and w2_shard.shape == (shard, R)
    global COMPILED
    COMPILED = _shard_position_kernel[(rows, scratch.blocks)](
        scratch.part_val,
        scratch.part_idx,
        scratch.blocks,
        scratch.counter,
        scratch.exchange,
        rows,
        world,
        rank,
        cache,
        cache.stride(0),
        cache.stride(1),
        cache_col,
        base_shard,
        base_shard.stride(0),
        w1,
        w2_shard,
        bias if bias is not None else w2_shard,
        prev,
        idx_map,
        temperature,
        seeds,
        pos,
        vocab_start,
        shard,
        vocab_start if key_start is None else key_start,
        BLOCK_V=BLOCK_V,
        RANK=R,
        BLOCK_K=64,
        HAS_BIAS=bias is not None,
        BLOCKS_POW2=triton.next_power_of_2(scratch.blocks),
    )


@triton.jit
def _global_pick_kernel(
    ex_ptr,
    rows,
    world,
    prev_ptr,
    tok_ptr,
    tok_stride,
    w1_ptr,
    emb_ptr,
    WORLD_POW2: tl.constexpr,
    RANK: tl.constexpr,
    WRITE_EMB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, WORLD_POW2)
    vals = tl.load(ex_ptr + row * world + offs, mask=offs < world, other=float("-inf"))
    _, j = tl.max(vals, axis=0, return_indices=True, return_indices_tie_break_left=True)
    tok = tl.load(ex_ptr + (rows + row) * world + j).to(tl.int64)
    tl.store(prev_ptr + row, tok)
    tl.store(tok_ptr + row * tok_stride, tok)
    if WRITE_EMB:
        ks = tl.arange(0, RANK)
        tl.store(emb_ptr + row * RANK + ks, tl.load(w1_ptr + tok * RANK + ks))


def global_pick(
    exchange: torch.Tensor,  # [2, rows, world] after the all-reduce
    prev: torch.Tensor,  # [rows] int64, written
    tokens_col: torch.Tensor,  # [rows] int64 view (any stride), written
    w1: torch.Tensor | None = None,
    emb: torch.Tensor | None = None,  # [rows, r] bf16, written with w1[token]
) -> None:
    _, rows, world = exchange.shape
    _global_pick_kernel[(rows,)](
        exchange,
        rows,
        world,
        prev,
        tokens_col,
        tokens_col.stride(0),
        w1 if w1 is not None else exchange,
        emb if emb is not None else exchange,
        WORLD_POW2=triton.next_power_of_2(world),
        RANK=R,
        WRITE_EMB=emb is not None,
    )

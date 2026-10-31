# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark Markov position on one rank's vocabulary shard (CLAIMS.md record 1).

Stock ``DSparkSpeculator._sample_sequential`` keeps ``markov_w2`` (V x r)
replicated and samples over the full vocabulary at every position. Here a rank
holds rows [v0, v0 + V/tp) of ``markov_w2`` and the matching base-logit shard;
``shard_position`` computes, for that shard only and in one kernel:

- ``bias = bf16(markov_w1[prev] @ markov_w2_shard.T)`` with fp32 accumulation;
- ``logits = bf16(base + bias)`` (torch's bf16 add), stored into the draft
  logits cache at the global columns;
- the Gumbel-max winner, with noise keyed by the global vocabulary id, as
  ``gumbel_sample`` draws it.

It returns each block's (value, global index). ``pick`` reduces them with the
lowest index on ties; across ranks the same reduction runs on the per-rank
winners, exchanged as fp32 pairs (indices below 2**24 are exact).
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax

R = 256
COMPILED = None  # last compiled shard kernel (regs / spills)


@triton.jit
def _shard_position_kernel(
    out_val_ptr,
    out_idx_ptr,
    num_blocks,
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
    seed = tl.load(seeds_ptr + req, mask=valid, other=0)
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
    tl.store(out_val_ptr + row * num_blocks + blk, value)
    tl.store(out_idx_ptr + row * num_blocks + blk, vocab_start + blk * BLOCK_V + idx)


def shard_position(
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
    key_start: int | None = None,
    block_v: int = 128,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-block (Gumbel value, global token id), [rows, blocks] each.

    ``bias`` ([rows, shard] bf16, contiguous) skips the in-kernel GEMV, e.g. to
    take cuBLAS's bits for the shard instead of this kernel's summation order.
    """
    rows, shard = base_shard.shape
    prev, idx_map, pos = prev.contiguous(), idx_map.contiguous(), pos.contiguous()
    assert w1.shape[1] == R and w2_shard.shape == (shard, R)
    blocks = triton.cdiv(shard, block_v)
    val = torch.empty(rows, blocks, dtype=torch.float32, device=base_shard.device)
    idx = torch.empty(rows, blocks, dtype=torch.int64, device=base_shard.device)
    global COMPILED
    COMPILED = _shard_position_kernel[(rows, blocks)](
        val,
        idx,
        blocks,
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
        BLOCK_V=block_v,
        RANK=R,
        BLOCK_K=64,
        HAS_BIAS=bias is not None,
    )
    return val, idx


@triton.jit
def _pick_kernel(
    val_ptr,
    idx_ptr,
    n,
    out_val_ptr,
    out_idx_ptr,
    out_val_stride,
    out_idx_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(val_ptr + row * n + offs, mask=mask, other=float("-inf"))
    _, j = tl.max(v, axis=0, return_indices=True, return_indices_tie_break_left=True)
    tl.store(out_val_ptr + row * out_val_stride, tl.load(val_ptr + row * n + j))
    tl.store(out_idx_ptr + row * out_idx_stride, tl.load(idx_ptr + row * n + j))


def pick_kernel(
    values: torch.Tensor,
    indices: torch.Tensor,
    out_values: torch.Tensor,
    out_indices: torch.Tensor,
) -> None:
    """``pick`` in one launch for candidates in token-id order (blocks of a
    shard, or ranks): the leftmost maximum is the lowest id. ``values`` and
    ``indices`` are contiguous [rows, n]; writes element 0 of each row of
    ``out_values``/``out_indices`` (any strides and dtypes)."""
    rows, n = values.shape
    _pick_kernel[(rows,)](
        values,
        indices,
        n,
        out_values,
        out_indices,
        out_values.stride(0),
        out_indices.stride(0),
        BLOCK=triton.next_power_of_2(n),
    )


def pick(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Winner per row: max value, lowest token id among equal maxima.

    ``values``/``indices`` are [rows, n] candidates in any order (blocks of one
    rank, or the per-rank winners after the exchange).
    """
    best = values.max(dim=-1, keepdim=True).values
    big = torch.iinfo(indices.dtype).max
    return torch.where(values == best, indices, big).min(dim=-1).values

# Copied from vllm-project/vllm@6f51433838b858a9cd0478b2ffee4d2c610a1712 (Apache-2.0) and adapted; see NOTICE
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused inverse RoPE + block-scaled FP8 quantization kernel for DeepseekV4 attention.

Output scale format is pre-transformed (MN-major TMA-aligned; FP32 on SM90,
INT32-packed UE8M0 on SM100) so fp8_einsum skips transform_sf_into_required_layout.

Adapted for superinfer (see superinfer/kernels/upstream/vllm/NOTICE):
- the vLLM JIT-warmup class, custom-op registration and platform query are dropped; `kernel` is a
  module-level `triton.jit` function and `fused_inv_rope_fp8_quant` launches it directly;
- `ROUND_BF16` (new constexpr) rounds the rotated value to bf16 before the absmax, as DeepInfer's
  unfused chain stores the rotated bf16 context before `per_token_cast`;
- the caller may pass `eps` (DeepInfer's `per_token_cast` clamps amax at 1e-4) and preallocated
  `out`/`scale` buffers, so the FP8 codes land as one contiguous `[T, H * D]` row per token.
The kernel body is otherwise unchanged.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# scale_stride_k = align(num_tokens, 4) is only 4-aligned, so its Triton int
# class varies with batch size; not specialized so one warmup key covers all
# (int64-cast, so perf-neutral).
@triton.jit(do_not_specialize=["num_tokens", "scale_stride_k"])
def kernel(
    o_ptr,
    positions_ptr,
    cos_sin_cache_ptr,
    out_ptr,
    scale_ptr,
    num_tokens,
    heads_per_group: tl.constexpr,
    o_stride_token,
    o_stride_head,
    cache_stride_pos,
    out_stride_group,
    out_stride_token,
    scale_stride_group,
    scale_stride_k,
    fp8_max: tl.constexpr,
    eps: tl.constexpr,
    QUANT_GROUP_SIZE: tl.constexpr,
    CHUNKS_PER_HEAD: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    QUANTIZE: tl.constexpr,
    TMA_ALIGNED_SCALES: tl.constexpr,
    launch_pdl: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    # Cast every stride to int64 — without this, Python-int strides are
    # inferred as int32 and `pid_token(int64) × stride(int32)` can lower to
    # int32 arithmetic, wrapping past 2³¹ for large prefill batches → IMA.
    pid_token = tl.program_id(0).to(tl.int64)
    pid_gh = tl.program_id(1).to(tl.int64)
    o_stride_token = o_stride_token.to(tl.int64)
    o_stride_head = o_stride_head.to(tl.int64)
    cache_stride_pos = cache_stride_pos.to(tl.int64)
    out_stride_group = out_stride_group.to(tl.int64)
    out_stride_token = out_stride_token.to(tl.int64)
    scale_stride_group = scale_stride_group.to(tl.int64)
    scale_stride_k = scale_stride_k.to(tl.int64)

    g = pid_gh // heads_per_group
    head_in_group = pid_gh % heads_per_group
    global_head = pid_gh
    qb_start = head_in_group * CHUNKS_PER_HEAD
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    # Padding rows in the TMA-aligned scale buffer: fill with zero and skip quant.
    if pid_token >= num_tokens:
        if not QUANTIZE:
            return
        if TMA_ALIGNED_SCALES:
            packed_offsets = tl.arange(0, CHUNKS_PER_HEAD // 4)
            scale_addr = (
                scale_ptr
                + g * scale_stride_group
                + pid_token
                + (head_in_group * (CHUNKS_PER_HEAD // 4) + packed_offsets)
                * scale_stride_k
            )
            tl.store(scale_addr, tl.zeros((CHUNKS_PER_HEAD // 4,), dtype=tl.int32))
        else:
            block_offsets = tl.arange(0, CHUNKS_PER_HEAD)
            qb_indices = qb_start + block_offsets
            scale_addrs = (
                scale_ptr
                + g * scale_stride_group
                + pid_token
                + qb_indices * scale_stride_k
            )
            tl.store(scale_addrs, tl.zeros((CHUNKS_PER_HEAD,), dtype=tl.float32))
        return

    input_base = o_ptr + pid_token * o_stride_token + global_head * o_stride_head

    HEAD_DIM: tl.constexpr = CHUNKS_PER_HEAD * QUANT_GROUP_SIZE
    offsets = tl.arange(0, HEAD_DIM)
    x = tl.load(input_base + offsets).to(tl.float32)

    rope_abs_start: tl.constexpr = NOPE_DIM
    pos = tl.load(positions_ptr + pid_token)
    cache_base = cos_sin_cache_ptr + pos * cache_stride_pos
    is_rope = offsets >= rope_abs_start
    rope_local = offsets - rope_abs_start

    x_partner = tl.load(input_base + (offsets ^ 1), mask=is_rope, other=0.0).to(
        tl.float32
    )
    cs_idx = tl.maximum(rope_local >> 1, 0)
    cos_v = tl.load(cache_base + cs_idx, mask=is_rope, other=1.0)
    sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope, other=0.0)
    x_add = x * cos_v + x_partner * sin_v
    x_sub = x * cos_v - x_partner * sin_v
    is_even = (rope_local & 1) == 0
    rotated = tl.where(is_even, x_add, x_sub)
    x = tl.where(is_rope, rotated, x)

    if not QUANTIZE:
        out_base = (
            out_ptr
            + g * out_stride_group
            + pid_token * out_stride_token
            + qb_start * QUANT_GROUP_SIZE
        )
        tl.store(out_base + offsets, x)
        return

    if ROUND_BF16:
        x = x.to(tl.bfloat16).to(tl.float32)

    x_2d = tl.reshape(tl.abs(x), (CHUNKS_PER_HEAD, QUANT_GROUP_SIZE))
    block_absmax = tl.maximum(tl.max(x_2d, axis=1), eps)
    scale_raw = block_absmax * (1.0 / fp8_max)
    scales = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))

    scales_exp = tl.reshape(
        tl.broadcast_to(
            tl.reshape(scales, (CHUNKS_PER_HEAD, 1)),
            (CHUNKS_PER_HEAD, QUANT_GROUP_SIZE),
        ),
        (HEAD_DIM,),
    )
    x_quant = tl.clamp(x / scales_exp, -fp8_max, fp8_max).to(tl.float8e4nv)

    out_base = (
        out_ptr
        + g * out_stride_group
        + pid_token * out_stride_token
        + qb_start * QUANT_GROUP_SIZE
    )
    tl.store(out_base + offsets, x_quant)

    block_offsets = tl.arange(0, CHUNKS_PER_HEAD)
    qb_indices = qb_start + block_offsets
    if TMA_ALIGNED_SCALES:
        scale_bits = scales.to(tl.int32, bitcast=True)
        ue8m0_bytes = (scale_bits >> 23) & 0xFF
        packed_val = tl.sum(
            tl.reshape(ue8m0_bytes, (CHUNKS_PER_HEAD // 4, 4))
            << (tl.arange(0, 4)[None, :] * 8),
            axis=1,
        )
        packed_offsets = tl.arange(0, CHUNKS_PER_HEAD // 4)
        scale_addr = (
            scale_ptr
            + g * scale_stride_group
            + pid_token
            + (head_in_group * (CHUNKS_PER_HEAD // 4) + packed_offsets)
            * scale_stride_k
        )
        tl.store(scale_addr, packed_val)
    else:
        scale_addrs = (
            scale_ptr
            + g * scale_stride_group
            + pid_token
            + qb_indices * scale_stride_k
        )
        tl.store(scale_addrs, scales)


def _tma_aligned_size(x: int, element_size: int) -> int:
    # vllm.utils.deep_gemm.get_tma_aligned_size: 16-byte alignment of the MN dimension
    alignment = 16 // element_size
    return (x + alignment - 1) // alignment * alignment


def fused_inv_rope_fp8_quant(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_groups: int,
    heads_per_group: int,
    nope_dim: int = 448,
    rope_dim: int = 64,
    quant_group_size: int = 128,
    tma_aligned_scales: bool = False,
    quantize: bool = True,
    *,
    eps: float = 1e-10,
    round_bf16: bool = False,
    out: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused inverse RoPE + block-scaled FP8 quantization.

    Args:
        o: Attention output [num_tokens, num_heads, head_dim] bf16.
        positions: Token positions [num_tokens] int64.
        cos_sin_cache: Precomputed [max_pos, rope_dim] with cos||sin.
        n_groups: Number of output groups.
        heads_per_group: Heads per group.
        nope_dim: Non-RoPE dimensions per head (default 448).
        rope_dim: RoPE dimensions per head (default 64).
        quant_group_size: FP8 quantization block size (default 128).
        tma_aligned_scales: Output INT32 packed UE8M0 for SM100 (True)
                            or FP32 for SM90 (False).
        quantize: Quantize the rotated output to FP8 and return its scales.
        eps: amax floor of a quant block (vLLM: 1e-10).
        round_bf16: Round the rotated value to bf16 before quantizing it.
        out: Optional [n_groups, num_tokens, heads_per_group * head_dim] output view.
        scale: Optional [n_groups, num_tokens, scale_inner] scale view with token stride 1
               and k stride align(num_tokens, 4).

    Returns:
        Rotated output in [T, G, D] and its FP8 scales. The scale tensor is
        empty when quantization is disabled.

    """
    num_tokens, num_heads, head_dim = o.shape
    assert num_heads == n_groups * heads_per_group
    assert head_dim == nope_dim + rope_dim
    assert head_dim % quant_group_size == 0
    assert rope_dim % 2 == 0
    assert cos_sin_cache.shape[-1] == rope_dim
    assert cos_sin_cache.dtype == torch.float32

    d = heads_per_group * head_dim
    num_scale_blocks = d // quant_group_size
    chunks_per_head = head_dim // quant_group_size

    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max

    tma_aligned_T = _tma_aligned_size(num_tokens, 4) if quantize else num_tokens
    if quantize and tma_aligned_scales:
        assert chunks_per_head % 4 == 0
        packed_sf_k = (num_scale_blocks + 3) // 4
        scale_inner = packed_sf_k
    elif quantize:
        scale_inner = num_scale_blocks
    else:
        scale_inner = 0

    scale_dtype = torch.int32 if tma_aligned_scales else torch.float32
    out_buf = out if out is not None else torch.empty(
        (n_groups, num_tokens, d),
        dtype=torch.float8_e4m3fn if quantize else o.dtype,
        device=o.device,
    )
    if not quantize:
        scale_buf = torch.empty(0, dtype=scale_dtype, device=o.device)
    elif scale is not None:
        assert scale.stride(1) == 1 and scale.stride(2) == tma_aligned_T
        scale_buf = scale
    else:
        scale_buf = torch.empty(
            n_groups * scale_inner * tma_aligned_T,
            dtype=scale_dtype,
            device=o.device,
        ).as_strided(
            (n_groups, num_tokens, scale_inner),
            (scale_inner * tma_aligned_T, 1, tma_aligned_T),
        )
    kernel[(tma_aligned_T, n_groups * heads_per_group)](
        o,
        positions,
        cos_sin_cache,
        out_buf,
        scale_buf,
        num_tokens,
        heads_per_group=heads_per_group,
        o_stride_token=o.stride(0),
        o_stride_head=o.stride(1),
        cache_stride_pos=cos_sin_cache.stride(0),
        out_stride_group=out_buf.stride(0),
        out_stride_token=out_buf.stride(1),
        scale_stride_group=scale_buf.stride(0) if quantize else 0,
        scale_stride_k=scale_buf.stride(2) if quantize else 0,
        fp8_max=fp8_max,
        eps=eps,
        QUANT_GROUP_SIZE=quant_group_size,
        CHUNKS_PER_HEAD=chunks_per_head,
        NOPE_DIM=nope_dim,
        HALF_ROPE=rope_dim // 2,
        QUANTIZE=quantize,
        TMA_ALIGNED_SCALES=tma_aligned_scales,
        launch_pdl=False,
        ROUND_BF16=round_bf16,
        num_stages=1,
        num_warps=1,
    )
    output = out_buf.transpose(0, 1)
    scales = scale_buf.transpose(0, 1) if quantize else scale_buf
    return output, scales

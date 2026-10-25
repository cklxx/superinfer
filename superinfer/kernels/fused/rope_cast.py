"""Triton per-head RMSNorm + RoPE + FP8 cast: the `rope_cast` role on SM90 (output side).

Off SM100, `V4AttentionBase` (deepinfer/model_executor/models/v4_modules/attn.py) runs outside
attention what FlashMLA's `fused_norm_rope_attn_rope_cast` folds into it:

- Q side, `_q_b_norm_rope`: per-head q-norm + RoPE, already one TileLang launch
  (`fused_norm_rope_hadamard_cast_store_kvcache`); this kernel is not registered there, since
  TileLang's is as fast or faster at decode sizes (docs/reports/opt-fuse.md);
- output side, `_wv_and_o_proj`: inverse RoPE (`conjugate=True`, tile-kernels `apply_rotary`) on
  the attention output, then `per_token_cast` of the flattened `[heads * head_dim]` row before
  `fp8_einsum`: two launches, which the `rope_cast` role makes one.

One program owns one (token, head) row. It loads the row once for the norm statistics, rotates the
RoPE columns against their partner column (re-read from L1, normalized in registers), rounds to bf16
where the unfused chain stores bf16, and either stores bf16 or quantizes in the same registers. A
quant group never crosses a head (`head_dim % group == 0`), so the per-head scales are exactly the
per-token scales of the flattened row.

Imports without torch or Triton; `norm_rope_cast` is defined only when Triton imports.
"""

from __future__ import annotations

from typing import Any

try:
    import triton
    import triton.language as tl

    from superinfer.kernels.fused._fp8 import e4m3_rne
except ImportError:  # the shared CPU venv: the build capability `triton_fused_small` stays absent
    triton = None

from superinfer.kernels.fused.norm_quant import AMAX_CLAMP, FP8_MAX, alloc_sf

Tensor = Any  # torch.Tensor; torch is imported inside the functions


def _chunk(head_dim: int, group: int) -> int:
    """Columns per tile row: the quant group, or for a bf16 output the widest power of two <= 128 dividing head_dim."""
    if group:
        return group
    chunk = 128
    while head_dim % chunk:
        chunk //= 2
    return chunk


if triton is not None:
    _FP8_MAX = tl.constexpr(FP8_MAX)
    _AMAX_CLAMP = tl.constexpr(AMAX_CLAMP)

    @triton.jit
    def _norm_rope_cast_kernel(
        x_ptr, w_ptr, pos_ptr, cs_ptr, y_ptr, q_ptr, sf_ptr,
        heads, eps,
        stride_xt, stride_xh, stride_cs, stride_yt, stride_yh, stride_q, stride_sr, stride_sg,
        D: tl.constexpr, ROT: tl.constexpr, OFFSET: tl.constexpr,
        NORM: tl.constexpr, ROPE: tl.constexpr, NEOX: tl.constexpr, CONJ: tl.constexpr,
        QUANT: tl.constexpr, ROUND: tl.constexpr, NG: tl.constexpr, G: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64) // heads
        head = tl.program_id(0).to(tl.int64) % heads
        groups = tl.arange(0, NG)
        cols = groups[:, None] * G + tl.arange(0, G)[None, :]
        mask = cols < D
        row = x_ptr + token * stride_xt + head * stride_xh
        x = tl.load(row + cols, mask=mask, other=0.0)
        if NORM:
            xf = x.to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(tl.sum(xf * xf, axis=1), axis=0) / D + eps)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = ((xf * rstd).to(x.dtype).to(tl.float32) * w).to(x.dtype)
        else:
            y = x
        if ROPE:
            half: tl.constexpr = ROT // 2
            r = cols - OFFSET
            in_rot = (r >= 0) & (r < ROT) & mask
            if NEOX:  # pairs (i, i + half); `first` is the lower one
                is_first = r < half
                k = tl.where(is_first, r, r - half)
                partner = tl.where(is_first, cols + half, cols - half)
            else:  # pairs (2i, 2i + 1)
                is_first = (r % 2) == 0
                k = r // 2
                partner = tl.where(is_first, cols + 1, cols - 1)
            pos = tl.load(pos_ptr + token).to(tl.int64)
            cos = tl.load(cs_ptr + pos * stride_cs + k, mask=in_rot, other=1.0)
            sin = tl.load(cs_ptr + pos * stride_cs + half + k, mask=in_rot, other=0.0)
            if CONJ:
                sin = -sin
            xp = tl.load(row + partner, mask=in_rot, other=0.0)
            if NORM:
                wp = tl.load(w_ptr + partner, mask=in_rot, other=0.0).to(tl.float32)
                yp = ((xp.to(tl.float32) * rstd).to(x.dtype).to(tl.float32) * wp).to(x.dtype)
            else:
                yp = xp
            yf = y.to(tl.float32)
            ypf = yp.to(tl.float32)
            # first' = first*cos - second*sin; second' = first*sin + second*cos
            rotated = tl.where(is_first, yf * cos - ypf * sin, ypf * sin + yf * cos)
            y = tl.where(in_rot, rotated.to(x.dtype), y)
        if QUANT:
            yf = y.to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(yf), axis=1), _AMAX_CLAMP)
            sf = tl.math.div_rn(amax, tl.full(amax.shape, _FP8_MAX, tl.float32))
            if ROUND:
                sf = ((sf.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
                inv = tl.math.div_rn(tl.full(sf.shape, 1.0, tl.float32), sf)
            else:
                inv = tl.math.div_rn(tl.full(amax.shape, _FP8_MAX, tl.float32), amax)
            q = e4m3_rne(tl.clamp(yf * inv[:, None], -_FP8_MAX, _FP8_MAX))
            tl.store(q_ptr + token * stride_q + head * D + cols, q, mask=mask)
            tl.store(sf_ptr + token * stride_sr + (head * (D // G) + groups) * stride_sg, sf, mask=groups * G < D)
        else:
            tl.store(y_ptr + token * stride_yt + head * stride_yh + cols, y, mask=mask)

    def norm_rope_cast(
        x: Tensor, positions: Tensor | None = None, cos_sin_cache: Tensor | None = None, *,
        norm_weight: Tensor | None = None, eps: float = 1e-6, offset: int | None = None,
        neox: bool = True, conjugate: bool = False, group: int = 0, round_sf: bool = True, col_major_sf: bool = True,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """`[tokens, heads, head_dim]` bf16 -> bf16 of the same shape (`group=0`), or
        (`[tokens, heads * head_dim]` e4m3fn, `[tokens, heads * head_dim // group]` fp32 sf).

        `cos_sin_cache` is `[max_position, rotary_dim]` fp32, cos then sin halves (`RopeArgs`); RoPE
        rotates `[offset, offset + rotary_dim)`, by default the last `rotary_dim` columns.
        """
        import torch

        assert x.ndim == 3 and x.dtype == torch.bfloat16 and x.stride(-1) == 1
        tokens, heads, head_dim = x.shape
        rope = cos_sin_cache is not None
        if norm_weight is not None:
            assert norm_weight.shape == (head_dim,) and norm_weight.dtype == x.dtype and norm_weight.is_contiguous()
        rot = cos_sin_cache.shape[1] if rope else 0
        if rope:
            assert positions is not None and positions.shape == (tokens,) and positions.is_contiguous()
            assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.stride(-1) == 1 and rot % 2 == 0
        offset = head_dim - rot if offset is None else offset
        assert 0 <= offset and offset + rot <= head_dim
        if group:
            assert head_dim % group == 0 and group & (group - 1) == 0
        chunk = _chunk(head_dim, group)
        y = None if group else torch.empty_like(x)
        q = torch.empty(tokens, heads * head_dim, dtype=torch.float8_e4m3fn, device=x.device) if group else None
        sf = alloc_sf(tokens, heads * head_dim // group, col_major_sf, x.device) if group else None
        _norm_rope_cast_kernel[(tokens * heads,)](
            x, norm_weight if norm_weight is not None else x, positions if rope else x, cos_sin_cache if rope else x,
            y if y is not None else x, q if q is not None else x, sf if sf is not None else x,
            heads, eps,
            x.stride(0), x.stride(1), cos_sin_cache.stride(0) if rope else 0,
            y.stride(0) if y is not None else 0, y.stride(1) if y is not None else 0,
            q.stride(0) if q is not None else 0, sf.stride(0) if sf is not None else 0, sf.stride(1) if sf is not None else 0,
            D=head_dim, ROT=rot, OFFSET=offset, NORM=norm_weight is not None, ROPE=rope, NEOX=neox, CONJ=conjugate,
            QUANT=bool(group), ROUND=round_sf, NG=triton.next_power_of_2(triton.cdiv(head_dim, chunk)), G=chunk,
            num_warps=4 if tokens * heads < 256 else 1,  # measured on SM89: one warp per row once rows fill the SMs
        )
        return y if not group else (q, sf)

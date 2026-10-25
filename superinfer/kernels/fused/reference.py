"""Float32 torch references for the fused small kernels, written as the unfused chains they replace.

Each reference is the composition DeepInfer runs today, op by op, with the semantics of the op it
stands for:

- `rmsnorm_fp8_quant_ref`: `tilelang_ops.norm.norm_ref` (residual add in bf16, fp32 statistics, bf16
  normalized value times bf16 weight) followed by `tile_kernels.quant.per_token_cast` with
  `fmt="e4m3"` and FP32 scales, as `tile-kernels==2.1.0` `tile_kernels/torch/cast.py` defines it:
  amax clamped to 1e-4, dequant scale amax/448, rounded up to a power of two when `round_sf`.
- `norm_rope_cast_ref`: `fused_norm_rope_hadamard_cast_store_kvcache_ref` without Hadamard or cache
  store (per-head RMSNorm, then `apply_rotary` on `[offset, offset + rotary_dim)` with fp32 cos/sin,
  result stored as bf16), then the same per-token cast over the flattened `[heads * head_dim]` row.
- `topk_remap_ref`: `deep_select.topk(..., sorted_index=True, idx_oob_fill_value=-1)` over the first
  `ends[row]` columns, then `flash_mla_utils.convert_kv_index_ref` through the block table;
  `topk_remap_np` is the same in numpy, the acceptance reference of the `index_topk` role.

Imports without torch: torch is imported inside the functions.
"""

from __future__ import annotations

from typing import Any

Tensor = Any  # torch.Tensor
FP8_MAX = 448.0
AMAX_CLAMP = 1e-4  # tile_kernels.config._DEFAULT_CLAMP_MIN_VALUES[("e4m3", False)]


def per_token_cast_ref(y: Tensor, group: int, round_sf: bool) -> tuple[Tensor, Tensor]:
    """`[rows, n]` bf16 -> (`[rows, n]` e4m3fn, `[rows, n // group]` fp32 dequant scales)."""
    import torch

    rows, n = y.shape
    blocks = y.float().view(rows, n // group, group)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=AMAX_CLAMP)
    sf = amax / torch.full_like(amax, FP8_MAX)
    if round_sf:
        sf = ((sf.view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
        inv = 1.0 / sf
    else:
        inv = torch.full_like(amax, FP8_MAX) / amax
    q = (blocks * inv).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(rows, n), sf.view(rows, n // group)


def rmsnorm_ref(x: Tensor, weight: Tensor, eps: float, residual: Tensor | None = None, out_scale: float = 1.0) -> tuple[Tensor, Tensor | None]:
    """(bf16 normalized `x [+ residual]`, the bf16 sum or None)."""
    import torch

    if residual is not None:
        x = x + residual
        residual = x
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight
    if out_scale != 1.0:
        y = (y.float() * out_scale).to(x.dtype)
    return y, residual


def rmsnorm_fp8_quant_ref(
    x: Tensor, weight: Tensor, eps: float, residual: Tensor | None = None, out_scale: float = 1.0,
    group: int = 128, round_sf: bool = True,
) -> tuple[Tensor, Tensor, Tensor | None]:
    y, residual = rmsnorm_ref(x, weight, eps, residual, out_scale)
    q, sf = per_token_cast_ref(y, group, round_sf)
    return q, sf, residual


def rope_ref(x: Tensor, positions: Tensor, cos_sin_cache: Tensor, offset: int, neox: bool, conjugate: bool) -> Tensor:
    """RoPE on `x[..., offset:offset + rotary_dim]` of `[tokens, heads, head_dim]` bf16; fp32 math, bf16 result."""
    rotary_dim = cos_sin_cache.shape[1]
    half = rotary_dim // 2
    cos = cos_sin_cache[positions.long(), :half].unsqueeze(1)
    sin = cos_sin_cache[positions.long(), half:].unsqueeze(1)
    if conjugate:
        sin = -sin
    out = x.clone()
    rot = x[..., offset:offset + rotary_dim].float()
    first, second = (rot[..., :half], rot[..., half:]) if neox else (rot[..., 0::2], rot[..., 1::2])
    a = first * cos - second * sin
    b = first * sin + second * cos
    view = out[..., offset:offset + rotary_dim]
    if neox:
        view[..., :half], view[..., half:] = a.to(x.dtype), b.to(x.dtype)
    else:
        view[..., 0::2], view[..., 1::2] = a.to(x.dtype), b.to(x.dtype)
    return out


def norm_rope_cast_ref(
    x: Tensor, positions: Tensor, cos_sin_cache: Tensor, *, norm_weight: Tensor | None = None, eps: float = 1e-6,
    offset: int | None = None, neox: bool = True, conjugate: bool = False, group: int = 0, round_sf: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """`[tokens, heads, head_dim]` bf16 -> bf16 of the same shape, or (`[tokens, heads * head_dim]` e4m3fn, fp32 sf)."""
    tokens, heads, head_dim = x.shape
    y = x if norm_weight is None else rmsnorm_ref(x, norm_weight, eps)[0]
    offset = head_dim - cos_sin_cache.shape[1] if offset is None else offset
    y = rope_ref(y, positions, cos_sin_cache, offset, neox, conjugate)
    if not group:
        return y
    return per_token_cast_ref(y.reshape(tokens, heads * head_dim), group, round_sf)


def topk_ref(scores: Tensor, k: int, ends: Tensor) -> Tensor:
    """`[rows, width]` fp32 -> `[rows, k]` int32: the top-`min(k, end)` columns of `[0, end)`, ascending, -1 padded."""
    import torch

    rows, width = scores.shape
    out = torch.full((rows, k), -1, dtype=torch.int32, device=scores.device)
    for row in range(rows):
        end = min(int(ends[row]), width)
        take = min(k, end)
        if take > 0:
            out[row, :take] = scores[row, :end].float().topk(take).indices.sort().values.to(torch.int32)
    return out


def remap_ref(indices: Tensor, block_tables: Tensor, block_size: int) -> Tensor:
    """Logical token ids -> physical slots `block_tables[row, i // block_size] * block_size + i % block_size`; -1 stays -1."""
    import torch

    valid = indices >= 0
    safe = indices.clamp(min=0).long()
    physical = block_tables.gather(1, safe // block_size).long() * block_size + safe % block_size
    return torch.where(valid, physical, -1).to(torch.int32)


def topk_remap_ref(scores: Tensor, k: int, ends: Tensor, block_tables: Tensor | None = None, block_size: int = 0) -> Tensor:
    indices = topk_ref(scores, k, ends)
    return indices if block_tables is None else remap_ref(indices, block_tables, block_size)


def topk_remap_np(scores: Any, k: int, ends: Any, block_tables: Any = None, block_size: int = 0) -> Any:
    """numpy `topk_remap_ref`: `[rows, width]` float32 -> `[rows, k]` int32, each row's selected slots ascending,
    -1 in `[min(k, end), k)`. A kernel output matches it when its rows, sorted, are equal (the set is unique for
    distinct scores)."""
    import numpy as np

    rows, width = scores.shape
    out = np.full((rows, k), -1, dtype=np.int32)
    for row in range(rows):
        end = min(int(ends[row]), width)
        take = min(k, end)
        if take <= 0:
            continue
        ids = np.argsort(-scores[row, :end], kind="stable")[:take]
        if block_tables is not None:
            ids = block_tables[row, ids // block_size].astype(np.int64) * block_size + ids % block_size
        out[row, :take] = np.sort(ids)
    return out

"""Triton residual-add + RMSNorm + FP8 per-token-group quant (measured, not registered: see __init__).

Unfused, the bf16 normalized row is written and read back to cast it: `norm` then `per_token_cast`.
DeepInfer's SM90 path does not run that pair: its TileLang `norm` (`tilelang_ops/norm.py`, called by
`RMSNorm.forward` from `_hc_pre` and `q_a_norm`) already fuses residual + norm + cast in one launch,
which is why this kernel is measured but not registered. Fused here, a row (or, for a non-power-of-two
row at small batch, a 1024-column slice of it, each program re-reading the row's mean square) adds
the residual, takes the fp32 mean square, rounds the normalized value to bf16 exactly as the unfused
chain stores it, and quantizes that bf16 value in registers.
Output and scales are those of `tile_kernels.quant.per_token_cast(fmt="e4m3")` with FP32 scales,
row-major or TMA-aligned column-major (`get_fp8_cast_params` on SM90).

The same kernel with `NORM` or `QUANT` off is the one-op-per-launch baseline `bench/small` compares
against. Imports without torch or Triton; `rmsnorm_fp8_quant` is defined only when Triton imports.
"""

from __future__ import annotations

from typing import Any

try:
    import triton
    import triton.language as tl

    from superinfer.kernels.fused._fp8 import e4m3_rne
except ImportError:  # the shared CPU venv: the build capability `triton_fused_small` stays absent
    triton = None

Tensor = Any  # torch.Tensor; torch is imported inside the functions
FP8_MAX = 448.0
AMAX_CLAMP = 1e-4


def _tile(rows: int, n: int, group: int, sms: int) -> tuple[int, int, int]:
    """(groups per program, columns per group, programs per row). A group is the quant group, or for a
    bf16 output the widest power of two <= 128 dividing n. One program owns a row, its groups padded to
    a power of two, unless n is wider than 2048 and not a power of two and the split still fits the
    SMs: then each program takes the widest power-of-two count of groups <= 8 dividing the row (a
    5120 row: 5 programs of 1024 columns, no padding). Measured on SM89, docs/reports/opt-fuse.md."""
    if not group:
        group = 128
        while n % group:
            group //= 2
    groups = 8
    while (n // group) % groups:
        groups //= 2
    split = n // (groups * group)
    if n <= 2048 or n & (n - 1) == 0 or split == 1 or rows * split > sms:
        return triton.next_power_of_2(n // group), group, 1
    return groups, group, split


def _warps(n: int, split: int) -> int:
    return 8 if split > 1 else 8 if n <= 2048 else 16


def alloc_sf(rows: int, groups: int, col_major: bool, device: Any) -> Tensor:
    """FP32 scales `[rows, groups]`; column-major pads each column to 4 rows (TMA alignment, as tile_kernels)."""
    import torch

    if not col_major:
        return torch.empty(rows, groups, dtype=torch.float32, device=device)
    return torch.empty(groups, (rows + 3) // 4 * 4, dtype=torch.float32, device=device).mT[:rows]


if triton is not None:
    _FP8_MAX = tl.constexpr(FP8_MAX)
    _AMAX_CLAMP = tl.constexpr(AMAX_CLAMP)

    @triton.jit
    def _norm_quant_kernel(
        x_ptr, res_ptr, w_ptr, res_out_ptr, y_ptr, q_ptr, sf_ptr,
        n, eps, out_scale,
        stride_x, stride_r, stride_ro, stride_y, stride_q, stride_sr, stride_sg,
        NORM: tl.constexpr, QUANT: tl.constexpr, HAS_RES: tl.constexpr, HAS_SCALE: tl.constexpr,
        ROUND: tl.constexpr, STORE_Y: tl.constexpr, NG: tl.constexpr, G: tl.constexpr, SPLIT: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        groups = tl.program_id(1) * NG + tl.arange(0, NG)  # this program's slice of the row
        cols = groups[:, None] * G + tl.arange(0, G)[None, :]
        mask = cols < n
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
        if NORM:
            if HAS_RES:  # the sum is rounded to bf16 first, as `x + residual` in x.dtype
                x = (x.to(tl.float32) + tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)).to(x.dtype)
                tl.store(res_out_ptr + row * stride_ro + cols, x, mask=mask)
            if SPLIT:  # every program of the row takes the mean square of the whole row (re-read from L2)
                full = tl.arange(0, BLOCK_N)
                whole = tl.load(x_ptr + row * stride_x + full, mask=full < n, other=0.0)
                if HAS_RES:
                    whole = (whole.to(tl.float32) + tl.load(res_ptr + row * stride_r + full, mask=full < n, other=0.0).to(tl.float32)).to(x.dtype)
                wf = whole.to(tl.float32)
                rstd = tl.math.rsqrt(tl.sum(wf * wf, axis=0) / n + eps)
            else:
                xf = x.to(tl.float32)
                rstd = tl.math.rsqrt(tl.sum(tl.sum(xf * xf, axis=1), axis=0) / n + eps)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = ((x.to(tl.float32) * rstd).to(x.dtype).to(tl.float32) * w).to(x.dtype)
            if HAS_SCALE:
                y = (y.to(tl.float32) * out_scale).to(x.dtype)
        else:
            y = x
        if QUANT:
            yf = y.to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(yf), axis=1), _AMAX_CLAMP)
            sf = tl.math.div_rn(amax, tl.full(amax.shape, _FP8_MAX, tl.float32))
            if ROUND:  # round the dequant scale up to a power of two (UE8M0-representable)
                sf = ((sf.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
                inv = tl.math.div_rn(tl.full(sf.shape, 1.0, tl.float32), sf)
            else:
                inv = tl.math.div_rn(tl.full(amax.shape, _FP8_MAX, tl.float32), amax)
            q = e4m3_rne(tl.clamp(yf * inv[:, None], -_FP8_MAX, _FP8_MAX))
            tl.store(q_ptr + row * stride_q + cols, q, mask=mask)
            tl.store(sf_ptr + row * stride_sr + groups * stride_sg, sf, mask=groups * G < n)
        if STORE_Y:  # the bf16 result: the norm alone, or `return_bf16` next to the FP8 one
            tl.store(y_ptr + row * stride_y + cols, y, mask=mask)

    def _launch(x: Tensor, *, weight: Tensor | None, eps: float, residual: Tensor | None, out_scale: float,
                group: int, round_sf: bool, col_major_sf: bool, return_bf16: bool = False) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        import torch

        assert x.ndim == 2 and x.stride(-1) == 1 and x.dtype == torch.bfloat16
        rows, n = x.shape
        norm = weight is not None
        if norm:
            assert weight.shape == (n,) and weight.dtype == x.dtype and weight.is_contiguous()
        if residual is not None:
            assert norm and residual.shape == x.shape and residual.dtype == x.dtype and residual.stride(-1) == 1
        if group:
            assert n % group == 0 and group & (group - 1) == 0
        groups, width, tiles = _tile(rows, n, group, torch.cuda.get_device_properties(x.device).multi_processor_count)
        res_out = torch.empty_like(residual) if residual is not None else None
        y = torch.empty_like(x) if not group or return_bf16 else None
        q = torch.empty(rows, n, dtype=torch.float8_e4m3fn, device=x.device) if group else None
        sf = alloc_sf(rows, n // group, col_major_sf, x.device) if group else None
        dummy = x
        _norm_quant_kernel[(rows, tiles)](
            x, residual if residual is not None else dummy, weight if norm else dummy,
            res_out if res_out is not None else dummy, y if y is not None else dummy,
            q if q is not None else dummy, sf if sf is not None else dummy,
            n, eps, out_scale,
            x.stride(0), residual.stride(0) if residual is not None else 0, res_out.stride(0) if res_out is not None else 0,
            y.stride(0) if y is not None else 0, q.stride(0) if q is not None else 0,
            sf.stride(0) if sf is not None else 0, sf.stride(1) if sf is not None else 0,
            NORM=norm, QUANT=bool(group), HAS_RES=residual is not None, HAS_SCALE=out_scale != 1.0, ROUND=round_sf,
            STORE_Y=y is not None,
            NG=groups, G=width, SPLIT=tiles > 1, BLOCK_N=triton.next_power_of_2(n), num_warps=_warps(n, tiles),
        )
        return y, q, sf, res_out

    def rmsnorm_fp8_quant(
        x: Tensor, weight: Tensor, eps: float, residual: Tensor | None = None, out_scale: float = 1.0,
        group: int = 128, round_sf: bool = True, col_major_sf: bool = True, return_bf16: bool = False,
    ) -> Any:
        """`[rows, n]` bf16 -> `(fp8, sf)`, nested as `tilelang_ops.norm.norm` returns it: `((fp8, sf), bf16)`
        with `return_bf16`, then `(that, x + residual)` with a residual."""
        y, q, sf, res_out = _launch(x, weight=weight, eps=eps, residual=residual, out_scale=out_scale,
                                    group=group, round_sf=round_sf, col_major_sf=col_major_sf, return_bf16=return_bf16)
        out = ((q, sf), y) if return_bf16 else (q, sf)
        return out if residual is None else (out, res_out)

    def rmsnorm(x: Tensor, weight: Tensor, eps: float, residual: Tensor | None = None, out_scale: float = 1.0) -> tuple[Tensor, Tensor | None]:
        """The norm alone, one launch: the first half of the unfused baseline."""
        y, _, _, res_out = _launch(x, weight=weight, eps=eps, residual=residual, out_scale=out_scale,
                                   group=0, round_sf=True, col_major_sf=False)
        return y, res_out

    def fp8_quant(y: Tensor, group: int = 128, round_sf: bool = True, col_major_sf: bool = True) -> tuple[Tensor, Tensor]:
        """The per-token cast alone, one launch: the second half of the unfused baseline."""
        _, q, sf, _ = _launch(y, weight=None, eps=0.0, residual=None, out_scale=1.0,
                              group=group, round_sf=round_sf, col_major_sf=col_major_sf)
        return q, sf

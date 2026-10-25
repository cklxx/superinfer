"""Residual + RMSNorm + FP8 per-token-group quant (`norm_quant`), before and after fusion.

Shapes mirror the calls V4.1's SM90 decode makes (`q_a_norm`, `_hc_pre` with `return_bf16`) plus a
residual sweep. Impls: `torch` (the chain as torch ops, which is also the reference), `tilelang`
(DeepInfer's TileLang `norm` with the FP8 cast fused: what `RMSNorm.forward` runs today), `unfused`
(one Triton launch per op: norm, then the cast) and `fused` (`rmsnorm_fp8_quant`). Error: the
dequantized output against the torch chain's. The kernel is not registered (see superinfer/kernels/fused).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _runner import FP8_STEP, TILELANG, Op, deepinfer_ops, dequant, main, scaled_max_error  # noqa: E402

from superinfer.kernels.fused.norm_quant import fp8_quant, rmsnorm, rmsnorm_fp8_quant  # noqa: E402
from superinfer.kernels.fused.reference import rmsnorm_fp8_quant_ref  # noqa: E402

# (call site, hidden, residual, return_bf16): the two calls V4.1's SM90 decode makes, plus a residual sweep
CALLS = (
    ("q_a_norm", 1280, False, False),  # attn.py: q_b_proj(q_a_norm(q_a)), q_lora_rank 1280
    ("hc_pre", 5120, False, True),  # hc.py `_hc_pre`: layer_norm(layer_input, return_bf16=True), hidden 5120
    ("residual", 4096, True, False),
)
GROUP = 128  # SM90 FP8 granularity: FP32 scales per 128 columns (absorb_einsum / linear recipe)
EPS = 1e-6


def make(s, dev):
    hidden = s["hidden"]
    return {"x": torch.randn(s["tokens"], hidden, device=dev).bfloat16(),
            "residual": torch.randn(s["tokens"], hidden, device=dev).bfloat16() if s["residual"] else None,
            "weight": (torch.randn(hidden, device=dev) * 0.1 + 1).bfloat16(), "bf16": s["return_bf16"]}


def fp8_of(out, residual, bf16):
    """The (fp8, sf) pair inside `norm`'s nested return."""
    if residual is not None:
        out = out[0]
    return out[0] if bf16 else out


def norm_quant_torch(x, residual, weight, bf16):
    return rmsnorm_fp8_quant_ref(x, weight, EPS, residual, group=GROUP)[:2]


def norm_quant_unfused(x, residual, weight, bf16):
    return fp8_quant(rmsnorm(x, weight, EPS, residual)[0], GROUP)


def norm_quant_fused(x, residual, weight, bf16):
    return fp8_of(rmsnorm_fp8_quant(x, weight, EPS, residual, group=GROUP, return_bf16=bf16), residual, bf16)


def norm_quant_tilelang(x, residual, weight, bf16):
    return fp8_of(deepinfer_ops().norm(x, weight, residual=residual, eps=EPS, fmt="e4m3", num_per_channels=GROUP,
                                       round_sf=True, use_tma_aligned_col_major_sf=True, use_packed_ue8m0=False,
                                       return_bf16=bf16), residual, bf16)


OP = Op(
    name="fused_norm_quant",
    shapes=[{"site": site, "hidden": h, "residual": r, "return_bf16": b, "tokens": t} for site, h, r, b in CALLS
            for t in (1, 8, 32)],
    make=make,
    reference=norm_quant_torch,
    impls={"torch": norm_quant_torch, **({"tilelang": norm_quant_tilelang} if TILELANG else {}),
           "unfused": norm_quant_unfused, "fused": norm_quant_fused},
    tol=FP8_STEP,
    # read bf16 x (+ residual) + weight; write fp8 + scales (+ the bf16 sum / bf16 copy)
    bytes=lambda s: s["tokens"] * s["hidden"] * (2 + 1 + (4 if s["residual"] else 0) + (2 if s["return_bf16"] else 0))
    + s["hidden"] * 2 + s["tokens"] * s["hidden"] // GROUP * 4,
    error=lambda out, ref, inputs: scaled_max_error(dequant(*out, GROUP), dequant(*ref, GROUP)),
    cuda_only=frozenset({"tilelang", "unfused", "fused"}),
)

if __name__ == "__main__":
    sys.exit(main(OP))

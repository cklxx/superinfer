"""Per-head q-norm + RoPE, and inverse RoPE + FP8 cast: the `rope_cast` role before and after fusion.

Two chains of `V4AttentionBase` off SM100, at V4.1's 64 heads x 512 (RoPE on the last 64 columns):

- `q`: q-norm then RoPE, bf16 out (`_q_b_norm_rope`; not registered, measured against TileLang's Q kernel);
- `out`: inverse RoPE then per_token_cast, group 128 (`_wv_and_o_proj`, the registered `rope_cast`);

plus the `out` sweep over head_dim {64, 128, 192}. Impls: `torch` (the chain as torch ops, which is also the
reference), `tilelang` (what DeepInfer runs today: `fused_norm_rope_hadamard_cast_store_kvcache` for `q`,
already one launch; tile-kernels `apply_rotary` then `per_token_cast` for `out`), `unfused` (one Triton
launch per op) and `fused` (the in-tree `norm_rope_cast_triton`; the shipped vLLM kernel is measured by
bench/small/rope_cast.py). FP8 outputs are compared dequantized.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _runner import BF16_OUT, FP8_STEP, TILELANG, Op, deepinfer_ops, dequant, main, scaled_max_error  # noqa: E402

from superinfer.kernels.fused.reference import norm_rope_cast_ref  # noqa: E402
from superinfer.kernels.fused.rope_cast import norm_rope_cast_triton as norm_rope_cast  # noqa: E402

ROTARY = 64
MAX_POSITION = 65536
EPS = 1e-6


def _kw(chain, weight, group):
    # the q chain normalizes but does not cast; the out chain rotates back then casts
    return dict(norm_weight=weight, eps=EPS) if chain == "q" else dict(conjugate=True, group=group)


def make(s, dev):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, ROTARY, 2, device=dev).float() / ROTARY))
    freqs = torch.outer(torch.arange(MAX_POSITION, device=dev).float(), inv_freq)
    head_dim = s["head_dim"]
    return {"x": torch.randn(s["tokens"], s["heads"], head_dim, device=dev).bfloat16(),
            "positions": torch.randint(0, MAX_POSITION, (s["tokens"],), device=dev, dtype=torch.int64),
            "cache": torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous(),
            "weight": (torch.randn(head_dim, device=dev) * 0.1 + 1).bfloat16(),
            "chain": s["chain"], "group": 128 if head_dim % 128 == 0 else 64}


def chain_torch(x, positions, cache, weight, chain, group):
    return norm_rope_cast_ref(x, positions, cache, **_kw(chain, weight, group))


def chain_unfused(x, positions, cache, weight, chain, group):
    if chain == "q":
        y = norm_rope_cast(x, norm_weight=weight, eps=EPS)
        return norm_rope_cast(y, positions=positions, cos_sin_cache=cache)
    y = norm_rope_cast(x, positions=positions, cos_sin_cache=cache, conjugate=True)
    return norm_rope_cast(y, group=group)


def chain_fused(x, positions, cache, weight, chain, group):
    return norm_rope_cast(x, positions=positions, cos_sin_cache=cache, **_kw(chain, weight, group))


def chain_tilelang(x, positions, cache, weight, chain, group):
    ops = deepinfer_ops()
    if chain == "q":
        return ops.fused_transform(x, norm_args=ops.NormArgs(weight, EPS), rope_args=ops.RopeArgs(
            positions, cache, ROTARY, True, offset=x.shape[-1] - ROTARY))
    # in place, as `_wv_and_o_proj` rotates the context
    ops.apply_rotary(x[..., -ROTARY:], cache, None, positions=positions, interleaved=False, conjugate=True)
    return ops.per_token_cast(x.view(x.shape[0], -1), "e4m3", num_per_channels=group, round_sf=True,
                              use_tma_aligned_col_major_sf=True, use_packed_ue8m0=False)


def error(out, ref, inputs):
    if inputs["chain"] == "q":
        return scaled_max_error(out, ref)
    return scaled_max_error(dequant(*out, inputs["group"]), dequant(*ref, inputs["group"]))


def _bytes(s):
    n = s["tokens"] * s["heads"] * s["head_dim"]
    out = n * 2 if s["chain"] == "q" else n + n // (128 if s["head_dim"] % 128 == 0 else 64) * 4
    return n * 2 + out + s["tokens"] * ROTARY * 4


OP = Op(
    name="fused_rope_cast",
    shapes=[{"chain": c, "tokens": t, "heads": 64, "head_dim": 512} for t in (1, 8, 32) for c in ("q", "out")]
    + [{"chain": "out", "tokens": t, "heads": 64, "head_dim": d} for d in (64, 128, 192) for t in (1, 32)],
    make=make,
    reference=chain_torch,
    impls={"torch": chain_torch, **({"tilelang": chain_tilelang} if TILELANG else {}), "unfused": chain_unfused,
           "fused": chain_fused},
    tol=lambda s: BF16_OUT if s["chain"] == "q" else FP8_STEP,
    bytes=_bytes,
    error=error,
    cuda_only=frozenset({"tilelang", "unfused", "fused"}),
)

if __name__ == "__main__":
    sys.exit(main(OP))

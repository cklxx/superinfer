"""Microbench: residual + RMSNorm + FP8 per-token-group quant (`norm_quant` role), before and after fusion.

Cases mirror the calls V4.1's SM90 decode makes (`q_a_norm`, `_hc_pre` with `return_bf16`) plus a
residual sweep. Variants: `torch` (the chain as torch ops), `tilelang` (DeepInfer's TileLang `norm`
with the FP8 cast fused: what `RMSNorm.forward` runs today), `unfused` (one Triton launch per op:
norm, then the cast) and `fused` (`rmsnorm_fp8_quant`). Error: dequantized output against the
torch chain's, scaled by its max. The kernel is not registered (see superinfer/kernels/fused).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import _runner  # noqa: E402

# (call site, hidden, residual, return_bf16): the two calls V4.1's SM90 decode makes, plus a residual sweep
CALLS = (
    ("q_a_norm", 1280, False, False),  # attn.py: q_b_proj(q_a_norm(q_a)), q_lora_rank 1280
    ("hc_pre", 5120, False, True),  # hc.py `_hc_pre`: layer_norm(layer_input, return_bf16=True), hidden 5120
    ("residual", 4096, True, False),
)
TOKENS = (1, 8, 32)
GROUP = 128  # SM90 FP8 granularity: FP32 scales per 128 columns (absorb_einsum / linear recipe)


def fp8_of(out, residual: bool, bf16: bool):
    """The (fp8, sf) pair inside `norm`'s nested return."""
    if residual:
        out = out[0]
    return out[0] if bf16 else out


def run(reps: int) -> list[_runner.Row]:
    import torch

    from superinfer.kernels.fused.norm_quant import fp8_quant, rmsnorm, rmsnorm_fp8_quant
    from superinfer.kernels.fused.reference import rmsnorm_fp8_quant_ref

    ops = _runner.deepinfer_ops()
    torch.manual_seed(0)
    rows = []
    eps = 1e-6
    for site, hidden, has_residual, bf16 in CALLS:
        for tokens in TOKENS:
            x = torch.randn(tokens, hidden, device="cuda").bfloat16()
            residual = torch.randn(tokens, hidden, device="cuda").bfloat16() if has_residual else None
            weight = (torch.randn(hidden, device="cuda") * 0.1 + 1).bfloat16()
            q_ref, sf_ref, _ = rmsnorm_fp8_quant_ref(x, weight, eps, residual, group=GROUP)
            ref = _runner.dequant(q_ref, sf_ref, GROUP)

            def unfused(x=x, weight=weight, residual=residual):
                y, _ = rmsnorm(x, weight, eps, residual)
                return fp8_quant(y, GROUP)

            variants = {
                "torch": (lambda x=x, weight=weight, residual=residual: rmsnorm_fp8_quant_ref(x, weight, eps, residual, group=GROUP),
                          lambda out: out[:2]),
                "unfused": (unfused, lambda out: out),
                "fused": (lambda x=x, weight=weight, residual=residual: rmsnorm_fp8_quant(
                    x, weight, eps, residual, group=GROUP, return_bf16=bf16), lambda out: fp8_of(out, has_residual, bf16)),
            }
            if ops is not None:
                def tilelang(x=x, weight=weight, residual=residual, bf16=bf16):
                    return ops.norm(x, weight, residual=residual, eps=eps, fmt="e4m3", num_per_channels=GROUP, round_sf=True,
                                    use_tma_aligned_col_major_sf=True, use_packed_ue8m0=False, return_bf16=bf16)

                variants = {"torch": variants["torch"], "tilelang": (tilelang, lambda out: fp8_of(out, has_residual, bf16)),
                            **{k: v for k, v in variants.items() if k != "torch"}}
            # bytes the fusion keeps off DRAM: the bf16 row written by the norm and read back by the cast
            saved = 0 if bf16 else 2 * tokens * hidden * 2
            for name, (fn, pick) in variants.items():
                error = _runner.scaled_error(_runner.dequant(*pick(fn()), GROUP), ref)
                rows.append(_runner.measure(f"{site} h{hidden} t{tokens}", name, fn, error, reps, site=site,
                                            hidden=hidden, tokens=tokens, residual=has_residual, return_bf16=bf16, bytes_saved=saved))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=200)
    args = parser.parse_args(argv)
    rows = run(args.reps)
    print(_runner.table("norm_quant: residual + RMSNorm + FP8 per-token-group quant (group 128)", rows))
    print(f"\nwrote {_runner.write('norm_quant', rows, {'group': GROUP})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

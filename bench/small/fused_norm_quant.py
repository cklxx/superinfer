"""Microbench: residual + RMSNorm + FP8 per-token-group quant (`norm_quant` role), before and after fusion.

Variants per shape: `torch` (the chain as torch ops), `tilelang` (DeepInfer's TileLang `norm` with
the FP8 cast fused, what `RMSNorm.forward` runs today when tile-kernels imports), `unfused` (one
Triton launch per op: norm with residual, then the cast) and `fused` (`rmsnorm_fp8_quant`). Error:
dequantized output against the torch chain's, scaled by its max.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import _runner  # noqa: E402

HIDDEN = (1280, 4096, 5120)  # q_lora_rank (q_a_norm), the sweep's 4096, hidden_size (attn/ffn norm) of V4.1
TOKENS = (1, 8, 32)
GROUP = 128  # SM90 FP8 granularity: FP32 scales per 128 columns (absorb_einsum / linear recipe)


def run(reps: int) -> list[_runner.Row]:
    import torch

    from superinfer.kernels.fused.norm_quant import fp8_quant, rmsnorm, rmsnorm_fp8_quant
    from superinfer.kernels.fused.reference import rmsnorm_fp8_quant_ref

    ops = _runner.deepinfer_ops()
    torch.manual_seed(0)
    rows = []
    for hidden in HIDDEN:
        for tokens in TOKENS:
            x = torch.randn(tokens, hidden, device="cuda").bfloat16()
            residual = torch.randn(tokens, hidden, device="cuda").bfloat16()
            weight = (torch.randn(hidden, device="cuda") * 0.1 + 1).bfloat16()
            eps = 1e-6
            q_ref, sf_ref, _ = rmsnorm_fp8_quant_ref(x, weight, eps, residual, group=GROUP)
            ref = _runner.dequant(q_ref, sf_ref, GROUP)

            def unfused():
                y, res = rmsnorm(x, weight, eps, residual)
                return fp8_quant(y, GROUP), res

            variants = {
                "torch": lambda: rmsnorm_fp8_quant_ref(x, weight, eps, residual, group=GROUP),
                "unfused": unfused,
                "fused": lambda: rmsnorm_fp8_quant(x, weight, eps, residual, group=GROUP),
            }
            outputs = {
                "torch": (q_ref, sf_ref),
                "unfused": unfused()[0],
                "fused": rmsnorm_fp8_quant(x, weight, eps, residual, group=GROUP)[0],
            }
            if ops is not None:
                def tilelang(x=x, weight=weight, residual=residual):
                    return ops.norm(x, weight, residual=residual, eps=eps, fmt="e4m3", num_per_channels=GROUP,
                                    round_sf=True, use_tma_aligned_col_major_sf=True, use_packed_ue8m0=False)

                variants = {"torch": variants["torch"], "tilelang": tilelang, **{k: v for k, v in variants.items() if k != "torch"}}
                outputs["tilelang"] = tilelang()[0]
            # bytes the fusion keeps off DRAM: the bf16 row written by the norm and read back by the cast
            saved = 2 * tokens * hidden * 2
            for name, fn in variants.items():
                q, sf = outputs[name]
                error = _runner.scaled_error(_runner.dequant(q, sf, GROUP), ref)
                rows.append(_runner.measure(f"h{hidden} t{tokens}", name, fn, error, reps,
                                            hidden=hidden, tokens=tokens, bytes_saved=saved))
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

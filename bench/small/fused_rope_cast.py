"""Microbench: per-head q-norm + RoPE (+ FP8 cast) (`norm_rope_cast` role), before and after fusion.

Two chains of `V4AttentionBase` off SM100, at V4.1's 64 heads x 512 (RoPE on the last 64 columns):

- `q`: q-norm then RoPE, bf16 out (`_q_b_norm_rope`);
- `out`: inverse RoPE then per_token_cast, group 128 (`_wv_and_o_proj`);

plus the RoPE + cast sweep over head_dim {64, 128, 192}. Variants: `torch` (the chain as torch ops),
`tilelang` (what DeepInfer runs today: `fused_norm_rope_hadamard_cast_store_kvcache` for `q`, already
one launch; tile-kernels `apply_rotary` then `per_token_cast` for `out`), `unfused` (one Triton
launch per op) and `fused` (`norm_rope_cast`). Error is scaled against the
torch chain (dequantized for FP8 outputs).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import _runner  # noqa: E402

GROUP = 128
ROTARY = 64
MAX_POSITION = 65536


def cos_sin_cache(rotary_dim: int, max_position: int = MAX_POSITION):
    import torch

    inv_freq = 1.0 / (10000 ** (torch.arange(0, rotary_dim, 2, device="cuda").float() / rotary_dim))
    freqs = torch.outer(torch.arange(max_position, device="cuda").float(), inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


def cases():
    for tokens in (1, 8, 32):
        yield "q", tokens, 64, 512
        yield "out", tokens, 64, 512
    for head_dim in (64, 128, 192):
        for tokens in (1, 32):
            yield "out", tokens, 64, head_dim


def run(reps: int) -> list[_runner.Row]:
    import torch

    from superinfer.kernels.fused.reference import norm_rope_cast_ref
    from superinfer.kernels.fused.rope_cast import norm_rope_cast

    ops = _runner.deepinfer_ops()
    torch.manual_seed(0)
    cache = cos_sin_cache(ROTARY)
    rows = []
    for chain, tokens, heads, head_dim in cases():
        x = torch.randn(tokens, heads, head_dim, device="cuda").bfloat16()
        positions = torch.randint(0, MAX_POSITION, (tokens,), device="cuda", dtype=torch.int64)
        weight = (torch.randn(head_dim, device="cuda") * 0.1 + 1).bfloat16()
        group = GROUP if head_dim % GROUP == 0 else 64
        if chain == "q":
            kw = dict(norm_weight=weight, eps=1e-6)
            steps = [dict(norm_weight=weight, eps=1e-6), dict(positions=positions, cos_sin_cache=cache)]
        else:
            kw = dict(conjugate=True, group=group)
            steps = [dict(positions=positions, cos_sin_cache=cache, conjugate=True), dict(group=group)]
        # the q chain normalizes but does not cast; the out chain rotates back then casts
        full = dict(positions=positions, cos_sin_cache=cache, **kw)
        ref = norm_rope_cast_ref(x, positions, cache, **kw)
        ref_value = ref if chain == "q" else _runner.dequant(*ref, group)

        def unfused(steps=steps, x=x):
            y = x
            for step in steps:
                y = norm_rope_cast(y, **step)
            return y

        def value(out, group=group, chain=chain):
            return out if chain == "q" else _runner.dequant(*out, group)

        variants = {
            "torch": lambda x=x, positions=positions, kw=kw: norm_rope_cast_ref(x, positions, cache, **kw),
            "unfused": unfused,
            "fused": lambda x=x, full=full: norm_rope_cast(x, **full),
        }
        if ops is not None:
            if chain == "q":
                def tilelang(x=x, positions=positions, weight=weight, head_dim=head_dim):
                    return ops.fused_transform(x, norm_args=ops.NormArgs(weight, 1e-6), rope_args=ops.RopeArgs(
                        positions, cache, ROTARY, True, offset=head_dim - ROTARY))
            else:
                scratch = x.clone()

                def tilelang(scratch=scratch, positions=positions, group=group, tokens=tokens):
                    # in place, as `_wv_and_o_proj` rotates the context; the first call (the error check) sees x
                    ops.apply_rotary(scratch[..., -ROTARY:], cache, None, positions=positions, interleaved=False, conjugate=True)
                    return ops.per_token_cast(scratch.view(tokens, -1), "e4m3", num_per_channels=group, round_sf=True,
                                              use_tma_aligned_col_major_sf=True, use_packed_ue8m0=False)
            variants = {"torch": variants["torch"], "tilelang": tilelang, **{k: v for k, v in variants.items() if k != "torch"}}
        saved = 2 * tokens * heads * head_dim * 2  # the bf16 intermediate written and read back
        for name, fn in variants.items():
            error = _runner.scaled_error(value(fn()), ref_value)
            rows.append(_runner.measure(f"{chain} t{tokens} {heads}x{head_dim}", name, fn, error, reps,
                                        chain=chain, tokens=tokens, heads=heads, head_dim=head_dim, bytes_saved=saved))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=200)
    args = parser.parse_args(argv)
    rows = run(args.reps)
    print(_runner.table("norm_rope_cast: q-norm + RoPE (q), inverse RoPE + FP8 cast (out)", rows))
    print(f"\nwrote {_runner.write('norm_rope_cast', rows, {'group': GROUP, 'rotary_dim': ROTARY})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

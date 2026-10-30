# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay-seam oracle for the DSV4.1 mHC + all-reduce seam on a captured
two-layer trajectory (persistent-pipeline capture, one file per rank, layer
and step).

Each captured seam holds every TP rank's local partial ``x`` and the
replicated mHC state. The replay combines the four partials in the reference
reduction order (FP32 sum of ranks 0..3, one BF16 rounding, as the fused
Lamport all-reduce does), then redoes the fused kernel's local math (post-mix
of the hc streams, pre-mix collapse, RMSNorm) and the next mixes (FP64
reference of the prenorm GEMM + Sinkhorn). It compares against what every
rank captured:

- residual streams and the normalized layer input: bitwise (counted per
  element, with the largest BF16 ulp distance);
- next post / comb / pre mixes: the captured ones come from stock TF32, so
  their max abs vs FP64 is printed as the bar a candidate must meet
  (``mhc_stats_ref.py``'s rule), with a loose ``--mix-tol`` sanity bound.

    python superinfer/bench/mhc_seam_replay.py /path/to/pp-capture

``--fma`` picks the multiply-add rounding of the replay (fused or separate);
Mutants must FAIL: ``bf16_accumulate`` rounds the rank sum to BF16 after
every add; ``fresh_pre`` collapses with the seam's new pre-mix instead of the
carried one. (Summing the ranks in another order is no mutant: four BF16
partials add exactly in FP32.)
Prints ``MHC-SEAM-REPLAY PASS`` / ``FAIL``.
"""

import argparse
import itertools
import sys
from pathlib import Path

import torch

TP, HC = 4, 4


def fma(a, b, c, fused):
    """FP32 a * b + c, rounded once (fused) or twice."""
    if fused:
        return (a.double() * b.double() + c.double()).float()
    return a * b + c


def first_term(reduced, post, residual0, comb0, contraction):
    """Reduced * post + residual0 * comb0, with the product that is fused."""
    if contraction == "post":
        return fma(reduced, post, residual0 * comb0, True)
    return fma(residual0, comb0, reduced * post, contraction == "comb")


def replay(ins, partials, fused, contraction, mutant=None, fresh_pre=None):
    """The fused all-reduce + mHC kernel's local math on reduced partials."""
    acc = torch.zeros_like(partials[0], dtype=torch.float32)
    for partial in partials:
        acc = acc + partial.float()
        if mutant == "bf16_accumulate":
            acc = acc.bfloat16().float()
    reduced = acc.bfloat16().float()
    m, hidden = reduced.shape
    post = ins["post_layer_mix"].reshape(m, HC)
    comb = ins["comb_res_mix"].reshape(m, HC, HC)  # [token, source, target]
    pre = ins["pre_mix"].reshape(m, HC) if fresh_pre is None else fresh_pre
    residual = ins["residual"].float()
    streams, collapse = [], torch.zeros(m, hidden)
    for t in range(HC):
        mixed = first_term(
            reduced, post[:, t, None], residual[:, 0], comb[:, 0, t, None], contraction
        )
        for s in range(1, HC):
            mixed = fma(residual[:, s], comb[:, s, t, None], mixed, fused)
        mixed = mixed.bfloat16()
        streams.append(mixed)
        collapse = fma(mixed.float(), pre[:, t, None], collapse, fused)
    prenorm = collapse.bfloat16().float()
    inv_rms = torch.rsqrt(
        prenorm.double().square().sum(-1, keepdim=True) / hidden + ins["norm_eps"]
    ).float()
    layer_input = (prenorm * inv_rms * ins["norm_weight"].float()).bfloat16()
    return torch.stack(streams, 1), layer_input


def next_mixes(ins, residual_out):
    """FP64 prenorm GEMM + Sinkhorn on the post-mixed streams."""
    x = residual_out.double().flatten(1)
    mixes = x @ ins["fn"].double().T
    mixes = mixes * torch.rsqrt(
        x.square().sum(-1, keepdim=True) / x.shape[1] + ins["rms_eps"]
    )
    scale, base = ins["hc_scale"].double(), ins["hc_base"].double()
    eps = ins["hc_sinkhorn_eps"]
    pre = torch.sigmoid(mixes[:, :HC] * scale[0] + base[:HC]) + ins["hc_pre_eps"]
    post = torch.sigmoid(mixes[:, HC : 2 * HC] * scale[1] + base[HC : 2 * HC])
    cm = (mixes[:, 2 * HC :] * scale[2] + base[2 * HC :]).view(-1, HC, HC)
    cm = torch.softmax(cm, -1) + eps
    cm = cm / (cm.sum(1, keepdim=True) + eps)
    for _ in range(ins["sinkhorn_repeat"] - 1):
        cm = cm / (cm.sum(2, keepdim=True) + eps)
        cm = cm / (cm.sum(1, keepdim=True) + eps)
    return post * ins["hc_post_mult_value"], cm, pre


def ulps(a, b):
    """Largest distance in BF16 ulps (sign-magnitude ordered)."""

    def order(x):
        i = x.view(torch.int16).int()
        return torch.where(i < 0, -32768 - i, i)

    return int((order(a) - order(b)).abs().max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[9, 10, 11])
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--fma", choices=("fused", "separate"), default="fused")
    parser.add_argument(
        "--first",
        choices=("post", "comb", "none"),
        default="post",
        help="which product of the first post-mix term is fused (the compiled "
        "kernel fuses reduced * post: bitwise on run 19)",
    )
    parser.add_argument(
        "--mix-tol",
        type=float,
        default=2e-3,
        help="sanity bound on the captured (stock TF32) next mixes vs FP64; "
        "their printed error is the bar for a candidate, not an oracle",
    )
    parser.add_argument("--mutant", choices=("bf16_accumulate", "fresh_pre"))
    args = parser.parse_args()
    fused = args.fma == "fused"
    passed, seams = True, 0
    for layer, step in itertools.product(args.layers, args.steps):
        paths = [
            args.capture / f"rank{r}" / f"layer{layer}-step{step}.pt" for r in range(TP)
        ]
        missing = [r for r, f in enumerate(paths) if not f.exists()]
        if missing:
            print(f"layer {layer} step {step}: skipped, ranks {missing} not captured")
            continue
        recs = [torch.load(f, weights_only=True, map_location="cpu") for f in paths]
        for j in range(len(recs[0]["seams"])):
            ins = [rec["seams"][j]["input"] for rec in recs]
            outs = [rec["seams"][j]["output"] for rec in recs]
            replicated = all(
                torch.equal(ins[0][k], ins[r][k])
                for r in range(1, TP)
                for k in (
                    "residual",
                    "post_layer_mix",
                    "comb_res_mix",
                    "pre_mix",
                    "fn",
                    "hc_scale",
                    "hc_base",
                    "norm_weight",
                )
            ) and all(
                torch.equal(outs[0][i], outs[r][i])
                for r in range(1, TP)
                for i in range(5)
            )
            fresh = outs[0][4].reshape(-1, HC) if args.mutant == "fresh_pre" else None
            streams, layer_input = replay(
                ins[0], [i["x"] for i in ins], fused, args.first, args.mutant, fresh
            )
            post, comb, pre = next_mixes(ins[0], outs[0][0])
            m = layer_input.shape[0]
            res_bad = int((streams != outs[0][0]).sum())
            in_bad = int((layer_input != outs[0][3]).sum())
            mix_err = max(
                float((post - outs[0][1].double().reshape(m, HC)).abs().max()),
                float((comb - outs[0][2].double().reshape(m, HC, HC)).abs().max()),
                float((pre - outs[0][4].double().reshape(m, HC)).abs().max()),
            )
            ok = replicated and res_bad == 0 and in_bad == 0 and mix_err <= args.mix_tol
            passed &= ok
            seams += 1
            print(
                f"MEASURED layer {layer} step {step} seam {j}: ranks replicated "
                f"{replicated}; residual mismatches {res_bad}/{streams.numel()} "
                f"(max {ulps(streams, outs[0][0])} ulp); layer input mismatches "
                f"{in_bad}/{layer_input.numel()} (max {ulps(layer_input, outs[0][3])} "
                f"ulp); stock next mixes max abs vs FP64 {mix_err:.2e} "
                f"{'ok' if ok else 'FAIL'}"
            )
    print(
        f"MHC-SEAM-REPLAY {'PASS' if passed else 'FAIL'}: {seams} seams, "
        f"fma {args.fma}{f', mutant {args.mutant}' if args.mutant else ''}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference and tolerance check for a replacement of the mHC side work S.

S is the coefficient half of vLLM's ``mhc_pre_delayed_overlap`` (DSV4.1, SM90,
the fused all-reduce giving the layer input): DeepGEMM's TF32
``tf32_hc_prenorm_gemm`` (mix = x @ fn.T and sum(x^2) over hc * hidden, split
K) and the TileLang stats epilogue (RMS scale, sigmoid pre / post mixes,
softmax + Sinkhorn residual mix). Its outputs are post [n, hc], comb
[n, hc * hc] and next_pre [n, hc], all FP32.

A candidate is a callable ``candidate(case) -> (post, comb, next_pre)`` taking
``make_case``'s dict. ``check`` compares candidate and stock with an FP64
reference of the same math, per output, over token counts 1-8 and three seeds,
and passes iff the candidate's max abs error is within 2x stock's plus 1e-7:
no less accurate than S today. TF32 rounding of fn dominates stock's error,
so bitwise equality is not required.

    python3 superinfer/bench/mhc_stats_ref.py [--mutant bf16_fn]

The self-check runs stock as the candidate (PASS) and, with ``--mutant``, stock
with fn rounded to BF16, about 4x TF32's error (must FAIL). Without DeepGEMM (not
SM90) the prenorm GEMM is an FP32 torch stand-in and lines read LOCAL.
"""

import argparse
import sys

import torch

HC, HIDDEN = 4, 5120
# DSV4.1 config: rms_norm_eps, hc_eps (pre and Sinkhorn), hc_post_alpha,
# hc_sinkhorn_iters.
RMS_EPS, HC_EPS, POST_MULT, SINKHORN = 1e-20, 1e-6, 2.0, 20


def make_case(n, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    mix3 = HC * (HC + 2)
    return {
        "residual": torch.randn(n, HC, HIDDEN, device=device, generator=gen).bfloat16(),
        "fn": 0.002 * torch.randn(mix3, HC * HIDDEN, device=device, generator=gen),
        "scale": 0.5 + torch.rand(3, device=device, generator=gen),
        "base": 0.1 * torch.randn(mix3, device=device, generator=gen),
    }


def stock(case):
    """VLLM's S: the prenorm GEMM and the stats epilogue, as in serving."""
    import vllm.utils.deep_gemm as dg
    from vllm.model_executor.kernels.mhc.warmup import (
        MHC_PRE_NORM_KERNEL,
        compute_mhc_pre_num_splits,
    )

    residual = case["residual"]
    n = residual.shape[0]
    x = residual.view(n, HC * HIDDEN)
    splits = compute_mhc_pre_num_splits(x.shape[1], n)
    mix = torch.empty(splits, n, HC * (HC + 2), device=x.device)
    sqr = torch.empty(splits, n, device=x.device)
    if dg.is_deep_gemm_supported():
        dg.tf32_hc_prenorm_gemm(x, case["fn"], mix, sqr, splits)
    else:
        mix.zero_()
        sqr.zero_()
        mix[0] = x.float() @ case["fn"].T
        sqr[0] = x.float().square().sum(-1)
    post = torch.empty(n, HC, device=x.device)
    comb = torch.empty(n, HC * HC, device=x.device)
    next_pre = torch.empty_like(post)
    unused = torch.empty(n, HIDDEN, device=x.device, dtype=torch.bfloat16)
    MHC_PRE_NORM_KERNEL(
        mix, sqr, case["scale"], case["base"], residual, post, comb, unused,
        torch.ones(HIDDEN, device=x.device, dtype=torch.bfloat16), post,
        next_pre, unused,
        hidden_size=HIDDEN, rms_eps=RMS_EPS, hc_pre_eps=HC_EPS,
        hc_sinkhorn_eps=HC_EPS, hc_post_mult_value=POST_MULT,
        sinkhorn_repeat=SINKHORN, norm_eps=1e-6, hc_mult=HC,
        use_pre_mix_in=False, save_pre_mix=True, rms_numel=x.shape[1],
        split_mode="stats",
    )  # fmt: skip
    return post, comb, next_pre


def reference(case):
    """The same math in FP64."""
    x = case["residual"].double().flatten(1)
    mixes = x @ case["fn"].double().T
    mixes = mixes * torch.rsqrt(x.square().sum(-1, keepdim=True) / x.shape[1] + RMS_EPS)
    scale, base = case["scale"].double(), case["base"].double()
    next_pre = torch.sigmoid(mixes[:, :HC] * scale[0] + base[:HC]) + HC_EPS
    post = torch.sigmoid(mixes[:, HC : 2 * HC] * scale[1] + base[HC : 2 * HC])
    cm = (mixes[:, 2 * HC :] * scale[2] + base[2 * HC :]).view(-1, HC, HC)
    cm = torch.softmax(cm, -1) + HC_EPS
    cm = cm / (cm.sum(1, keepdim=True) + HC_EPS)
    for _ in range(SINKHORN - 1):
        cm = cm / (cm.sum(2, keepdim=True) + HC_EPS)
        cm = cm / (cm.sum(1, keepdim=True) + HC_EPS)
    return post * POST_MULT, cm.flatten(1), next_pre


def check(candidate, label, device) -> bool:
    ok = True
    worst = {k: [0.0, 0.0] for k in ("post", "comb", "next_pre")}
    for n in range(1, 9):
        for seed in range(3):
            case = make_case(n, 20261030 + seed, device)
            ref = reference(case)
            got = [stock(case), candidate(case)]
            for i, name in enumerate(worst):
                for j in range(2):
                    err = (got[j][i].double() - ref[i]).abs().max().item()
                    worst[name][j] = max(worst[name][j], err)
    for name, (s, c) in worst.items():
        good = c <= 2 * s + 1e-7
        ok &= good
        print(f"{label} {name}: stock {s:.3e} candidate {c:.3e} max abs vs FP64 "
              f"({'ok' if good else 'TOO FAR'})")  # fmt: skip
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["bf16_fn"])
    a = ap.parse_args()
    dev = torch.device("cuda")
    import vllm.utils.deep_gemm as dg

    label = "MEASURED" if dg.is_deep_gemm_supported() else "LOCAL"
    if a.mutant:
        ok = check(lambda c: stock(dict(c, fn=c["fn"].bfloat16().float())), label, dev)
    else:
        ok = check(stock, label, dev)
    print("MHC-STATS-REF PASS" if ok else "MHC-STATS-REF FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

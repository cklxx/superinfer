# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check: a deferred mHC coefficient request (``mhc_pre_delayed_overlap`` with
``defer_stats``, then ``mhc_stats_inline``) gives the stock overlap path's
post, comb, next pre-mix and layer input bitwise, eagerly and in a CUDA graph,
with and without the layer input given (the fused all-reduce's case).

    python3 superinfer/bench/mhc_defer_check.py [--mutant no_fill]

``--mutant no_fill`` drops the inline fill (a sublayer that took the request
and wrote nothing) and must FAIL. Without DeepGEMM (not SM90) the TF32 prenorm
GEMM is an FP32 torch stand-in in both paths and lines read LOCAL.
"""

import argparse
import sys

import torch

HC, HIDDEN, N = 4, 5120, 6
# DSV4.1: rms_norm_eps, hc_eps, hc_post_alpha, hc_sinkhorn_iters.
CONSTS = (1e-20, 1e-6, 1e-6, 2.0, 20)
NORM_EPS = 1e-6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["no_fill"])
    a = ap.parse_args()
    import vllm.utils.deep_gemm as dg
    from vllm.models.deepseek_v41.nvidia.ops import mhc

    dev = torch.device("cuda")
    label = "MEASURED" if dg.is_deep_gemm_supported() else "LOCAL"
    if label == "LOCAL":

        def prenorm(x, fn, out, sqrsum, splits):
            out.zero_()
            sqrsum.zero_()
            out[0] = x.float() @ fn.T
            sqrsum[0] = x.float().square().sum(-1)

        dg.tf32_hc_prenorm_gemm = prenorm
    gen = torch.Generator(device=dev).manual_seed(20261030)
    residual = torch.randn(N, HC, HIDDEN, device=dev, generator=gen).bfloat16()
    fn = 0.002 * torch.randn(HC * (HC + 2), HC * HIDDEN, device=dev, generator=gen)
    scale = 0.5 + torch.rand(3, device=dev, generator=gen)
    base = 0.1 * torch.randn(HC * (HC + 2), device=dev, generator=gen)
    norm = (1 + 0.1 * torch.randn(HIDDEN, device=dev, generator=gen)).bfloat16()
    pre = torch.rand(N, HC, device=dev, generator=gen)
    given = torch.randn(N, HIDDEN, device=dev, generator=gen).bfloat16()
    side = torch.cuda.Stream()

    def run(defer, layer_input):
        out = mhc.mhc_pre_delayed_overlap(
            residual, fn, scale, base, *CONSTS, pre_mix=pre, norm_weight=norm,
            norm_eps=NORM_EPS, stream=side, layer_input=layer_input,
            defer_stats=defer,
        )  # fmt: skip
        post, comb, x, next_pre = out
        if defer:
            for t in (post, comb, next_pre):
                t.fill_(float("nan"))
            req = mhc.MHCStats(
                residual, fn, scale, base, post.view(N, HC),
                comb.view(N, HC * HC), next_pre, *CONSTS, NORM_EPS, True,
            )  # fmt: skip
            if a.mutant != "no_fill":
                mhc.mhc_stats_inline(req)
        else:
            torch.cuda.current_stream().wait_stream(side)
        return out

    ok = True
    for given_input in (True, False):
        li = given.clone() if given_input else None
        ref = [t.clone() for t in run(False, li)]
        got_eager = [t.clone() for t in run(True, li)]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graph_out = run(True, li)
        g.replay()
        torch.accelerator.synchronize()
        for mode, got in (("eager", got_eager), ("graph", graph_out)):
            same = all(torch.equal(r, t) for r, t in zip(ref, got))
            ok &= same
            print(f"{label} layer input {'given' if given_input else 'computed'}, "
                  f"{mode}: bitwise {same}")  # fmt: skip
    print("MHC-DEFER-CHECK PASS" if ok else "MHC-DEFER-CHECK FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

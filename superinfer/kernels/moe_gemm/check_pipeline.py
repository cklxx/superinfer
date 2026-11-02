# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness of pipeline.cu against the ring chain (A0) and an fp32 oracle.

Recorded D = 22 routes (run 31's routes-d22.json rows), seeded synthetic
MXFP4 weights in Humming's layout, and a two-expert stand-in for the shared
expert. Gate (CLAIMS record 6, 2026-11-03 ruling): relL2 vs the oracle over
all layers concatenated <= min(0.01, 1.10 x A0's); each layer <= min(0.01,
A0's + 1e-4) and finite; every policy and replay bitwise identical. Scratch and output
are poisoned before every launch, so a launch that skips a write is caught.
Exit 0 on PASS, 1 on FAIL. Correctness only: no timing.
"""

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../bench")]

import moe_gemm  # noqa: E402
import moe_gemm_bench as bench  # noqa: E402
import pipeline  # noqa: E402

ROUTES = os.path.join(
    HERE,
    "../../reports/data/r31-w13-context-2026-11-02/harness/routes-d22.json",
)
HIDDEN, INTER, EXPERTS, LIMIT = 5120, 576, 64, 10.0


def reference(raw, x, weights, ids):
    """bench.reference for any top_k: fp32 with bf16 at Humming's boundaries."""
    x = x.float()
    out = torch.zeros_like(x)
    mats = {
        e: (
            bench.dequant_mxfp4(raw["w13_weight"][e], raw["w13_weight_scale"][e]),
            bench.dequant_mxfp4(raw["w2_weight"][e], raw["w2_weight_scale"][e]),
        )
        for e in ids.unique().tolist()
    }
    for t in range(ids.size(0)):
        for j in range(ids.size(1)):
            w13, w2 = mats[ids[t, j].item()]
            gate_up = (x[t] @ w13.T).bfloat16().float()
            gate = gate_up[:INTER].clamp(max=LIMIT)
            up = gate_up[INTER:].clamp(-LIMIT, LIMIT)
            act = (torch.nn.functional.silu(gate) * up).bfloat16().float()
            out[t] += weights[t, j] * (act @ w2.T).bfloat16().float()
    return out.bfloat16()


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--replays", type=int, default=3)
    args = ap.parse_args()
    dev = torch.device("cuda")
    with open(ROUTES) as f:
        rows = json.load(f)["rows"]
    ring = moe_gemm.make_stream_scratch(HIDDEN, INTER, EXPERTS, dev)
    ring2 = moe_gemm.make_stream_scratch(HIDDEN, INTER, 2, dev)
    scratch = pipeline.make_scratch(dev)
    resources = pipeline.load_extension(dev).resources()
    print(f"MUTANT {pipeline.MUTANT}; resources {resources}")
    ok = True
    cat = {"a0": [], "a1": [], "oracle": []}
    for i in range(args.layers):
        raw = bench.make_random_weights(EXPERTS, HIDDEN, INTER, i, dev)
        _, lay = bench.build_humming(raw, EXPERTS, HIDDEN, INTER, dev)
        sraw = bench.make_random_weights(2, HIDDEN, INTER, 1000 + i, dev)
        _, slay = bench.build_humming(sraw, 2, HIDDEN, INTER, dev)
        tensors = lambda m: (  # noqa: E731
            m.w13_weight,
            m.w13_weight_scale,
            m.w2_weight,
            m.w2_weight_scale,
        )
        ids = torch.tensor(rows[i]["ids"], dtype=torch.int32, device=dev).view(6, 6)
        gen = torch.Generator().manual_seed(i)
        w = torch.rand(6, 6, generator=gen) + 0.1
        w = (w / w.sum(-1, keepdim=True)).to(dev)
        x = (torch.randn(6, HIDDEN, generator=gen) * 0.5).bfloat16().to(dev)
        sids = torch.tensor([[0, 1]] * 6, dtype=torch.int32, device=dev)
        ones = torch.ones(6, 2, device=dev)
        a0r, a0s = torch.empty_like(x), torch.empty_like(x)
        common = dict(intermediate=INTER, swiglu_limit=LIMIT)
        moe_gemm.routed_stream(*tensors(lay), ring, num_experts=EXPERTS, **common)(
            x, w, ids, a0r
        )
        moe_gemm.routed_stream(*tensors(slay), ring2, num_experts=2, **common)(
            x, ones, sids, a0s
        )
        a0 = (a0r.float() + a0s.float()).bfloat16()
        oracle = (
            reference(raw, x, w, ids).float() + reference(sraw, x, ones, sids).float()
        ).bfloat16()
        first, outs = None, []
        for policy, ahead in ((0, 1), (0, 2), (1, 1)):
            fn = pipeline.pipelined(
                tensors(lay),
                tensors(slay),
                scratch,
                num_experts=EXPERTS,
                swiglu_limit=LIMIT,
                policy=policy,
                ahead=ahead,
            )
            for _ in range(args.replays):
                scratch[0].fill_(0xFF)  # NaN in every fp32 / fp16 buffer
                out = torch.full_like(x, float("nan"))
                fn(x, w, ids, out)
                torch.accelerator.synchronize()
                outs.append(((policy, ahead), out))
                first = out if first is None else first
        a0_err, a1_err = rel(a0, oracle), rel(first, oracle)
        bound = min(0.01, a0_err + 1e-4)
        same = all(torch.equal(o, first) for _, o in outs)
        finite = all(torch.isfinite(o).all().item() for _, o in outs)
        worst = max(rel(o, oracle) for _, o in outs)
        layer_ok = finite and same and worst <= bound
        ok &= layer_ok
        for k, v in (("a0", a0), ("a1", first), ("oracle", oracle)):
            cat[k].append(v)
        n0 = int((a0.float() != oracle.float()).sum())
        n1 = int((first.float() != oracle.float()).sum())
        print(f"  differing from oracle: A0 {n0}, A1 {n1}")
        print(
            f"layer {i} D={len(set(rows[i]['ids']))}: A0 vs oracle {a0_err:.3e}, "
            f"A1 vs oracle {a1_err:.3e} (worst {worst:.3e}, bound {bound:.3e}), "
            f"A1 vs A0 {rel(first, a0):.3e}, bitwise across policies/replays {same}, "
            f"finite {finite}, A1 == A0 bitwise {torch.equal(first, a0)} -> "
            f"{'PASS' if layer_ok else 'FAIL'}"
        )
    a0_cat = rel(torch.cat(cat["a0"]), torch.cat(cat["oracle"]))
    a1_cat = rel(torch.cat(cat["a1"]), torch.cat(cat["oracle"]))
    bound = min(0.01, 1.10 * a0_cat)
    ok &= args.layers >= 8 and a1_cat <= bound
    print(
        f"concatenated over {args.layers} layers: A0 {a0_cat:.3e}, "
        f"A1 {a1_cat:.3e}, bound {bound:.3e}"
    )
    print("CHECK-PIPELINE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

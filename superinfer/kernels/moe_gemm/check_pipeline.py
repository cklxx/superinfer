# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness of pipeline.cu against the ring chain (A0) and an fp32 oracle.

Recorded D = 22 routes (run 31's routes-d22.json rows), seeded synthetic
MXFP4 weights in Humming's layout, and a two-expert stand-in for the shared
expert. Gate (CLAIMS record 6, 2026-11-03 ruling): relL2 vs the oracle over
all layers concatenated <= min(0.01, 1.10 x A0's); each layer <= min(0.01,
A0's + 1e-4) and finite; every policy and replay, and a burst of back-to-back
dynamic launches, bitwise identical. Scratch and output are poisoned before
every launch (once before the burst), so a launch that skips a write is caught.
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
POLICIES = ((0, 1), (0, 2), (1, 1))  # (dynamic 0 / static 1, claim-ahead)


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


def tensors(m):
    return m.w13_weight, m.w13_weight_scale, m.w2_weight, m.w2_weight_scale


def build_layer(i, ids, dev, oracle=True):
    """Layer i's seeded fixture: routed + stand-in Humming layouts, routes,
    normalized synthetic weights and a clamped bf16 input."""
    raw = bench.make_random_weights(EXPERTS, HIDDEN, INTER, i, dev)
    _, lay = bench.build_humming(raw, EXPERTS, HIDDEN, INTER, dev)
    sraw = bench.make_random_weights(2, HIDDEN, INTER, 1000 + i, dev)
    _, slay = bench.build_humming(sraw, 2, HIDDEN, INTER, dev)
    gen = torch.Generator().manual_seed(i)
    w = torch.rand(6, 6, generator=gen) + 0.1
    layer = {
        "routed": tensors(lay),
        "stand_in": tensors(slay),
        "ids": torch.tensor(ids, dtype=torch.int32, device=dev).view(6, 6),
        "w": (w / w.sum(-1, keepdim=True)).to(dev),
        "x": (torch.randn(6, HIDDEN, generator=gen) * 0.5).bfloat16().to(dev),
    }
    if oracle:
        layer.update(raw=raw, sraw=sraw)
    return layer


def a0_and_oracle(layer, ring, ring2):
    """A0 = ring routed + ring stand-in (unit weights) + bf16 add; FP32 oracle."""
    x, w, ids = layer["x"], layer["w"], layer["ids"]
    dev = x.device
    sids = torch.tensor([[0, 1]] * 6, dtype=torch.int32, device=dev)
    ones = torch.ones(6, 2, device=dev)
    a0r, a0s = torch.empty_like(x), torch.empty_like(x)
    common = dict(intermediate=INTER, swiglu_limit=LIMIT)
    moe_gemm.routed_stream(*layer["routed"], ring, num_experts=EXPERTS, **common)(
        x, w, ids, a0r
    )
    moe_gemm.routed_stream(*layer["stand_in"], ring2, num_experts=2, **common)(
        x, ones, sids, a0s
    )
    a0 = (a0r.float() + a0s.float()).bfloat16()
    oracle = (
        reference(layer["raw"], x, w, ids).float()
        + reference(layer["sraw"], x, ones, sids).float()
    ).bfloat16()
    return a0, oracle


def run_policies(layer, scratch, replays, stamps=None, stress=0):
    """Every policy x replay, scratch and out poisoned before each launch, plus
    `stress` back-to-back dynamic launches (one poisoning, one sync)."""
    x, w, ids = layer["x"], layer["w"], layer["ids"]
    outs = []
    for policy, ahead in POLICIES:
        fn = pipeline.pipelined(
            layer["routed"],
            layer["stand_in"],
            scratch,
            num_experts=EXPERTS,
            swiglu_limit=LIMIT,
            policy=policy,
            ahead=ahead,
            stamps=stamps,
        )
        for _ in range(replays):
            scratch[0].fill_(0xFF)  # NaN in every fp32 / fp16 buffer
            out = torch.full_like(x, float("nan"))
            fn(x, w, ids, out)
            torch.accelerator.synchronize()
            outs.append(((policy, ahead), out))
    if stress:
        fn = pipeline.pipelined(
            layer["routed"],
            layer["stand_in"],
            scratch,
            num_experts=EXPERTS,
            swiglu_limit=LIMIT,
            stamps=stamps,
        )
        burst = torch.full(
            (stress, *x.shape), float("nan"), dtype=x.dtype, device=x.device
        )
        scratch[0].fill_(0xFF)
        for out in burst:
            fn(x, w, ids, out)
        torch.accelerator.synchronize()
        outs += [(("stress", i), out) for i, out in enumerate(burst)]
    return outs


def grade_layer(a0, oracle, outs):
    first = outs[0][1]
    a0_err = rel(a0, oracle)
    bound = min(0.01, a0_err + 1e-4)
    row = {
        "a0_err": a0_err,
        "a1_err": rel(first, oracle),
        "worst": max(rel(o, oracle) for _, o in outs),
        "bound": bound,
        "launches": len(outs),
        "bitwise": all(torch.equal(o, first) for _, o in outs),
        "first_mismatch": next(
            (str(k) for k, o in outs if not torch.equal(o, first)), None
        ),
        "finite": all(torch.isfinite(o).all().item() for _, o in outs),
        "a1_vs_a0": rel(first, a0),
        "a1_eq_a0": torch.equal(first, a0),
        "a0_differing": int((a0.float() != oracle.float()).sum()),
        "a1_differing": int((first.float() != oracle.float()).sum()),
    }
    row["pass"] = row["finite"] and row["bitwise"] and row["worst"] <= bound
    return row


def grade_concat(a0s, a1s, oracles):
    a0_cat = rel(torch.cat(a0s), torch.cat(oracles))
    a1_cat = rel(torch.cat(a1s), torch.cat(oracles))
    bound = min(0.01, 1.10 * a0_cat)
    return {
        "layers": len(a0s),
        "a0": a0_cat,
        "a1": a1_cat,
        "bound": bound,
        "pass": len(a0s) >= 8 and a1_cat <= bound,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--replays", type=int, default=3)
    ap.add_argument("--stress", type=int, default=50)
    ap.add_argument("--stamps", action="store_true", help="stamped build")
    args = ap.parse_args()
    dev = torch.device("cuda")
    with open(ROUTES) as f:
        rows = json.load(f)["rows"]
    ring = moe_gemm.make_stream_scratch(HIDDEN, INTER, EXPERTS, dev)
    ring2 = moe_gemm.make_stream_scratch(HIDDEN, INTER, 2, dev)
    scratch = pipeline.make_scratch(dev)
    stamps = pipeline.make_stamps(dev)[0] if args.stamps else None
    resources = pipeline.load_extension(dev).resources(0, 1, args.stamps)
    print(f"MUTANT {pipeline.MUTANT}; stamps {args.stamps}; resources {resources}")
    ok = True
    cat = {"a0": [], "a1": [], "oracle": []}
    for i in range(args.layers):
        layer = build_layer(i, rows[i]["ids"], dev)
        a0, oracle = a0_and_oracle(layer, ring, ring2)
        outs = run_policies(layer, scratch, args.replays, stamps, args.stress)
        r = grade_layer(a0, oracle, outs)
        ok &= r["pass"]
        for k, v in (("a0", a0), ("a1", outs[0][1]), ("oracle", oracle)):
            cat[k].append(v)
        print(
            f"  differing from oracle: A0 {r['a0_differing']}, A1 {r['a1_differing']}"
        )
        print(
            f"layer {i} D={len(set(rows[i]['ids']))}: A0 vs oracle "
            f"{r['a0_err']:.3e}, A1 vs oracle {r['a1_err']:.3e} (worst "
            f"{r['worst']:.3e}, bound {r['bound']:.3e}), A1 vs A0 "
            f"{r['a1_vs_a0']:.3e}, bitwise over {r['launches']} launches "
            f"{r['bitwise']} (first mismatch {r['first_mismatch']}), finite "
            f"{r['finite']}, A1 == A0 bitwise {r['a1_eq_a0']} -> "
            f"{'PASS' if r['pass'] else 'FAIL'}"
        )
    c = grade_concat(cat["a0"], cat["a1"], cat["oracle"])
    ok &= c["pass"]
    print(
        f"concatenated over {c['layers']} layers: A0 {c['a0']:.3e}, "
        f"A1 {c['a1']:.3e}, bound {c['bound']:.3e}"
    )
    print("CHECK-PIPELINE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

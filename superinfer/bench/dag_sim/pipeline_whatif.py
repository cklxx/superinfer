# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MODEL: one pipelined MoE kernel per layer, replayed on run 27's verify DAG.

Merges w13_ring + w13_act + w2_ring + w2_sum (work and launch gaps) into one
node at w13_ring's position; the shared fold also removes the shared branch
(humming W13, act_and_mul, humming W2) and the shared+routed add. Inputs are
MEASURED: run 27 trace/topology (dag_sim data), run 29a recorded-route slopes
(W13 0.943, W2 0.653 us/expert), run 30 S1 duration intercept (6.047 us), run 18
G3 merged span (52.86 us at D = 21). Outputs are MODEL step deltas (us/step,
median over 104 rank-launches, p10/p90).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import sim

g = sim.load(
    str(Path(__file__).resolve().parent / "data/run27-target_verify_b1_k5.npz")
)
names = [str(x) for x in g.names]
succ = [[] for _ in names]
for b, ps in enumerate(g.preds):
    for a in ps:
        succ[a].append(b)


def med(a):
    return float(np.median(a)) / 1e3


layers = []
for r in (i for i, n in enumerate(names) if n == "w13_ring"):
    (act,) = succ[r]
    (w2,) = succ[act]
    (s,) = succ[w2]
    assert (names[act], names[w2], names[s]) == ("w13_act", "w2_ring", "w2_sum")
    (add,) = succ[s]
    assert names[add] == "vectorized_elementwise_kernel"
    (hw2,) = [p for p in g.preds[add] if p != s]
    (am,) = [p for p in g.preds[hw2] if names[p] == "act_and_mul_kernel"]
    (hw13,) = [p for p in g.preds[am] if names[p] == "humming"]
    (nxt,) = succ[add]
    bf = [p for p in g.preds[nxt] if names[p].startswith("mhc_pre_big_fuse")]
    layers.append(
        dict(
            r=r,
            chain=(act, w2, s),
            shared=(hw13, am, hw2),
            add=add,
            nxt=nxt,
            big_fuse=bf[0] if bf else None,
        )
    )
W, LAM = g.work, g.lam
_, BASE = g.replay()


def chain(lay):
    return W[:, :, lay["r"]] + sum(
        W[:, :, i] + np.maximum(LAM[:, :, i], 0) for i in lay["chain"]
    )


ROUTED = sum(chain(lay) for lay in layers)
SBAR = med(ROUTED) / len(layers)

W13B = 1152 * 5120 / 2 * (1 + 1 / 16)  # MXFP4 + e8m0 per 32
W2B = 5120 * 576 / 2 * (1 + 1 / 16)
SHB = (1152 * 5120 + 5120 * 576) * (1 + 1 / 32)  # shared MXFP8 + e8m0 per 32
W13, W2, S1 = 0.943, 0.653, 6.047


def x_us(d, case):
    if case == "U":  # every byte at w13_ring's marginal 3.32 TB/s; tail 1
        return S1 + (d * (W13B + W2B) + SHB) / W13B * W13 + 1.0
    if (
        case == "L"
    ):  # today's per-expert rates, shared at W2's rate; tail 3, issue 3, S residency 1
        return S1 + d * (W13 + W2) + SHB / W2B * W2 + 3.0 + 3.0 + 1.0
    # G3: run 18 merged W13->W2 stream (static ranges, no act, no shared)
    # plus shared bytes and 1 us of act
    return 52.86 + (d - 21) * (W13 + W2) + SHB / W2B * W2 + 1.0


def replay(x, fold=True, publish=False, serialize_big_fuse=False):
    w, lam = W.copy(), LAM.copy()
    preds0 = [list(p) for p in g.preds]
    cut = (
        SBAR - x
    ) * 1e3  # per-instance offset: keeps each layer's route-size variation
    for lay in layers:
        w[:, :, lay["r"]] = np.maximum(chain(lay) - cut, 0)
        for i in lay["chain"]:
            w[:, :, i] = 0
            lam[:, :, i] = 0
        if fold:
            for i in (*lay["shared"], lay["add"]):
                w[:, :, i] = 0
                lam[:, :, i] = 0
        if publish and names[lay["nxt"]].startswith(
            "kernel_cutlass_kernel_vllmmode_24"
        ):
            w[:, :, lay["nxt"]] = 0
            lam[:, :, lay["nxt"]] = 0
        if serialize_big_fuse and lay["big_fuse"] is not None:
            g.preds[lay["big_fuse"]] = g.preds[lay["big_fuse"]] + [lay["r"]]
            lam[:, :, lay["big_fuse"]] = 0.42e3
    try:
        _, new = g.replay(work=w, lam=lam)
    finally:
        g.preds[:] = preds0
    d = (new - BASE) / 1e3
    return np.median(d), np.percentile(d, 10), np.percentile(d, 90)


def row(label, res):
    print(f"  {label:58s} {res[0]:8.1f}  ({res[1]:7.1f}, {res[2]:7.1f})")


if __name__ == "__main__":
    print(
        f"MoE layers: {len(layers)}; run 27 routed chain (work + launch gaps) "
        f"{med(ROUTED):.1f} us/step = {SBAR:.2f} us/layer (MEASURED)"
    )
    print(
        f"bytes/expert W13 {W13B / 1e6:.3f} MB ({W13B / W13 / 1e6:.2f} TB/s), "
        f"W2 {W2B / 1e6:.3f} MB ({W2B / W2 / 1e6:.2f} TB/s), "
        f"shared {SHB / 1e6:.3f} MB (MODEL)"
    )
    for d in (22, 22.48):
        print(
            f"X(D={d}) us/layer: U {x_us(d, 'U'):.2f}  L {x_us(d, 'L'):.2f}  "
            f"G3-anchored {x_us(d, 'G3'):.2f}"
        )
    d = 22.48
    print("step delta, us/step: median (p10, p90)")
    for case in ("U", "L", "G3"):
        row(f"{case}: fold", replay(x_us(d, case)))
    for case in ("U", "L"):
        row(
            f"{case}: no fold (DAG cannot see Humming/kernel residency)",
            replay(x_us(d, case), fold=False),
        )
        row(
            f"{case}: fold + in-kernel publish (P4, regular layers)",
            replay(x_us(d, case), publish=True),
        )
        row(
            f"{case}: fold, big_fuse serialized after the kernel (R1)",
            replay(x_us(d, case), serialize_big_fuse=True),
        )
    row("routed chain removed entirely, no fold (shared cap)", replay(0.0, fold=False))
    for x in (38, 41.6, 45, 48, 52.7, 56, 60, 64.4):
        row(f"X = {x} us/layer, fold", replay(x))
    lo, hi = 40.0, SBAR
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if replay(mid)[0] < -170 else (lo, mid)
    print(f"X at the -170 us/step bar (fold): {lo:.2f} us/layer")

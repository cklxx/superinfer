# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run 29a what-ifs through the run 27 DAG replay: back_half stages, ring fits.

    imgpy -I run29a_whatif.py [DATA_DIR]

Inputs MEASURED: run 27 node trace (DAG), run 29a attn-stages medians and
moe-ring recorded-route fits (copied below from the pulled logs). Outputs MODEL.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sim  # noqa: E402

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "data")
gs = [sim.load(D / f"run27-{r}.npz") for r in sim.ROLES]
base = [g.replay()[1] for g in gs]
STAGES = {  # run 29a slice-attn-stages main.log, ratio 2
    "32K": dict(front=18.94, MLA=12.29, combine=4.86, wo_a=5.63, wo_b=6.91),
    "136K": dict(front=18.43, MLA=13.82, combine=4.61, wo_a=5.89, wo_b=7.17),
}
D_SERVING = 22.48  # run 26 route probe, mean distinct experts per layer
FIT = {"w13_ring": (21.53, 0.943), "w2_ring": (1.06, 0.653)}  # recorded rows
BYTES = {"w13_ring": 1152 * 5120 * 17 // 32, "w2_ring": 5120 * 576 * 17 // 32}


def step(minus):
    """minus: {pattern: (us per instance, selector or None)} -> median us/step."""
    total = 0.0
    for g, b in zip(gs, base):
        cut = np.zeros(len(g.names))
        for pat, (us, sel) in minus.items():
            hit = sim.match(g, pat)
            if sel is not None:
                hit &= sel(g)
            cut[hit] = us * 1e3
        _, span = g.replay(lambda i, w, cut=cut: np.maximum(w - cut[i], 0))
        total = total + (span - b) / 1e3
    return float(np.median(total))


def regular(g):
    w = np.median(g.work, (0, 1))
    return w >= 50e3  # the 8 indexer-layer launches run ~40 us


BH = r"^back_half_kernel$"
per_us = {
    "regular verify + draft": step({BH: (1.0, regular)}),
    "all 43 launches": step({BH: (1.0, None)}),
}
print(
    "back_half: us/step per 1 us cut per launch (MODEL):",
    {k: round(v, 1) for k, v in per_us.items()},
)
print(
    "\nstage  ctx   stage_us  zero(reg)  zero(all)  -25%(reg)  -50%(reg)  "
    "cut for -170 reg / all"
)
for ctx, st in STAGES.items():
    for name, us in st.items():
        z = step({BH: (us, regular)})
        za = step({BH: (us, None)})
        q = step({BH: (0.25 * us, regular)})
        h = step({BH: (0.5 * us, regular)})
        need = 170 / -per_us["regular verify + draft"]
        need_all = 170 / -per_us["all 43 launches"]
        print(
            f"{name:7s} {ctx:5s} {us:7.2f} {z:10.1f} {za:10.1f} {q:10.1f} {h:10.1f}"
            f"   {need:.2f} us ({100 * need / us:.0f}%) / {need_all:.2f} us "
            f"({100 * need_all / us:.0f}%)"
        )

print("\nMoE ring (fits: recorded routes, run 29a; D = 22.48 run 26)")
for k, (a, b) in FIT.items():
    t = a + b * D_SERVING
    tbs = BYTES[k] / (b * 1e6)
    floor = BYTES[k] * D_SERVING / 4.04e6
    print(
        f"{k}: at D 22.48 {t:.2f} us, intercept {a} us, slope {b} us/expert "
        f"= {tbs:.2f} TB/s marginal; bytes floor at 4.04 TB/s {floor:.2f} us"
    )
w2_at_w13_rate = BYTES["w2_ring"] / (BYTES["w13_ring"] / 0.943)
cases = {
    "w2_ring per-expert at w13_ring's 3.32 TB/s": {
        r"^w2_ring$": ((0.653 - w2_at_w13_rate) * D_SERVING, None)
    },
    "w13_ring intercept -25% (-5.38 us)": {r"^w13_ring$": (0.25 * 21.53, None)},
    "w13_ring intercept -50% (-10.77 us)": {r"^w13_ring$": (0.5 * 21.53, None)},
    "w13_ring intercept removed (-21.53 us)": {r"^w13_ring$": (21.53, None)},
    "D -1 per layer (w13 0.943 + w2 0.653)": {
        r"^w13_ring$": (0.943, None),
        r"^w2_ring$": (0.653, None),
    },
    "D -3 per layer": {
        r"^w13_ring$": (3 * 0.943, None),
        r"^w2_ring$": (3 * 0.653, None),
    },
}
for label, m in cases.items():
    us = {p: round(v[0], 2) for p, v in m.items()}
    print(f"  {label:44s} cut/instance {us}: {step(m):8.1f} us/step (MODEL)")
for x in (4.0, 4.2, 4.4, 4.6):
    print(f"  w13_ring -{x} us/instance: {step({r'^w13_ring$': (x, None)}):.1f}")

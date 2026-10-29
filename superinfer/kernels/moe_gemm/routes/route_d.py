# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distinct routed experts per 6-token window, per backbone layer, from a
routes.json of the dspark4 acceptance run (per prompt, per step, per gate:
the top-6 expert ids of one token).

    python superinfer/kernels/moe_gemm/routes/route_d.py routes.json
"""

import json
import statistics
import sys

WINDOW = 6


def quantile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def main(path):
    with open(path) as f:
        routes = json.load(f)
    layers = [
        g
        for g in routes["gates"]
        if g.startswith("layers.") and int(g.split(".")[1]) < 40
    ]
    per_layer = {g: [] for g in layers}
    for steps in routes["main"].values():
        for s in range(len(steps) - WINDOW + 1):
            for g in layers:
                ids = {
                    e for step in steps[s : s + WINDOW] for row in step[g] for e in row
                }
                per_layer[g].append(len(ids))
    every = [v for vs in per_layer.values() for v in vs]
    print(
        f"windows/layer {len(per_layer[layers[0]])}, all layers: "
        f"mean {statistics.mean(every):.1f} p10 {quantile(every, 0.1)} "
        f"p50 {quantile(every, 0.5)} p90 {quantile(every, 0.9)} "
        f"p99 {quantile(every, 0.99)} max {max(every)}"
    )
    for th in (24, 27, 30, 33):
        share = sum(v >= th for v in every) / len(every)
        print(f"  share of (layer,window) with D >= {th}: {share:.3f}")
    print("layer mean p50 p90 max")
    for g in layers:
        v = per_layer[g]
        print(
            g.split(".")[1],
            f"{statistics.mean(v):.1f}",
            quantile(v, 0.5),
            quantile(v, 0.9),
            max(v),
        )


if __name__ == "__main__":
    main(sys.argv[1])

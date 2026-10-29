# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How well does one verify window's routed-expert set predict the next one's,
per backbone layer? Input: the dspark4 acceptance run's routes.json (per prompt,
per generated token, per gate: that token's top-6 expert ids), as read by
superinfer/kernels/moe_gemm/routes/route_d.py.

For a 6-token window at t and the next at t + shift, prints the share of the next
window's distinct experts already in the previous window's set (hit rate), the
mean set sizes, and the share of the previous set that the next window reuses.

Usage: expert_reuse.py routes.json [--shift 4 6]
"""

import argparse
import json

WINDOW = 6
EXPERT_BYTES = 4700160  # per rank at TP4 (si-gemm, #460)
BW = 330.97e6 / 81.9e-6  # bytes/s, floor_model.py's achieved bandwidth
LAYERS = 40


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("routes")
    p.add_argument("--shift", type=int, nargs="+", default=[4, 6])
    a = p.parse_args()
    routes = json.load(open(a.routes))
    gates = [g for g in routes["gates"] if g.startswith("layers.")
             and int(g.split(".")[1]) < 40]
    for shift in a.shift:
        hit = prev_n = next_n = reused = 0
        windows = 0
        for steps in routes["main"].values():
            for t in range(len(steps) - WINDOW - shift + 1):
                for g in gates:
                    prev = {e for s in steps[t:t + WINDOW] for r in s[g] for e in r}
                    nxt = {e for s in steps[t + shift:t + shift + WINDOW]
                           for r in s[g] for e in r}
                    both = len(prev & nxt)
                    hit += both
                    reused += both
                    prev_n += len(prev)
                    next_n += len(nxt)
                    windows += 1
        print(f"shift {shift}: {windows} (window, layer) pairs, mean D prev "
              f"{prev_n / windows:.2f} next {next_n / windows:.2f}, hit rate "
              f"{hit / next_n:.3f} of next experts, {reused / prev_n:.3f} of prev set reused")
        # MODEL: prefetch the previous window's whole set for every layer.
        useful = hit / windows * EXPERT_BYTES * LAYERS
        wasted = (prev_n - reused) / windows * EXPERT_BYTES * LAYERS
        print(f"  prefetch prev set, per step: useful {useful / 1e6:.0f} MB "
              f"({useful / BW * 1e6:.0f} us off the chain), wasted {wasted / 1e6:.0f} MB "
              f"({wasted / BW * 1e6:.0f} us of extra HBM time)")


if __name__ == "__main__":
    main()

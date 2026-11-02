#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MODEL bands for reading the index K fewer times at 6 verify rows
(superinfer/kernels/index_logits/CLAIMS.md record 1). Pure Python.

Inputs (MEASURED unless marked):
  run 29a fits (attn_layer CLAIMS record 5), flattened 6 rows, cold L2:
    ratio 1 (64-key pages)  t = 8.19 + 0.1112 L   (us, L in 1K keys)
    ratio 2 (32-key pages)  t = 8.75 + 0.1002 L
  run 26 serving key lengths: ratio 1 338,454 (5 layers), ratio 2 169,227
    (3 layers); run 24 serving intercept 4.40 us.
Model (MODEL):
  The flattened call is bound by K bytes entering SMs: each of the 6 rows is
  its own work item, so every 64-key tile enters an SM 6 times (DRAM <= 3.88x,
  amd #28, the rest are L2 hits). A call's slope is
      max(b_flat * copies / 6, bytes_per_key / DRAM_BW)
  copies = SM-ingress copies of each key (one per CTA that reads the tile);
  bytes_per_key = 132 B of K + scale per DRAM read + 4 B a row of fp32 logits.
  DRAM_BW in [3.0, 4.04] TB/s. A second call re-reading K hits L2 in [0, 1].
  Each extra launch costs an intercept in [4.40, a_flat].
"""

FITS = {"ratio 1": (8.19, 0.1112, 338.454, 5), "ratio 2": (8.75, 0.1002, 169.227, 3)}
BW = (4.04, 3.0)  # TB/s, best then worst
K_BYTES, ROW_BYTES = 132, 4


def dram_slope(reads, rows, bw):
    return (K_BYTES * reads + ROW_BYTES * rows) / bw / 1e3  # us per 1K keys


def call_slope(b, copies, reads, rows, bw):
    return max(b * copies / 6, dram_slope(reads, rows, bw))


def arm(name, b, a, L):
    """(best, worst) per-layer time in us."""
    out = []
    for bw, hit, extra in ((BW[0], 1, 4.40), (BW[1], 0, a)):
        if name == "flattened":
            t = a + b * L
        elif name == "6 on 2-CTA clusters (3 rows a CTA)":
            t = a + call_slope(b, 2, 1, 6, bw) * L + (0 if extra == 4.40 else 1.0)
        elif name == "8 padded on 2-CTA clusters (4 rows a CTA)":
            t = a + call_slope(b, 2, 1, 8, bw) * L + (0 if extra == 4.40 else 1.0)
        elif name == "4 + 2 (two calls)":
            t = a + extra + L * (
                call_slope(b, 2, 1, 4, bw) + call_slope(b, 1, 1 - hit, 2, bw)
            )
        elif name == "2 + 2 + 2 (three calls)":
            t = a + 2 * extra + L * (
                call_slope(b, 1, 1, 2, bw) + 2 * call_slope(b, 1, 1 - hit, 2, bw)
            )
        out.append(t)
    return out


ARMS = (
    "flattened",
    "4 + 2 (two calls)",
    "2 + 2 + 2 (three calls)",
    "6 on 2-CTA clusters (3 rows a CTA)",
    "8 padded on 2-CTA clusters (4 rows a CTA)",
)


def main():
    for lens_name, scale in (("run 26 (338K / 169K)", 1.0), ("real trace p50 (76K / 38K)", 76 / 338.454)):
        print(f"== {lens_name}")
        step = {n: [0.0, 0.0] for n in ARMS}
        for layout, (a, b, L, n) in FITS.items():
            L = L * scale
            base = a + b * L
            for name in ARMS:
                best, worst = arm(name, b, a, L)
                step[name][0] += n * (base - best)
                step[name][1] += n * (base - worst)
                if name != "flattened":
                    print(
                        f"MODEL {layout} L={L:.0f}K {name}: {best:.1f}..{worst:.1f} us "
                        f"vs flattened {base:.1f} (saves {base - worst:+.1f}..{base - best:+.1f})"
                    )
        for name in ARMS[1:]:
            lo, hi = step[name][1], step[name][0]
            print(f"MODEL step saving {name}: [{lo:+.1f}, {hi:+.1f}] us/step")


if __name__ == "__main__":
    main()

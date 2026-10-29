# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gap budget for a 5.0 / 3.5 ms step from floor.txt (one context) and the 6c
step split (j8/prof-6c/step.txt and the graph replay spans).

MoE window internals use si-moe's per-launch medians (moe_launches.txt, 6c part).

Usage: budget.py floor.txt [--context 155592] [--launches moe_launches.txt]
"""

import argparse

# MEASURED, job 8 6c (SUPERINFER_ATTN_LAYER=1): step median, draft graph121
# replay span median, verify graph928 replay span median (all us, device 0).
STEP, DRAFT, VERIFY = 9986.8, 851.5, 8516.2
# MEASURED 6c step.txt, graph928 us/step: mhc_fused, one-shot AR, mhc_pre,
# engram AllGather, hc_prenorm gemm, mhc_post.
BOUNDARY_KERNELS = (468.0, 449.8, 417.5, 41.9, 21.4, 14.0)
AR, H, BOUNDARIES = 2.82, 1.0, 81  # floor_model.py defaults; 80 + prologue
BLOCKS = {
    "MoE windows (+engram)": ("moe", "moe + engram"),
    "attention, indexer layers (8)": (
        "attn c1 candidate index",
        "attn c2 full index",
        "attn c1 full index",
    ),
    "attention, other layers (32)": ("attn reuse", "attn SWA"),
    "prologue": ("prologue",),
}


def moe_internals(path: str) -> None:
    launches, part = {}, None
    for line in open(path):
        if line.startswith("/"):
            part = "6c" if "6c.sqlite" in line else "6b"
        f = line.split()
        if part == "6c" and len(f) >= 3 and f[1].replace(".", "").isdigit():
            launches[f[0]] = float(f[1]) + float(f[2])  # duration + gap before
    # MODEL floors per layer: routed bytes D=22 x 4,700,160 B at BW; gate
    # 3.93 MB at BW + 4 hand-offs; boundary AR + 2 hand-offs.
    bw = 330.97e6 / 81.9e-6
    groups = {
        "routed W13+W2": (("W13", "W2"), 22 * 4700160 / bw * 1e6),
        "router + glue": (
            ("gate", "topk", "align", "count_sort", "process_input", "mul_sum", "add"),
            384 * 5120 * 2 / bw * 1e6 + 4 * H,
        ),
        "boundary AR+mHC": (("AR", "mhc_fused", "mhc_pre"), AR + 2 * H),
    }
    print("MoE window, per regular layer (6c, si-moe medians incl. gaps) x 40:")
    for g, (names, f) in groups.items():
        m = sum(launches[n] for n in names)
        print(f"  {g:18s} {m:6.2f} vs floor {f:6.2f} us/layer, gap x40 {(m - f) * 40:7.1f} us")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("floor_txt")
    p.add_argument("--context", default="155592")
    p.add_argument("--launches", default="moe_launches.txt")
    a = p.parse_args()
    rows, on = {}, False
    for line in open(a.floor_txt):
        if line.startswith("L="):
            on = line.startswith(f"L={a.context} ")
        elif on and line.strip() and not line.startswith(("sublayer", "bytes per")):
            name, nums = line[:26].strip(), line[26:].split()
            rows[name] = [float(x) for x in nums]
    blocks = {}
    for block, names in BLOCKS.items():
        blocks[block] = (
            sum(rows[n][2] for n in names),  # 6c measured
            sum(rows[n][-2] for n in names),  # floor
        )
    draft_floor = sum(rows[n][-1] for n in ("draft 3 layers+main_proj", "draft head",
                                            "markov x5"))
    rest_floor = sum(rows[n][-1] for n in ("target head", "accept + inputs"))
    blocks["draft graph"] = (DRAFT, draft_floor)
    blocks["eager + inter-graph"] = (STEP - DRAFT - VERIFY, rest_floor)
    # Window medians do not sum exactly to the verify replay span median.
    blocks["verify span - window sum"] = (
        VERIFY - sum(m for b, (m, _) in blocks.items() if b in BLOCKS),
        0.0,
    )
    floor = sum(f for _, f in blocks.values())
    print(f"context {a.context}: step 6c {STEP:.1f} us, floor {floor:.1f} us, "
          f"ratio {STEP / floor:.2f}; at AL 3.51: {3.51e6 / STEP:.0f} vs "
          f"{3.51e6 / floor:.0f} tok/s")
    print(f"{'block':32s} {'6c us':>8s} {'floor':>8s} {'gap':>8s} {'x floor':>8s} "
          f"{'step if only this block hits floor':>36s}")
    for b, (m, f) in blocks.items():
        ratio = f"{m / f:8.2f}" if f else f"{'-':>8s}"
        print(f"{b:32s} {m:8.1f} {f:8.1f} {m - f:8.1f} {ratio} {STEP - (m - f):36.1f}")
    measured = sum(BOUNDARY_KERNELS)
    bfloor = BOUNDARIES * (AR + 2 * H) + 2 * (AR + H)
    print(f"inside the windows: boundary kernels (AR, mHC, engram gather) "
          f"{measured:.1f} us/step busy vs floor {bfloor:.1f} us, gap {measured - bfloor:.1f}")
    moe_internals(a.launches)
    for target in (5000.0, 3500.0):
        print(f"{target:.0f} us: cut {STEP - target:.1f} us of the {STEP - floor:.1f} us "
              f"gap ({(STEP - target) / (STEP - floor) * 100:.0f}%); uniform "
              f"{target / floor:.2f}x floor per block")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Step delta vs kernel speedup through the DAG replay (README "Curves").

    imgpy -I curves.py [DATA_DIR] [OUT_DIR]

For back_half, w13_ring, w2_ring and humming: the matched kernels' work is
scaled by (1 - s) on every rank in both graphs (verify + post-forward), for
s = 0..50%; the replay re-times everything downstream, including off-chain
branches and the cross-rank collectives. Step delta = verify delta + post-
forward delta per (rank, launch) of run 27; reported as median and p10/p90 over
the 104 rank-launches, next to the chain-linear estimate (s x the kernel's work
on the binding chain, which assumes nothing else becomes critical). Also the
same for a fixed saving of X us per kernel instance. Writes curves.csv,
curves.svg and prints the table.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sim  # noqa: E402
from validate import binding_chain  # noqa: E402

KERNELS = {
    "back_half": r"^back_half_kernel$",
    "w13_ring": r"^w13_ring$",
    "w2_ring": r"^w2_ring$",
    "humming": r"^humming$",
}
SPEEDUPS = [0, 5, 10, 15, 20, 25, 30, 40, 50]
MINUS_US = [1, 2, 5, 10]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # dataviz categorical 1-4


def step_delta(graphs, base_spans, pattern, factor=1.0, minus_ns=0.0):
    total = 0.0
    for g, base in zip(graphs, base_spans):
        _, span = g.replay(sim.scaler(g, pattern, factor, minus_ns))
        total = total + (span - base)
    return total / 1e3  # us, [rank, launch]


def chain_work(graphs, pattern):
    """Matched kernels' work on each launch's binding chain, us [rank, launch]."""
    total = 0.0
    for g in graphs:
        hit = sim.match(g, pattern)
        end, _ = g.replay()
        n_rank, n_launch, _ = g.work.shape
        w = np.zeros((n_rank, n_launch))
        for ri in range(n_rank):
            for li in range(n_launch):
                c = binding_chain(g, end, ri, li)
                w[ri, li] = g.work[ri, li, c[hit[c]]].sum()
        total = total + w
    return total / 1e3


def svg(rows, path):
    w, h, ml, mr, mt, mb = 720, 420, 64, 140, 48, 52
    xmax = max(SPEEDUPS)
    ymin = min(r["median_us"] for r in rows)
    ymin = np.floor(ymin / 100) * 100
    x = lambda s: ml + (w - ml - mr) * s / xmax  # noqa: E731
    y = lambda v: mt + (h - mt - mb) * v / ymin  # noqa: E731
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'font-family="system-ui, sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="#fcfcfb"/>',
        f'<text x="{ml}" y="22" font-size="14" fill="#262625">Step delta vs '
        "kernel speedup (DAG replay of run 27 verify + post-forward graphs)</text>",
        f'<text x="{ml}" y="38" fill="#6b6a64">median over 104 rank-launches; '
        "MODEL on MEASURED node trace; no co-residency or cache model</text>",
    ]
    for v in np.arange(0, ymin - 1, -100):
        out.append(
            f'<line x1="{ml}" x2="{w - mr}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
            'stroke="#e6e5e0" stroke-width="1"/>'
            f'<text x="{ml - 8}" y="{y(v) + 4:.1f}" text-anchor="end" '
            f'fill="#6b6a64">{v:.0f}</text>'
        )
    out.append(
        f'<line x1="{ml}" x2="{w - mr}" y1="{y(-170):.1f}" y2="{y(-170):.1f}" '
        'stroke="#6b6a64" stroke-width="1" stroke-dasharray="4 4"/>'
        f'<line x1="{ml + 16}" x2="{ml + 26}" y1="{h - mb - 99}" '
        f'y2="{h - mb - 99}" stroke="#6b6a64" stroke-dasharray="3 2"/>'
        f'<text x="{ml + 32}" y="{h - mb - 95}" fill="#6b6a64">-170 µs: 2% of '
        "the 8.5 ms step (start bar)</text>"
    )
    for s in SPEEDUPS:
        out.append(
            f'<text x="{x(s):.1f}" y="{h - mb + 18}" text-anchor="middle" '
            f'fill="#6b6a64">{s}%</text>'
        )
    out.append(
        f'<text x="{(ml + w - mr) / 2}" y="{h - 12}" text-anchor="middle" '
        'fill="#262625">kernel work reduction</text>'
        f'<text x="16" y="{(mt + h - mb) / 2}" fill="#262625" '
        f'transform="rotate(-90 16 {(mt + h - mb) / 2})" text-anchor="middle">'
        "step delta, µs</text>"
    )
    for k, (name, color) in enumerate(zip(KERNELS, COLORS)):
        pts = [r for r in rows if r["kernel"] == name and r["mode"] == "scale"]
        line = " ".join(f"{x(r['value']):.1f},{y(r['median_us']):.1f}" for r in pts)
        out.append(
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        for r in pts:
            out.append(
                f'<circle cx="{x(r["value"]):.1f}" cy="{y(r["median_us"]):.1f}" r="4" '
                f'fill="{color}" stroke="#fcfcfb" stroke-width="2"><title>{name} '
                f"-{r['value']}%: {r['median_us']:.1f} µs (p10 {r['p10_us']:.1f}, "
                f"p90 {r['p90_us']:.1f}); chain-linear {r['linear_us']:.1f}</title>"
                "</circle>"
            )
        last = pts[-1]
        out.append(
            f'<text x="{x(last["value"]) + 8:.1f}" y="{y(last["median_us"]) + 4:.1f}" '
            f'fill="#262625">{name} {last["median_us"]:.0f}</text>'
        )
        ly = h - mb - 18 * (len(KERNELS) - k) - 4
        out.append(
            f'<rect x="{ml + 16}" y="{ly}" width="10" height="10" rx="2" '
            f'fill="{color}"/><text x="{ml + 32}" y="{ly + 9}" '
            f'fill="#262625">{name}</text>'
        )
    out.append("</svg>")
    Path(path).write_text("\n".join(out) + "\n")


def main():
    here = Path(__file__).parent
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "data"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else here
    graphs = [sim.load(data / f"run27-{r}.npz") for r in sim.ROLES]
    base = [g.replay()[1] for g in graphs]
    step = sum(base) / 1e3
    rows = []
    for name, pattern in KERNELS.items():
        on_chain = chain_work(graphs, pattern)
        total = sum(g.work[:, :, sim.match(g, pattern)].sum(2) for g in graphs) / 1e3
        for s in SPEEDUPS:
            d = step_delta(graphs, base, pattern, factor=1 - s / 100)
            rows.append(
                dict(
                    kernel=name,
                    mode="scale",
                    value=s,
                    median_us=float(np.median(d)),
                    p10_us=float(np.percentile(d, 10)),
                    p90_us=float(np.percentile(d, 90)),
                    linear_us=float(-np.median(on_chain) * s / 100),
                    all_work_us=float(-np.median(total) * s / 100),
                )
            )
        for m in MINUS_US:
            d = step_delta(graphs, base, pattern, minus_ns=m * 1e3)
            rows.append(
                dict(
                    kernel=name,
                    mode="minus_us",
                    value=m,
                    median_us=float(np.median(d)),
                    p10_us=float(np.percentile(d, 10)),
                    p90_us=float(np.percentile(d, 90)),
                    linear_us=float("nan"),
                    all_work_us=float("nan"),
                )
            )
        print(
            f"{name}: work per step {np.median(total):.1f} us, on the binding chain "
            f"{np.median(on_chain):.1f} us"
        )
    keys = list(rows[0])
    with open(out / "curves.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(
                ",".join(
                    f"{r[k]:.2f}" if isinstance(r[k], float) else str(r[k])
                    for k in keys
                )
                + "\n"
            )
    print(f"graph spans, median: verify + post-forward {np.median(step):.1f} us")
    print("kernel     mode      value  step delta us (p10, p90)   chain-linear")
    for r in rows:
        print(
            f"{r['kernel']:10s} {r['mode']:8s} {r['value']:5}  {r['median_us']:8.1f} "
            f"({r['p10_us']:7.1f}, {r['p90_us']:7.1f})   {r['linear_us']:8.1f}"
        )
    svg(rows, out / "curves.svg")


if __name__ == "__main__":
    main()

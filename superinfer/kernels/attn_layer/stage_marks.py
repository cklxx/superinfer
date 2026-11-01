# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only (CLAIMS.md record 4): where the complete regular layer
launch spends its span, stage by stage, at serving shapes.

One launch = front half + MLA + combine + wo_a + wo_b + the mHC coefficients
(today's default stack), 6 rows, each with 512 live compressed keys spread
over a cache of ``ctx // ratio`` positions, read flush (clean L2) before
every launch. Per launch the span (first CTA start to last CTA end) is cut at
the last CTA's completion of each stage, so the stages add up to the span:

- front: start -> last "front: q tiles done"
- MLA: -> last "MLA tasks done"
- combine: -> last "combine tasks done"
- wo_a: -> last "wo_a tile done"
- wo_b: -> last "end"

LATENCY.md section 5's rows (A, B+C+D, E+F) are printed too, as in amd #23.
The unmarked launch is also timed as graph replays. Outputs are checked
against the torch reference at each context before timing.

    python superinfer/kernels/attn_layer/stage_marks.py [--contexts 32768,...]
"""

import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_back_half as cb  # noqa: E402

bh = cb.bh
MARK = {i: k for k, (i, _) in enumerate(cb.MARKS)}
STAGES = (
    ("front", 16),
    ("MLA", 1),
    ("combine", 2),
    ("wo_a", 5),
    ("wo_b", 8),
)


def stage_table(at):
    """``at``: [launches, CTAs, marks] us after the first start. Returns
    per-launch stage durations (dict of arrays) and the span."""
    last = np.nanmax(at, axis=1)
    med = np.nanmedian(at, axis=1)
    prev = np.nanmin(at[:, :, MARK[0]], axis=1)
    out = {}
    for name, m in STAGES:
        done = last[:, MARK[m]]
        out[name] = done - prev
        prev = done
    out["span"] = last[:, MARK[8]] - np.nanmin(at[:, :, MARK[0]], axis=1)
    out["A front (median CTA)"] = med[:, MARK[16]]
    out["B+C+D"] = med[:, MARK[2]] - last[:, MARK[16]]
    out["E+F"] = last[:, MARK[8]] - med[:, MARK[2]]
    return out


def boot_share(x, span, rng, n=2000):
    i = rng.integers(0, x.size, (n, x.size))
    s = np.median(x[i], 1) / np.median(span[i], 1)
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--contexts", default="32768,136000,340000")
    ap.add_argument("--ratios", default="2,1")
    ap.add_argument("--launches", type=int, default=200)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--flush", default="read")
    ap.add_argument("--tol", type=float, default=5e-4)
    ap.add_argument("--mutant", action="store_true", help="drop a key in the reference")
    args = ap.parse_args()
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)
    gpu = torch.cuda.get_device_name()
    ok = True
    from superinfer.bench import mhc_stats_ref

    for ratio in map(int, args.ratios.split(",")):
        for ctx in map(int, args.contexts.split(",")):
            inp = cb.make_inputs(6, ratio, seed=ratio + 1, device=dev, ctx=ctx)
            packed = tuple(
                bh.pack_tiles(*bh.requant_exact(inp[k])) for k in ("wa", "wb")
            )
            want = cb.reference(inp, drop=1 if args.mutant else 0)
            got = cb.run_kernel(inp, packed)
            err = cb.rel(got["orot"], want["orot"])
            good = err <= args.tol
            ok &= good
            fa = cb.front_args(cb.make_front(inp, ratio + 11, dev))
            case = mhc_stats_ref.make_case(6, 1, dev)
            outs = [torch.empty(6, n, device=dev) for n in (4, 16, 4)]
            stats = (case["residual"], case["fn"], case["scale"], case["base"], *outs)
            out = torch.empty(6, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
            launch = partial(
                bh.launch, None, *cb.kernel_args(inp)[1:], *packed, out,
                front=fa, mhc_stats=stats,
            )  # fmt: skip
            t = cb.time_graph(launch, cb.make_flush(args.flush, dev), args.samples)
            at = cb.timeline(
                inp, packed, args.launches, ratio, args.flush, False, fa, True
            )
            tab = stage_table(at)
            med = {k: float(np.median(v)) for k, v in tab.items()}
            span = med["span"]
            label = f"ratio {ratio} ctx {ctx}"
            print(
                f"MEASURED {label}: mla vs reference {err:.2e} "
                f"({'ok' if good else 'FAIL'}); unmarked launch p10/p50/p90 "
                f"{t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f} us ({args.samples} graph "
                f"replays, flush {args.flush}, {gpu})"
            )
            parts = []
            for name, _ in STAGES:
                lo, hi = boot_share(tab[name], tab["span"], rng)
                parts.append(
                    f"{name} {med[name]:.2f} ({100 * med[name] / span:.0f}% "
                    f"[{100 * lo:.0f}, {100 * hi:.0f}])"
                )
            print(
                f"MEASURED {label} stages, us (share of span, 95% CI), "
                f"{args.launches} marked launches: "
                + " | ".join(parts)
                + f" | span {span:.2f}"
            )
            print(
                f"MEASURED {label} LATENCY rows: A {med['A front (median CTA)']:.2f}"
                f" | B+C+D {med['B+C+D']:.2f} | E+F {med['E+F']:.2f}"
            )
            top = max((med[n], n) for n, _ in STAGES)
            print(
                f"ATTN-STAGES {label}: dominant {top[1]} "
                f"{100 * top[0] / span:.0f}% of span {span:.2f} us"
            )
            del inp, want, got
            torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    verdict = "PASS" if ok else "FAIL"
    print(f"ATTN-STAGES {verdict} (outputs vs reference); peak {peak:.1f} GiB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

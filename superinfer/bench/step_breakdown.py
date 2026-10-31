# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whole-step breakdown of a DSV4.1 TP4 decode step from an nsys capture taken
with ``--cuda-graph-trace=node`` (one rank).

    python superinfer/bench/step_breakdown.py X.sqlite [--dev 0] \
        [--graph-steps graph_steps.txt]

Kernels are grouped per graph launch (the launch call's correlation id) and
labeled by node count. The two labels with the most busy time are the target
verify graph and the draft graph.

**Target launch.** Each launch is cut into a prologue (launch start to the first
``back_half_kernel``) and one window per layer (``back_half_kernel`` k to k + 1;
the last window runs to the launch end). Each window's wall time goes to the
highest-priority category running at that instant (``PRIO``), or to idle. So a
launch's rows add up to its span, with no double counting of side-stream
overlap.
- The attention row of window k goes to "attention, indexer layers" when layer
  k is an indexer layer, else to "attention, regular layers".
- Indexer kernels (scoring, top-k, compression) run before their layer's launch
  and keep their own row.

**Draft launch.** Its span plus the same categories.

**Per step** (target launch i start to target launch i + 1 start), the time
outside the target and draft spans is split into eager kernel busy time (the
union of eager intervals, clipped to those gaps) and idle.

Medians over launches/steps. ``--graph-steps`` adds the graph-trace totals
(``graph_steps.py``: verify, draft and step medians without node tracing),
since node tracing slows replay. Prints ``STEP-BREAKDOWN DONE``. stdlib only.
"""

import argparse
import collections
import sqlite3
import statistics

# First match wins: indexer keys come before the router's "topk" and the
# attention keys, so cooperative_topk and the MQA scoring stay indexer work.
CATS = (
    (
        "indexer",
        ("mqa", "cooperative_topk", "radix", "candidate", "indexer", "compress"),
    ),  # fmt: skip
    ("ring", ("w13_ring", "w13_act", "w2_ring", "w2_sum", "moe_fused_mul_sum")),
    (
        "router",
        ("_dsv4_topk", "moe_align", "count_and_sort", "topk", "router", "gate"),
    ),  # fmt: skip
    (
        "boundary",
        (
            "mhc",
            "hc_prenorm",
            "allreduce",
            "all_reduce",
            "nccl",
            "lamport",
            "oneshot",
            "one_shot",
        ),
    ),  # fmt: skip
    (
        "attn",
        ("back_half", "flash", "mla", "sparse", "attn", "rope", "kv_", "cache"),
    ),  # fmt: skip
    ("dense", ("humming", "act_and_mul", "gemm", "cutlass", "nvjet")),
)
PRIO = ("attn", "indexer", "ring", "router", "boundary", "dense", "glue")
INDEXER_LAYERS = frozenset((2, 8, 14, 20, 24, 28, 32, 36))
# SUPERINFER_MOE_D_LOG's probe (unmerged job packs) adds these between the
# router and the ring: a capture that has them overstates the step.
PROBE = "indexFuncSmallIndex"
ROWS = (
    "prologue",
    "attention, regular layers",
    "attention, indexer layers",
    "indexer kernels",
    "MoE ring (shared expert beside it)",
    "router",
    "AR/mHC boundaries",
    "dense, exposed (shared expert, linears)",
    "glue",
    "idle inside the graph",
)


def cat(name):
    low = name.lower()
    for c, keys in CATS:
        if any(k in low for k in keys):
            return c
    return "glue"


def med(xs):
    return statistics.median(xs) if xs else 0.0


def sweep(kernels, t0, t1):
    """Exclusive ns per category over [t0, t1)."""
    events = []
    for s, e, n in kernels:
        s, e = max(s, t0), min(e, t1)
        if s < e:
            events += [(s, 1, cat(n)), (e, -1, cat(n))]
    events += [(t0, 0, None), (t1, 0, None)]
    events.sort(key=lambda x: (x[0], x[1]))
    active, out, last = collections.Counter(), collections.Counter(), t0
    for t, d, c in events:
        if t > last:
            top = next((p for p in PRIO if active[p] > 0), "idle")
            out[top] += t - last
            last = t
        if c is not None:
            active[c] += d
    return out


def union_in(intervals, t0, t1):
    """Length of the union of intervals clipped to [t0, t1)."""
    total, end = 0, t0
    for s, e in sorted(intervals):
        s, e = max(s, end), min(e, t1)
        if s < e:
            total += e - s
            end = e
    return total


def target_rows(kernels):
    t0, t1 = kernels[0][0], max(e for _, e, _ in kernels)
    marks = [s for s, _, n in kernels if n == "back_half_kernel"]
    rows = collections.Counter()
    if not marks:
        return rows, 0
    x = sweep(kernels, t0, marks[0])
    rows["prologue"] += sum(x.values())
    for k, start in enumerate(marks):
        end = marks[k + 1] if k + 1 < len(marks) else t1
        x = sweep(kernels, start, end)
        layer = "indexer" if k in INDEXER_LAYERS else "regular"
        rows[f"attention, {layer} layers"] += x["attn"]
        rows["indexer kernels"] += x["indexer"]
        rows["MoE ring (shared expert beside it)"] += x["ring"]
        rows["router"] += x["router"]
        rows["AR/mHC boundaries"] += x["boundary"]
        rows["dense, exposed (shared expert, linears)"] += x["dense"]
        rows["glue"] += x["glue"]
        rows["idle inside the graph"] += x["idle"]
    return rows, len(marks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite")
    parser.add_argument("--dev", type=int, default=0)
    parser.add_argument("--graph-steps", help="graph_steps.py output (graph trace)")
    args = parser.parse_args()
    db = sqlite3.connect(f"file:{args.sqlite}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    api = {
        c: names.get(n, "?")
        for c, n in db.execute(
            "SELECT correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
        )
    }
    units, eager = collections.defaultdict(list), []
    for s, e, c, n in db.execute(
        "SELECT start, end, correlationId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL "
        "WHERE deviceId = ? ORDER BY start",
        (args.dev,),
    ):
        k = (s, e, names.get(n, "?"))
        (units[c] if "Graph" in api.get(c, "") else eager).append(k)
    by_label = collections.defaultdict(list)
    for kernels in units.values():
        by_label[len(kernels)].append(kernels)
    ranked = sorted(
        by_label, key=lambda g: -sum(e - s for k in by_label[g] for s, e, _ in k)
    )
    target, draft = by_label[ranked[0]], by_label[ranked[1]]
    target.sort(key=lambda k: k[0][0])

    per_launch = collections.defaultdict(list)
    spans, layers = [], []
    for kernels in target:
        rows, n = target_rows(kernels)
        layers.append(n)
        spans.append(max(e for _, e, _ in kernels) - kernels[0][0])
        for r in ROWS:
            per_launch[r].append(rows[r] / 1e3)
    dspans = [max(e for _, e, _ in k) - k[0][0] for k in draft]
    dcats = collections.defaultdict(list)
    for kernels in draft:
        x = sweep(kernels, kernels[0][0], max(e for _, e, _ in kernels))
        for c in (*PRIO, "idle"):
            dcats[c].append(x[c] / 1e3)

    # per step: target i start .. target i+1 start
    graph_iv = sorted((k[0][0], max(e for _, e, _ in k)) for k in (*target, *draft))
    eager_iv = [(s, e) for s, e, _ in eager]
    periods, outside, eager_busy = [], [], []
    for a, b in zip(target, target[1:]):
        t0, t1 = a[0][0], b[0][0]
        inside = union_in(graph_iv, t0, t1)
        gaps, cur = [], t0
        for s, e in graph_iv:
            if e <= t0 or s >= t1:
                continue
            if s > cur:
                gaps.append((cur, s))
            cur = max(cur, e)
        if cur < t1:
            gaps.append((cur, t1))
        busy = sum(union_in(eager_iv, g0, g1) for g0, g1 in gaps)
        periods.append((t1 - t0) / 1e3)
        outside.append((t1 - t0 - inside) / 1e3)
        eager_busy.append(busy / 1e3)

    probe = med([sum(PROBE in n for _, _, n in k) for k in target])
    print(
        f"target graph{ranked[0]}: {len(target)} launches, back_half per launch "
        f"{med(layers):.0f}; draft graph{ranked[1]}: {len(draft)} launches"
    )
    print(
        f"probe kernels ({PROBE}) per target launch: {probe:.0f}"
        f"{'  WARNING: probe on, step overstated' if probe else ''}"
    )
    print(
        "MEASURED node trace, medians (us). Rows of one target launch add up to "
        "its span; per-row medians need not."
    )
    print(f"  {'row':42s} {'us/step':>9s}")
    for r in ROWS:
        print(f"  {r:42s} {med(per_launch[r]):9.1f}")
    print(f"  {'target launch span':42s} {med(spans) / 1e3:9.1f}")
    print(f"  {'sum of row medians':42s} {sum(med(per_launch[r]) for r in ROWS):9.1f}")
    print(f"  {'draft graph span':42s} {med(dspans) / 1e3:9.1f}")
    for c in (*PRIO, "idle"):
        print(f"    draft {c:34s} {med(dcats[c]):9.1f}")
    print(f"  {'outside the graphs (per step)':42s} {med(outside):9.1f}")
    print(f"    {'eager kernel busy (clipped to gaps)':40s} {med(eager_busy):9.1f}")
    idle = [o - b for o, b in zip(outside, eager_busy)]
    print(f"    {'idle (no kernel on this GPU)':40s} {med(idle):9.1f}")
    print(
        f"  {'step (target start to next target start)':42s} {med(periods):9.1f}"
        f"  over {len(periods)} steps"
    )
    if args.graph_steps:
        print("MEASURED graph trace (graph_steps.py, no node tracing):")
        with open(args.graph_steps) as f:
            for line in f:
                if "median" in line or "step" in line:
                    print("  " + line.rstrip())
    print("STEP-BREAKDOWN DONE")


if __name__ == "__main__":
    main()

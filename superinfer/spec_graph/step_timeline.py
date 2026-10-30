# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host vs GPU timeline of decode steps from an nsys sqlite export.

Needs `nsys profile -t cuda --cuda-graph-trace=node` (CUDA API + graph nodes).
Every GPU op is grouped by the CUDA API call that launched it (correlation id):
one unit per graph launch, kernel launch or copy. Steps start at the anchor
unit, by default the graph with the largest total GPU time (the target verify
graph). Times are relative to the anchor's GPU end ``E``: negative means the
host had already submitted that work while the GPU was still on the target.

Usage: step_timeline.py SQLITE [--device 0] [--anchor-kernel REGEX] [--show 2]
    [--graph-kernels]  (per kernel of each graph in a step, the anchor included)
    [--graph-sequence LABEL]  (mean GPU time per node position of one graph)
    [--graph-gaps LABEL ...]  (largest GPU-idle gaps inside a graph; "anchor" ok)
"""

import argparse
import sqlite3
from collections import defaultdict
from statistics import median

import regex as re

SYNC_CALLS = re.compile(
    r"cuda(Stream|Event|Device|Ctx)Synchronize|cudaMemcpy(_v\d+)?$|cudaMemcpy2D(_v\d+)?$"
)


def load(path: str, device: int):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    ops = []
    for start, end, corr, name in db.execute(
        "SELECT start, end, correlationId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"
        " WHERE deviceId = ?",
        (device,),
    ):
        ops.append((start, end, corr, names.get(name, "?")))
    for table, label in (("MEMCPY", "memcpy"), ("MEMSET", "memset")):
        for start, end, corr in db.execute(
            f"SELECT start, end, correlationId FROM CUPTI_ACTIVITY_KIND_{table}"
            " WHERE deviceId = ?",
            (device,),
        ):
            ops.append((start, end, corr, label))
    api = {}
    tids = set()
    for start, end, corr, tid, name in db.execute(
        "SELECT start, end, correlationId, globalTid, nameId"
        " FROM CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        api[corr] = (start, end, tid, names.get(name, "?"))
    launch_tids = {api[c][2] for _, _, c, _ in ops if c in api}
    syncs = []
    for corr, (start, end, tid, name) in api.items():
        if tid in launch_tids and SYNC_CALLS.search(name):
            syncs.append((start, end, name))
            tids.add(tid)
    return ops, api, sorted(syncs)


def units_of(ops, api):
    by_corr = defaultdict(list)
    for op in ops:
        by_corr[op[2]].append(op)
    units = []
    for corr, group in by_corr.items():
        group.sort()
        call = api.get(corr, (None, None, None, "?"))
        graph = "Graph" in call[3]
        label = f"graph{len(group)}" if graph else group[0][3][:40]
        units.append(
            {
                "gpu_start": group[0][0],
                "gpu_end": max(op[1] for op in group),
                "label": label,
                "first": group[0][3],
                "api_start": call[0],
                "api_end": call[1],
                "ops": [(op[0], op[1]) for op in group],
                "names": [op[3] for op in group],
            }
        )
    units.sort(key=lambda u: u["gpu_start"])
    return units


def busy(intervals, lo, hi):
    merged = []
    for start, end in sorted(intervals):
        start, end = max(start, lo), min(end, hi)
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def graph_kernels(units) -> None:
    """Per graph label: each kernel's mean GPU time and calls per launch, in
    order of first appearance (time in the graph = busy, not span)."""
    by_label = defaultdict(list)
    for u in units:
        if u["label"].startswith("graph"):
            by_label[u["label"]].append(u)
    for label, launches in sorted(by_label.items()):
        n = len(launches)
        total = defaultdict(float)
        calls = defaultdict(int)
        order: dict[str, int] = {}
        for u in launches:
            for i, ((s, e), name) in enumerate(zip(u["ops"], u["names"])):
                total[name] += e - s
                calls[name] += 1
                order.setdefault(name, i)
        span = median(u["gpu_end"] - u["gpu_start"] for u in launches) / 1e3
        busy_us = sum(total.values()) / n / 1e3
        print(
            f"\n{label}: {n} launches, median span {span:.1f} us, "
            f"kernel busy {busy_us:.1f} us/launch"
        )
        print("  first   us/launch  calls/launch  kernel")
        for name in sorted(total, key=order.get):
            print(
                f"  {order[name]:5d}  {total[name] / n / 1e3:10.2f}  "
                f"{calls[name] / n:12.2f}  {name[:70]}"
            )


def graph_sequence(launches) -> None:
    """Mean GPU time per node position over launches of one graph label."""
    n = len(launches)
    total = defaultdict(float)
    names: dict[int, str] = {}
    for u in launches:
        for i, ((s, e), name) in enumerate(zip(u["ops"], u["names"])):
            total[i] += e - s
            names[i] = name
    print(f"\n{n} launches: node, mean us, kernel")
    for i in sorted(total):
        print(f"  {i:4d} {total[i] / n / 1e3:8.2f}  {names[i][:70]}")


def graph_gaps(launches, top: int = 25) -> None:
    """Mean GPU idle per node position inside launches of one graph label: the
    gap before a node that starts after every earlier node ended (all streams).
    """
    n = len(launches)
    total = defaultdict(float)
    names: dict[int, tuple[str, str]] = {}
    for u in launches:
        ops = list(zip(u["ops"], u["names"]))
        end, prev = ops[0][0][1], ops[0][1]
        for i, ((s, e), name) in enumerate(ops[1:], 1):
            if s > end:
                total[i] += s - end
                names[i] = (prev, name)
            if e > end:
                end, prev = e, name
    idle = sum(total.values()) / n / 1e3
    print(
        f"\n{n} launches: {idle:.1f} us idle per launch; largest gaps (node, mean us):"
    )
    for i in sorted(total, key=lambda k: -total[k])[:top]:
        prev, name = names[i]
        print(f"  {i:4d} {total[i] / n / 1e3:8.2f}  {prev[:40]} -> {name[:40]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--anchor-kernel", help="regex on a unit's first kernel")
    parser.add_argument("--show", type=int, default=2, help="steps to print in full")
    parser.add_argument("--min-gap-us", type=float, default=2.0)
    parser.add_argument("--graph-kernels", action="store_true")
    parser.add_argument("--graph-sequence", metavar="LABEL", help="e.g. graph131")
    parser.add_argument("--graph-gaps", metavar="LABEL", action="append", default=[])
    args = parser.parse_args()

    ops, api, syncs = load(args.sqlite, args.device)
    units = units_of(ops, api)
    if args.anchor_kernel:
        pattern = re.compile(args.anchor_kernel)
        anchors = [u for u in units if pattern.search(u["first"])]
    else:
        total = defaultdict(float)
        for u in units:
            if u["label"].startswith("graph"):
                total[u["label"]] += u["gpu_end"] - u["gpu_start"]
        target = max(total, key=total.get)
        anchors = [u for u in units if u["label"] == target]
    print(
        f"device {args.device}: {len(units)} launch units, {len(anchors)} anchors "
        f"({anchors[0]['label']})"
    )

    steps = []
    index = {id(u): i for i, u in enumerate(units)}
    for a, b in zip(anchors, anchors[1:]):
        lo, hi = a["gpu_start"], b["gpu_start"]
        inner = units[index[id(a)] + 1 : index[id(b)]]
        steps.append((a, b, inner, hi - lo))
    period = median(s[3] for s in steps)
    steady = [s for s in steps if s[3] < 1.5 * period]
    print(
        f"steps: {len(steps)}, steady (< 1.5x median {period / 1e3:.1f} us): "
        f"{len(steady)}"
    )

    rows = defaultdict(list)
    gaps = defaultdict(list)
    for a, b, inner, length in steady:
        end = a["gpu_end"]
        rows["step"].append(length)
        rows["target GPU"].append(end - a["gpu_start"])
        merged = busy(
            [iv for u in [a, *inner] for iv in u["ops"]], a["gpu_start"], b["gpu_start"]
        )
        rows["GPU idle"].append(length - sum(e - s for s, e in merged))
        if inner:
            rows["post-region GPU span"].append(inner[-1]["gpu_end"] - end)
            rows["post units"].append(len(inner))
            first = next((u for u in inner if u["api_start"]), None)
            last = max((u for u in inner if u["api_end"]), key=lambda u: u["api_end"])
            if first:
                rows["host submits first post unit (rel E)"].append(
                    first["api_start"] - end
                )
                rows["host submits last post unit (rel E)"].append(
                    last["api_end"] - end
                )
        if b["api_start"]:
            rows["host submits next target (rel E)"].append(b["api_start"] - end)
            rows["next target: GPU start - host submit"].append(
                b["gpu_start"] - b["api_start"]
            )
        if a["api_start"]:
            rows["host step period (target submit to submit)"].append(
                (b["api_start"] or 0) - a["api_start"]
            )
        sync = sum(
            min(e, b["gpu_start"]) - max(s, a["gpu_start"])
            for s, e, _ in syncs
            if e > a["gpu_start"] and s < b["gpu_start"]
        )
        rows["host blocked in sync calls"].append(sync)
        # Each idle gap: which units border it and whether the host was late.
        seq = [a, *inner, b]
        for (s0, e0), (s1, _) in zip(merged, merged[1:] + [[b["gpu_start"], 0]]):
            gap = s1 - e0
            if gap < args.min_gap_us * 1e3:
                continue
            nxt = next((u for u in seq if u["gpu_start"] >= s1), b)
            prv = max(
                (u for u in seq if u["gpu_start"] < s1), key=lambda u: u["gpu_end"]
            )
            late = nxt["api_start"] is not None and nxt["api_start"] > e0
            key = f"{prv['label']} -> {nxt['label']}"
            gaps[key].append((gap, late))

    print("\nper step, median us (n steps):")
    for name, values in rows.items():
        scale = 1 if name == "post units" else 1e3
        print(f"  {median(values) / scale:10.1f}  {name} ({len(values)})")
    print("\nGPU idle gaps by neighbours: total us/step, count/step, host-late share")
    n = len(steady)
    by_total = sorted(gaps.items(), key=lambda kv: -sum(g for g, _ in kv[1]))
    for key, values in by_total:
        total = sum(g for g, _ in values) / n / 1e3
        if total < 1:
            continue
        late = sum(1 for _, x in values if x) / len(values)
        print(
            f"  {total:8.1f} us  {len(values) / n:5.2f}/step  late {late:4.0%}  {key}"
        )

    inner_units = [u for a, _, inner, _ in steady for u in (a, *inner)]
    if args.graph_kernels:
        graph_kernels(inner_units)
    if args.graph_sequence:
        graph_sequence([u for u in inner_units if u["label"] == args.graph_sequence])
    for label in args.graph_gaps:
        label = anchors[0]["label"] if label == "anchor" else label
        print(f"\n{label}:", end="")
        graph_gaps([u for u in inner_units if u["label"] == label])

    for a, b, inner, _ in steady[len(steady) // 2 : len(steady) // 2 + args.show]:
        t0 = a["gpu_start"]
        print(
            f"\nstep at {t0}: unit, GPU start/end, host API start/end (us rel "
            "target GPU start)"
        )
        for u in [a, *inner, b]:
            host = (
                f"{(u['api_start'] - t0) / 1e3:9.1f} {(u['api_end'] - t0) / 1e3:9.1f}"
                if u["api_start"]
                else "        -         -"
            )
            print(
                f"  {(u['gpu_start'] - t0) / 1e3:9.1f} {(u['gpu_end'] - t0) / 1e3:9.1f}"
                f"  {host}  {u['label']}"
            )
        for s, e, name in syncs:
            if e > t0 and s < b["gpu_start"]:
                print(f"  sync {(s - t0) / 1e3:9.1f} {(e - t0) / 1e3:9.1f}  {name}")


if __name__ == "__main__":
    main()

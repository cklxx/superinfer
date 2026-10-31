# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request ITL of arm B vs arm A by ISL band, from two aiperf profile_export.jsonl.

Profiling rows match on (source_trace_id, turn_index, source_outer_idx) when those
are unique in both files, else by request order (recorded replays without trace ids;
ab_real.py checks the order pairing on keys and ISL).
"""

import argparse
import json
from pathlib import Path

import numpy as np

EDGES = [0, 32_768, 65_536, 131_072, 196_608, 262_144, 10**7]


def load(path: Path) -> list:
    rows = []
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            m, md = r["metrics"], r["metadata"]
            if md.get("benchmark_phase") != "profiling":
                continue
            if "inter_token_latency" not in m:
                continue
            key = (
                md.get("source_trace_id"),
                md.get("turn_index"),
                md.get("source_outer_idx"),
            )
            value = (
                m["input_sequence_length"]["value"],
                m["inter_token_latency"]["value"],
            )
            rows.append((md.get("request_start_ns", 0), key, value))
    rows.sort(key=lambda t: t[0])
    return rows


def by_key(rows: list, use_ids: bool) -> dict:
    if use_ids:
        return {key: value for _, key, value in rows}
    return {i: value for i, (_, _, value) in enumerate(rows)}


def unique_ids(rows: list) -> bool:
    keys = [key for _, key, _ in rows]
    return all(k[0] is not None for k in keys) and len(set(keys)) == len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path, help="base profile_export.jsonl")
    parser.add_argument("b", type=Path, help="arm profile_export.jsonl")
    args = parser.parse_args()
    rows_a, rows_b = load(args.a), load(args.b)
    use_ids = unique_ids(rows_a) and unique_ids(rows_b)
    a, b = by_key(rows_a, use_ids), by_key(rows_b, use_ids)
    keys = sorted(set(a) & set(b), key=lambda k: a[k][0])
    pairing = "trace ids" if use_ids else "request order"
    print(f"matched {len(keys)} of {len(a)} / {len(b)} requests by {pairing}")
    print(
        f"{'ISL bin':>17} {'n':>3} {'ITL A ms':>9} {'ITL B ms':>9} "
        f"{'B/A-1 %':>8} {'paired med %':>12}"
    )
    for lo, hi in zip(EDGES, EDGES[1:]):
        band = [k for k in keys if lo <= a[k][0] < hi]
        if not band:
            continue
        ia = np.array([a[k][1] for k in band])
        ib = np.array([b[k][1] for k in band])
        print(
            f"{lo:>8}-{hi:<8} {len(band):>3} {ia.mean():9.3f} {ib.mean():9.3f} "
            f"{100 * (ib.mean() / ia.mean() - 1):8.2f} "
            f"{100 * np.median(ib / ia - 1):12.2f}"
        )
    ia = np.array([a[k][1] for k in keys])
    ib = np.array([b[k][1] for k in keys])
    isl = np.array([a[k][0] for k in keys])
    corr = np.corrcoef(isl, ib / ia)[0, 1]
    print(f"all: ITL A {ia.mean():.3f} B {ib.mean():.3f}; corr(ISL, B/A) {corr:.3f}")


if __name__ == "__main__":
    main()

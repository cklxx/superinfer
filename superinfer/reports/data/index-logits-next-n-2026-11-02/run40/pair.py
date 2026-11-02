#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request pairing of two aiperf profile_export.jsonl runs (run 40
synthetic gate, defaults vs SUPERINFER_INDEX_LOGITS_NEXT_N6=1). The k-th
occurrence of each (source trace, turn) key in one run is paired with the
k-th in the other: request order differs between the runs, and keys repeat.
Bootstrap CI (5000 resamples, seed 0) on the median on/off ratio of
output_token_throughput_per_user. Pure Python.

    python pair.py defaults/profile_export.jsonl n6/profile_export.jsonl
"""

import json
import random
import statistics as st
import sys
from collections import defaultdict


def load(path):
    rows = sorted(
        (json.loads(line) for line in open(path)),
        key=lambda r: r["metadata"]["request_start_ns"],
    )
    out = defaultdict(list)
    for r in rows:
        if r["metadata"].get("phase_kind") != "profiling":
            continue
        m = r["metrics"]
        key = (r["metadata"]["source_trace_id"], r["metadata"]["turn_index"])
        out[key].append(
            (
                m.get("output_token_throughput_per_user", {}).get("value"),
                m.get("input_sequence_length", {}).get("value"),
            )
        )
    return out


def ci(xs, rng):
    meds = sorted(st.median(rng.choices(xs, k=len(xs))) for _ in range(5000))
    return meds[125], meds[4874]


def main():
    off, on = load(sys.argv[1]), load(sys.argv[2])
    pairs = [
        (b / a, isl)
        for key, rows in off.items()
        for (a, isl), (b, _) in zip(rows, on.get(key, []))
        if a and b
    ]
    rng = random.Random(0)
    print(
        f"pairs {len(pairs)} (off {sum(map(len, off.values()))}, "
        f"on {sum(map(len, on.values()))}); ISL p50 "
        f"{st.median(i for _, i in pairs if i):.0f}"
    )
    for name, xs in (
        ("all", [r for r, _ in pairs]),
        ("ISL >= 100K", [r for r, i in pairs if i and i >= 100_000]),
        ("ISL < 100K", [r for r, i in pairs if i and i < 100_000]),
    ):
        lo, hi = ci(xs, rng)
        print(
            f"MEASURED {name}: n {len(xs)}, per-request median on/off "
            f"{st.median(xs):.4f}, CI95 [{lo:.4f}, {hi:.4f}], mean {st.mean(xs):.4f}"
        )


if __name__ == "__main__":
    main()

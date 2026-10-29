# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-kernel median duration (us) inside chosen verify-graph windows, same
window convention as segment.py. Kernels are keyed by name and occurrence.

Usage: window_kernels.py TRACE.sqlite GRAPH_KERNELS WINDOW [WINDOW ...]
"""

import argparse
import sqlite3
from collections import defaultdict
from statistics import median


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite")
    parser.add_argument("graph_kernels", type=int)
    parser.add_argument("windows", type=int, nargs="+")
    args = parser.parse_args()
    db = sqlite3.connect(f"file:{args.sqlite}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    ops = defaultdict(list)
    for s, e, c, n in db.execute(
        "SELECT start, end, correlationId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"
        " WHERE deviceId = 0"
    ):
        ops[c].append((s, e, names.get(n, "?")))
    per = {w: defaultdict(list) for w in args.windows}
    for replay in ops.values():
        if len(replay) != args.graph_kernels:
            continue
        replay.sort()
        ends = [e for _, e, n in replay if n.startswith("mhc_pre_big_fuse")]
        edges = [replay[0][0], *ends, max(e for _, e, _ in replay)]
        for w in args.windows:
            lo, hi = edges[w + 1], edges[w + 2]
            seen = defaultdict(int)
            for s, e, n in replay:
                if lo < e <= hi:
                    seen[n] += 1
                    per[w][(n[:48], seen[n])].append((e - s) / 1e3)
    for w in args.windows:
        rows = sorted(per[w].items(), key=lambda x: -median(x[1]))
        total = sum(median(v) for _, v in rows)
        print(f"window {w}: {len(rows)} kernels, sum of medians {total:.1f} us")
        for (n, i), v in rows:
            print(f"  {median(v):7.2f}  {n}#{i}")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split each target-verify graph replay of a job 8 nsys sqlite into sublayer
windows and print per-window medians as JSON.

Window k runs from the end of mhc_pre_big_fuse #k to the end of #k+1, so each
sublayer owns its trailing boundary (all-reduce, mHC). Window -1 is graph start
to the end of #0; the last window ends at the graph's last op. With 40 layers
there are 80 boundaries: window 2i is layer i's attention, 2i+1 its MoE.

Usage: segment.py TRACE.sqlite GRAPH_KERNELS [--device 0]
"""

import argparse
import json
import sqlite3
from collections import defaultdict
from statistics import median


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite")
    parser.add_argument("graph_kernels", type=int)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    db = sqlite3.connect(f"file:{args.sqlite}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    ops = defaultdict(list)
    for s, e, c, n in db.execute(
        "SELECT start, end, correlationId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"
        " WHERE deviceId = ?",
        (args.device,),
    ):
        ops[c].append((s, e, names.get(n, "?")))
    replays = {c for c, v in ops.items() if len(v) == args.graph_kernels}
    for table in ("MEMCPY", "MEMSET"):
        for s, e, c in db.execute(
            f"SELECT start, end, correlationId FROM CUPTI_ACTIVITY_KIND_{table}"
            " WHERE deviceId = ?",
            (args.device,),
        ):
            if c in replays:
                ops[c].append((s, e, table.lower()))

    windows = defaultdict(lambda: defaultdict(list))
    boundaries = set()
    for c in replays:
        replay = sorted(ops[c])
        ends = [e for _, e, n in replay if n.startswith("mhc_pre_big_fuse")]
        boundaries.add(len(ends))
        edges = [replay[0][0], *ends, max(e for _, e, _ in replay)]
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            busy, last = 0, lo
            for s, e, _ in replay:
                s, e = max(s, last), min(e, hi)
                if e > s:
                    busy += e - s
                    last = e
            windows[k - 1]["span"].append((hi - lo) / 1e3)
            windows[k - 1]["busy"].append(busy / 1e3)
    out = {
        "replays": len(replays),
        "boundaries": sorted(boundaries),
        "windows": {
            k: {key: median(v) for key, v in w.items()}
            for k, w in sorted(windows.items())
        },
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

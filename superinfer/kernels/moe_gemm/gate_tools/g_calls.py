# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-kernel durations and MoE spans from an nsys sqlite export of graph_proxy.

usage: g_calls.py FILE.sqlite

Span = first ring kernel (w13_ring / merged_ring) start to the next w2_sum end
on the same stream. Chain tails as in tails.py: act tail = w13_act end -
w13_ring end, W2-after-act = w2_ring end - w13_act end, sum tail = w2_sum end -
w2_ring end. Other kernels (side stream) are listed by name with their stream.
"""

import sqlite3
import statistics as st
import sys
from collections import defaultdict

RING = ("w13_ring", "w13_act", "w2_ring", "w2_sum", "merged_ring")


def short(name):
    for r in RING:
        if r in name:
            return r
    return name[:60]


db = sqlite3.connect(sys.argv[1])
rows = db.execute(
    "SELECT k.start, k.end, k.streamId, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
    "JOIN StringIds s ON s.id = COALESCE(k.demangledName, k.shortName) "
    "WHERE k.graphNodeId IS NOT NULL ORDER BY k.start"
).fetchall()
dur = defaultdict(list)
streams = defaultdict(set)
for s0, s1, sid, name in rows:
    n = short(name)
    dur[n].append((s1 - s0) / 1e3)
    streams[n].add(sid)
print("kernel durations (us): median p10 p90 count streams")
for n, v in sorted(dur.items(), key=lambda kv: -st.median(kv[1]) * len(kv[1])):
    v = sorted(v)
    print(
        f"  {n:60s} {st.median(v):8.2f} {v[len(v) // 10]:8.2f} "
        f"{v[len(v) * 9 // 10]:8.2f} {len(v):6d} {sorted(streams[n])}"
    )
spans, act, w2a, sm = [], [], [], []
by_stream = defaultdict(list)
for s0, s1, sid, name in rows:
    n = short(name)
    if n in RING:
        by_stream[sid].append((n, s0, s1))
for seq in by_stream.values():
    i = 0
    while i < len(seq):
        n, s0, _ = seq[i]
        if n in ("w13_ring", "merged_ring"):
            ends = {}
            j = i
            while j < len(seq):
                ends[seq[j][0]] = seq[j][2]
                if seq[j][0] == "w2_sum":
                    break
                j += 1
            if "w2_sum" in ends:
                spans.append((ends["w2_sum"] - s0) / 1e3)
                if "w13_act" in ends:
                    act.append((ends["w13_act"] - ends["w13_ring"]) / 1e3)
                    w2a.append((ends["w2_ring"] - ends["w13_act"]) / 1e3)
                    sm.append((ends["w2_sum"] - ends["w2_ring"]) / 1e3)
                else:
                    sm.append((ends["w2_sum"] - ends["merged_ring"]) / 1e3)
            i = j + 1
        else:
            i += 1
print(f"MoE span median {st.median(spans):.2f} us over {len(spans)} calls")
if act:
    print(
        f"tails median: act {st.median(act):.2f}  W2-after-act {st.median(w2a):.2f}"
        f"  sum {st.median(sm):.2f}"
    )
elif sm:
    print(f"tails median: sum after merged {st.median(sm):.2f}")

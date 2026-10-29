"""prof_step.py BASE.sqlite [DEVICE]: per-step breakdown of an nsys capture of the vLLM V4.1 server.

Kernels launched by one cudaGraphLaunch share its correlationId, so every graph replay on DEVICE (default 0) becomes
one group; eager kernels group by their own launch. A "step" runs from one target-verify graph replay (the largest
graph by kernel count) to the next. Prints: step time and GPU-busy time per step, then per kernel name the median
time per step inside each graph kind and outside graphs.
"""
import bisect
import collections
import sqlite3
import statistics
import sys

db = sqlite3.connect(sys.argv[1])
dev = int(sys.argv[2]) if len(sys.argv) > 2 else 0
names = dict(db.execute("select id, value from StringIds"))
k = db.execute(
    "select start, end, correlationId, shortName, demangledName, graphId from CUPTI_ACTIVITY_KIND_KERNEL "
    "where deviceId = ? order by start", (dev,)).fetchall()
rt = dict(db.execute(
    "select r.correlationId, s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId = s.id"))
print(f"device {dev}: {len(k)} kernels")

groups = collections.OrderedDict()  # correlationId -> kernels, in first-start order
for row in k:
    groups.setdefault(row[2], []).append(row)
graph_groups = [(cid, ks) for cid, ks in groups.items() if "GraphLaunch" in rt.get(cid, "")]
sizes = collections.Counter(len(ks) for _, ks in graph_groups)
print("graph replays by kernel count:", sizes.most_common(8))
target_n = max(sizes, key=lambda n: (n * sizes[n] > 0, n))  # largest graph = target verify
# a graph "kind" = its kernel count; the target is the biggest frequent one
frequent = [n for n, c in sizes.items() if c >= 10]
target_n = max(frequent) if frequent else target_n
print("target-verify graph size:", target_n)

starts = [ks[0][0] for _, ks in graph_groups if len(ks) == target_n]
kstart = [r[0] for r in k]
steps = []
for a, b in zip(starts, starts[1:]):
    sel = k[bisect.bisect_left(kstart, a):bisect.bisect_left(kstart, b)]
    busy, last_end = 0, a
    for s, e, *_ in sel:  # union of kernel intervals
        if e > last_end:
            busy += e - max(s, last_end)
            last_end = e
    steps.append((a, b, sel, busy))
dur = [(b - a) / 1e3 for a, b, _, _ in steps]
busy = [bz / 1e3 for *_, bz in steps]
print(f"steps: {len(steps)}  step time median {statistics.median(dur):.1f} us  p90 "
      f"{sorted(dur)[int(0.9 * len(dur))]:.1f} us  GPU busy median {statistics.median(busy):.1f} us "
      f"(idle {statistics.median(d - b for d, b in zip(dur, busy)):.1f} us)")

cid_kind = {}
for cid, ks in groups.items():
    if "GraphLaunch" in rt.get(cid, ""):
        cid_kind[cid] = f"graph{len(ks)}"
    else:
        cid_kind[cid] = "eager"
per = collections.defaultdict(list)  # (kind, name) -> per-step totals
for a, b, sel, _ in steps:
    tot = collections.Counter()
    for s, e, cid, sn, dn, gid in sel:
        tot[(cid_kind[cid], names.get(sn, str(sn)))] += (e - s) / 1e3
    for key in set(per) | set(tot):
        per[key].append(tot.get(key, 0.0))
rows = sorted(((statistics.median(v), kd, nm, len([x for x in v if x])) for (kd, nm), v in per.items()), reverse=True)
kind_tot = collections.Counter()
for med, kd, nm, n in rows:
    kind_tot[kd] += med
print("median us per step by launch kind:", {kd: round(t, 1) for kd, t in kind_tot.most_common()})
print(f"{'us/step':>9} {'kind':>10} {'steps':>5}  kernel")
for med, kd, nm, n in rows[:60]:
    print(f"{med:9.1f} {kd:>10} {n:5d}  {nm[:110]}")

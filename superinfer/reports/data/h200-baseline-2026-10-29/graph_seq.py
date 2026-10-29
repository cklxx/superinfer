"""graph_seq.py BASE.sqlite DEVICE N: for every replay of the N-kernel CUDA graph on DEVICE, the kernel at each
position (graph order = start order within the replay); prints position, name, median and p90 us over replays."""
import collections, sqlite3, statistics, sys
db = sqlite3.connect(sys.argv[1]); dev = int(sys.argv[2]); n = int(sys.argv[3])
names = dict(db.execute("select id, value from StringIds"))
rt = dict(db.execute("select r.correlationId, s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId = s.id"))
g = collections.defaultdict(list)
for s, e, cid, sn in db.execute("select start, end, correlationId, shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start", (dev,)):
    if "GraphLaunch" in rt.get(cid, ""):
        g[cid].append((s, e, names.get(sn, str(sn))))
reps = [ks for ks in g.values() if len(ks) == n]
print(f"# device {dev} graph{n}: {len(reps)} replays; columns: pos name median_us p90_us start_offset_median_us")
for i in range(n):
    d = sorted((r[i][1] - r[i][0]) / 1e3 for r in reps)
    off = statistics.median((r[i][0] - r[0][0]) / 1e3 for r in reps)
    names_i = collections.Counter(r[i][2] for r in reps).most_common(1)[0][0]
    print(f"{i}\t{names_i[:90]}\t{statistics.median(d):.2f}\t{d[int(0.9*len(d))]:.2f}\t{off:.1f}")

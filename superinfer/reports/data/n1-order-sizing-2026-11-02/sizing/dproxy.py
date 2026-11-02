"""Is order A confounded by route size? (python -I -B dproxy.py order.json TRACE.sqlite... > dproxy.txt)

w2_ring and w2_sum run after w13_ring, when the shared chain has ended in every order
(shared W2 ends ~47.6 µs vs ring end ~50), so their durations track the routed work D
rather than co-running. MEASURED medians per order, plus same-layer paired differences
(each A/B layer minus the median of >= 5 normal-order instances of the same layer index
on the same rank and trace, layer index from 800 µs step splits as in paired.py).
"""
import bisect
import collections
import json
import sqlite3
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modes_lib import mode  # noqa: E402

d = json.load(open(sys.argv[1]))
kern = {}
for f in sys.argv[2:]:
    c = sqlite3.connect(f'file:{f}?mode=ro', uri=True)
    q = '''select k.deviceId,k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k
           join StringIds s on s.id=k.demangledName
           where s.value like '%stream::w13_ring%' or s.value like '%stream::w2_ring%'
              or s.value like '%stream::w2_sum%' order by k.deviceId,k.start'''
    for dev, s, e, n in c.execute(q):
        kind = 'w13' if 'w13_ring' in n else 'w2' if 'w2_ring' in n else 'sum'
        kern.setdefault((Path(f).name, dev, kind), []).append((s, e))

def after(tr, dev, kind, t):
    rows = kern.get((tr, dev, kind), [])
    i = bisect.bisect_left(rows, (t, 0))
    return rows[i] if i < len(rows) else None

for r in d['rows']:
    ring_start = r['abs_xr'] + r['ring'][0] * 1e3
    w13 = after(r['trace'], r['dev'], 'w13', ring_start - 50)
    w2 = after(r['trace'], r['dev'], 'w2', ring_start)
    sm = after(r['trace'], r['dev'], 'sum', ring_start)
    r['w13_us'] = (w13[1] - w13[0]) / 1e3 if w13 else None
    r['w2_us'] = (w2[1] - w2[0]) / 1e3 if w2 else None
    r['sum_us'] = (sm[1] - sm[0]) / 1e3 if sm else None
    r['w2_gap_us'] = (w2[0] - ring_start) / 1e3 - (r['ring'][1] - r['ring'][0]) if w2 else None

for tr in sorted({r['trace'] for r in d['rows']}):
    for dev in sorted({r['dev'] for r in d['rows'] if r['trace'] == tr}):
        seq = sorted((r for r in d['rows'] if r['trace'] == tr and r['dev'] == dev), key=lambda r: r['abs_xr'])
        li = 0
        for j, r in enumerate(seq):
            if j and r['abs_xr'] - seq[j - 1]['abs_xr'] > 800e3:
                li = 0
            r['layer'] = li
            li += 1
    rows = [r for r in d['rows'] if r['trace'] == tr and r['prenorm'] and r['w2_us'] and r['sum_us']]
    normal = collections.defaultdict(list)
    for r in rows:
        if mode(r).startswith('normal'):
            normal[(r['dev'], r['layer'])].append(r)
    for m in ('normal', 'A:', 'B:'):
        R = [r for r in rows if mode(r).startswith(m)]
        med = lambda k, R=R: round(st.median(r[k] for r in R), 2)  # noqa: E731
        line = (f"{tr} {m.rstrip(':')} n={len(R)} w13_ring {med('w13_us')} w2_ring {med('w2_us')} "
                f"w2_sum {med('sum_us')} ring_end->w2_start {med('w2_gap_us')}")
        if m != 'normal':
            P = collections.defaultdict(list)
            for r in R:
                ref = normal.get((r['dev'], r['layer']))
                if ref and len(ref) >= 5:
                    for k in ('w2_us', 'sum_us', 'w13_us'):
                        P[k].append(r[k] - st.median(x[k] for x in ref))
            line += (f" | same-layer paired n={len(P['w2_us'])}: w2_ring {round(st.median(P['w2_us']), 2)} "
                     f"w2_sum {round(st.median(P['sum_us']), 2)} w13_ring {round(st.median(P['w13_us']), 2)}")
        print(line)

# Within normal order only: w2_ring duration against its overlap with the layer's shared W2
# (shared_end from order.py), to separate co-running from route size.
print('normal-order w2_ring by overlap with shared W2 (µs):')
for tr in sorted({r['trace'] for r in d['rows']}):
    rows = [r for r in d['rows'] if r['trace'] == tr and r['prenorm'] and r['w2_us'] and mode(r).startswith('normal')]
    bins = collections.defaultdict(list)
    for r in rows:
        w2_start = r['ring'][1] + r['w2_gap_us']
        ov = max(0.0, r['shared_end'] - w2_start)
        b = 'none' if ov == 0 else '0-3' if ov < 3 else '3-6' if ov < 6 else '6-9' if ov < 9 else '>=9'
        bins[b].append(r)
    for b in ('none', '0-3', '3-6', '6-9', '>=9'):
        R = bins.get(b, [])
        if len(R) >= 20:
            print(f"  {tr} overlap {b}: n={len(R)} w2_ring {round(st.median(r['w2_us'] for r in R), 2)} "
                  f"w13_ring {round(st.median(r['w13_us'] for r in R), 2)} routed_end {round(st.median(r['routed_end'] for r in R), 2)}")

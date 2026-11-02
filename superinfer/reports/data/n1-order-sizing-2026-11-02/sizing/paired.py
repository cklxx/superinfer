"""De-confound the natural experiment: compare each mode-A/B layer with normal-order
instances of the SAME layer index (same trace, rank). python -I paired.py order.json OUT.json"""
import json, statistics as st, sys, collections, sqlite3
d = json.load(open(sys.argv[1]))
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from modes_lib import mode
res = {}
for tr in sorted({r['trace'] for r in d['rows']}):
    for dev in sorted({r['dev'] for r in d['rows'] if r['trace'] == tr}):
        seq = [r for r in d['rows'] if r['trace'] == tr and r['dev'] == dev]
        seq.sort(key=lambda r: r['abs_xr'])
        idx, li = [], 0
        for j, r in enumerate(seq):
            if j and r['abs_xr'] - seq[j - 1]['abs_xr'] > 800e3: li = 0
            idx.append(li); li += 1
        for r, i in zip(seq, idx): r['layer'] = i
    rows = [r for r in d['rows'] if r['trace'] == tr]
    cnt = collections.Counter(r['layer'] for r in rows)
    normal = collections.defaultdict(list)
    for r in rows:
        if mode(r).startswith('normal'): normal[(r['dev'], r['layer'])].append(r)
    for m in ('A', 'B'):
        dr, de = [], []
        for r in rows:
            if not mode(r).startswith(m): continue
            ref = normal.get((r['dev'], r['layer']))
            if not ref or len(ref) < 5: continue
            dr.append(r['ring'][1] - st.median(x['ring'][1] for x in ref))
            de.append(r['routed_end'] - st.median(x['routed_end'] for x in ref))
        q = lambda v: [round(st.median(v), 2), round(sorted(v)[len(v)//10], 2), round(sorted(v)[9*len(v)//10], 2)] if v else None
        res[f'{tr} mode {m}'] = {'n': len(dr), 'ring_end_minus_same_layer_normal': q(dr), 'routed_end_minus_same_layer_normal': q(de)}
    res[f'{tr} layers per step (mode of counts)'] = collections.Counter(collections.Counter((r['dev'], r['layer']) for r in rows).values()).most_common(1)
    res[f'{tr} max layer index'] = max(cnt)
json.dump(res, open(sys.argv[2], 'w'), indent=1); print(json.dumps(res, indent=1))

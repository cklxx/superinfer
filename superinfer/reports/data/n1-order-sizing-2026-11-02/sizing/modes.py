"""Classify serving MoE layers by observed kernel order (order.json from order.py); MEASURED medians."""
import json, statistics as st, sys
d = json.load(open(sys.argv[1]))
def mode(r):
    h0, h1 = r['hum']; p0, p1 = r['prenorm'][0]; t1 = r['topk'][1]
    if h1 - h0 >= 14: return 'normal: prenorm beside Humming'
    if p1 <= h0 + 8 and t1 > h1: return 'A: prenorm, Humming, then top-k'
    if p1 > h1: return 'B: prenorm after Humming'
    return 'other'
def q(v):
    v = sorted(v); return [round(st.median(v), 2), round(v[len(v) // 10], 2), round(v[9 * len(v) // 10], 2)]
res = {}
for tr in sorted({r['trace'] for r in d['rows']}):
    for m in ('normal: prenorm beside Humming', 'A: prenorm, Humming, then top-k', 'B: prenorm after Humming', 'other'):
        S = [r for r in d['rows'] if r['trace'] == tr and mode(r) == m]
        if not S: continue
        res[f'{tr} | {m}'] = {'n': len(S),
            'hum_dur': q([r['hum'][1] - r['hum'][0] for r in S]),
            'prenorm_dur': q([r['prenorm'][0][1] - r['prenorm'][0][0] for r in S]),
            'topk_dur': q([r['topk'][1] - r['topk'][0] for r in S]),
            'routes_ready': q([r['topk'][1] for r in S]),
            'hum_end': q([r['hum'][1] for r in S]),
            'ring_end': q([r['ring'][1] for r in S]),
            'routed_end': q([r['routed_end'] for r in S])}
json.dump(res, open(sys.argv[2], 'w'), indent=1)
for k, v in res.items():
    print(k, 'n=%d' % v['n']); [print('   %-13s median %6.2f  p10 %6.2f  p90 %6.2f' % (m, *x)) for m, x in v.items() if m != 'n']

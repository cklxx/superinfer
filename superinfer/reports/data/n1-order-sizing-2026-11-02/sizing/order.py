"""Serving natural experiment: does issuing shared W13 before the router change the MoE layer?

Read-only over nsys sqlite exports (python -I order.py OUT.json TRACE.sqlite ...).
Per MoE layer, per device, anchor xr = end of the LamportMHC all-reduce+mHC kernel (MoE input ready).
Times in µs from xr. Class 'hum_first' = shared W13 Humming starts before the top-k kernel starts.
"""
import json, sqlite3, statistics as st, sys
out = {'traces': {}, 'rows': []}
for f in sys.argv[2:]:
    c = sqlite3.connect(f'file:{f}?mode=ro', uri=True)
    rows = c.execute('''select k.deviceId,k.start,k.end,s.value,k.gridX,k.blockX,k.dynamicSharedMemory
      from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName order by k.deviceId,k.start''').fetchall()
    def kind(r):
        n = r[3]
        if 'LamportMHC' in n: return 'xr'
        if 'LLBf16SplitK' in n: return 'gate'
        if n.startswith('_dsv4_topk_kernel') or '_dsv4_topk_kernel' in n[:40]: return 'topk'
        if 'humming' in n and r[4] == 132 and r[5] == 640 and r[6] == 152576: return 'hum13'
        if 'humming' in n and r[6] == 45056: return 'hum2'
        if 'hc_prenorm' in n: return 'prenorm'
        if 'w13_ring' in n: return 'ring'
        if 'w2_sum' in n: return 'sum'
        return None
    k = [(kind(r),) + r for r in rows]
    n_ok = 0
    for i, r in enumerate(k):
        if r[0] != 'ring': continue
        dev = r[1]
        back = [x for x in k[max(0, i - 25):i] if x[1] == dev]
        fwd = [x for x in k[i:i + 25] if x[1] == dev]
        def last(name, seq=back): 
            s = [x for x in seq if x[0] == name]; return s[-1] if s else None
        def first(name, seq=fwd):
            s = [x for x in seq if x[0] == name]; return s[0] if s else None
        xr, gate, topk = last('xr'), last('gate'), last('topk')
        hum = [x for x in k[max(0, i - 25):i + 25] if x[1] == dev and x[0] == 'hum13' and abs(x[2] - r[2]) < 60e3]
        h2, sm = first('hum2'), first('sum')
        if not (xr and gate and topk and hum and h2 and sm) or not xr[3] <= gate[3] + 5e3 or not gate[2] < topk[2] < r[2]:
            continue
        hum = hum[0]
        if not xr[3] - 5e3 < hum[2]:
            continue
        pre = [x for x in back if x[0] == 'prenorm' and x[3] > xr[3] - 2e3]
        t = lambda v: round((v - xr[3]) / 1e3, 3)
        row = dict(trace=f.split('/')[-1], dev=dev, abs_xr=xr[3], hum_first=hum[2] < topk[2],
                   gate=[t(gate[2]), t(gate[3])], topk=[t(topk[2]), t(topk[3])], hum=[t(hum[2]), t(hum[3])],
                   ring=[t(r[2]), t(r[3])], routed_end=t(sm[3]), shared_end=t(h2[3]),
                   prenorm=[[t(p[2]), t(p[3])] for p in pre])
        out['rows'].append(row); n_ok += 1
    out['traces'][f] = {'layers_matched': n_ok}
def med(rows, fn):
    v = [fn(r) for r in rows]; return {'n': len(v), 'median': round(st.median(v), 2), 'p10': round(sorted(v)[len(v)//10], 2), 'p90': round(sorted(v)[9*len(v)//10], 2)} if v else None
summ = {}
for tr in sorted({r['trace'] for r in out['rows']}):
    for cls in (False, True):
        R = [r for r in out['rows'] if r['trace'] == tr and r['hum_first'] == cls]
        summ[f"{tr}/{'hum_first' if cls else 'router_first'}"] = {
            'routes_ready': med(R, lambda r: r['topk'][1]),
            'gate_dur': med(R, lambda r: r['gate'][1] - r['gate'][0]),
            'topk_dur': med(R, lambda r: r['topk'][1] - r['topk'][0]),
            'hum_start': med(R, lambda r: r['hum'][0]),
            'hum_dur': med(R, lambda r: r['hum'][1] - r['hum'][0]),
            'hum_end_minus_routes': med(R, lambda r: r['hum'][1] - r['topk'][1]),
            'ring_start': med(R, lambda r: r['ring'][0]),
            'ring_end': med(R, lambda r: r['ring'][1]),
            'routed_end': med(R, lambda r: r['routed_end']),
            'moe_end': med(R, lambda r: max(r['routed_end'], r['shared_end'])),
            'prenorm_in_window': med(R, lambda r: len(r['prenorm'])),
        }
out['summary'] = summ
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(json.dumps(summ, indent=1))

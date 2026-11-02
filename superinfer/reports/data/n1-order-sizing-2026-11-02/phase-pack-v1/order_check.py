"""N1-A CUPTI order check on vLLM torch-profiler traces (CPU, untrusted JSON only).

python -I order_check.py ARM_DIR [ARM_DIR ...] > report.json; prints one ORDER line per arm.
For every routed w13_ring kernel, take the nearest preceding shared-W13 Humming kernel on
the same rank (grid 132, block 640, 152,576 B shared memory, starting <= 60 us before the
ring). "Ring after shared W13" means ring.ts >= humming end - 1.0 us (timestamp skew
allowance). Also reports Humming duration and the hc_prenorm overlap, MEASURED.
"""
import gzip, json, statistics as st, sys
from pathlib import Path

def events(path):
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt') as f:
        return json.load(f)['traceEvents']

def arm(d):
    files = sorted(p for p in Path(d).rglob('*') if p.is_file() and ('.json' in p.name) and 'trace' in p.name)
    ranks = {}
    for f in files:
        ks = [e for e in events(f) if e.get('cat') == 'kernel' and 'dur' in e]
        by_dev = {}
        for e in ks:
            by_dev.setdefault(e['args'].get('device'), []).append(e)
        for dev, rows in by_dev.items():
            rows.sort(key=lambda e: e['ts'])
            hum = [e for e in rows if 'humming' in e['name'].lower() and e['args'].get('grid') == [132, 1, 1]
                   and e['args'].get('block') == [640, 1, 1] and e['args'].get('shared memory') == 152576]
            pre = [e for e in rows if 'hc_prenorm' in e['name']]
            rings = [e for e in rows if 'w13_ring' in e['name']]
            after, hdur, ovl, n = 0, [], [], 0
            for r in rings:
                cand = [h for h in hum if r['ts'] - 60 <= h['ts'] <= r['ts'] + 5]
                if not cand:
                    continue
                h = cand[-1]; n += 1
                end = h['ts'] + h['dur']
                after += r['ts'] >= end - 1.0
                hdur.append(h['dur'])
                p = [x for x in pre if x['ts'] < end and x['ts'] + x['dur'] > h['ts']]
                ovl.append(bool(p))
            if not n:
                continue
            ranks[f'{f.name}:{dev}'] = {
                'layers': n, 'rings_total': len(rings),
                'ring_after_shared_w13_fraction': after / n if n else None,
                'shared_w13_us_median': st.median(hdur) if hdur else None,
                'prenorm_overlap_fraction': sum(ovl) / n if n else None}
    return ranks

out = {}
for d in sys.argv[1:]:
    r = arm(d)
    fr = [v['ring_after_shared_w13_fraction'] for v in r.values() if v['layers']]
    out[Path(d).name] = {'ranks': r, 'min_fraction': min(fr) if fr else None,
                         'max_fraction': max(fr) if fr else None,
                         'layers': sum(v['layers'] for v in r.values())}
    hd = [v['shared_w13_us_median'] for v in r.values() if v['layers']]
    print(f"ORDER {Path(d).name}: ranks={len(fr)} layers={out[Path(d).name]['layers']} "
          f"ring-after-shared-W13 min={min(fr) if fr else 'NA'} max={max(fr) if fr else 'NA'}; "
          f"shared W13 median us per rank={[round(x, 1) for x in hd]}", file=sys.stderr)
json.dump(out, sys.stdout, indent=1)

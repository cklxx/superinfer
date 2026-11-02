"""MODEL for the indexer redesign (python -I -B model.py > model.txt). Inputs are MEASURED:

- run 29a H200 harness, logits + top-k p50 per layer by key count (attn-stages-run29a, index-logits-main.log)
- key lengths per layer: run 24 real trace (gate workload) and synthetic, key_lengths.json
- run 29 wall per draft 7.923 ms (defaults, real trace) for the e2e ratio
Per-step = 3 ratio-2 layers (2/8/14, L/2 keys) + 5 ratio-1 layers (20/24/28/32/36, L keys, dense today).
"""
import bisect

K = [8192, 16384, 32768, 65536, 100000, 136000, 170000, 256000, 340000, 400000]
R2 = dict(lt=[15.26, 20.67, 23.74, 28.51, 35.01, 39.55, 44.90, 53.82, 66.69, 70.56],
          tk=[9.44, 12.67, 15.94, 17.38, 18.85, 20.06, 21.57, 22.30, 25.57, 27.71])
R1 = dict(lt=[16.16, 20.26, 23.62, 28.83, 34.82, 39.52, 44.93, 57.38, 71.81, 75.55],
          tk=[10.08, 12.26, 15.90, 17.41, 19.10, 20.13, 21.41, 23.01, 26.30, 27.62])

def interp(xs, ys, x):  # piecewise linear; floor at the 8K point (no data below)
    if x <= xs[0]:
        return ys[0]
    i = min(bisect.bisect_left(xs, x), len(xs) - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

WALL = 7923.0
LOADS = {'real trace (gate)': {'p10': 67175, 'p50': 76010, 'mean': 82135, 'p90': 113258},
         'synthetic (run 24/26)': {'p10': 70087, 'p50': 161252, 'mean': 190133, 'p90': 383963, 'run26 p50': 336002}}
MERGE = (7.0, 20.0)   # per merged layer: one-shot all-gather 3-7 + pack 0-2 + stable merge 3-9 + skew 1-3 (lo) / NCCL-ish (hi)
BLOCK_EXTRA = (2.0, 9.0)  # layer 20: block candidates ride the same all-gather; extra merge of 8192 -> 2048

def step(L, n, f):
    return 3 * interp(K, R2[f], L / 2 / n) + 5 * interp(K, R1[f], L / n)

def e2e(d):
    return WALL / (WALL - d)

print('(a) key-range split over 4 ranks: saving µs/step = today - sharded - merges (9 syncs: 8 token merges, block merge rides layer 20)')
for load, pts in LOADS.items():
    for name, L in pts.items():
        now, shard = step(L, 1, 'lt'), step(L, 4, 'lt')
        gross = now - shard
        lo = gross - 8 * MERGE[1] - BLOCK_EXTRA[1]
        hi = gross - 8 * MERGE[0] - BLOCK_EXTRA[0]
        print(f'  {load} {name} L={L}: today {now:.1f}, sharded {shard:.1f}, gross {gross:.1f}; '
              f'net [{lo:.1f}, {hi:.1f}] µs/step; e2e [{e2e(lo):.4f}, {e2e(hi):.4f}]')

print('(b) fused scoring + streaming select: saves top-k minus a final survivor select [3, 9] and an epilogue cost [0, 3] per layer')
for load, pts in LOADS.items():
    for name, L in pts.items():
        for n, tag in ((1, 'alone'), (4, 'on top of (a)')):
            tk = [interp(K, R2['tk'], L / 2 / n)] * 3 + [interp(K, R1['tk'], L / n)] * 5
            lo = sum(max(t - 12.0, -3.0) for t in tk)
            hi = sum(t - 3.0 for t in tk)
            print(f'  {load} {name} {tag}: top-k today {sum(tk):.1f} µs/step; saving [{lo:.1f}, {hi:.1f}]')

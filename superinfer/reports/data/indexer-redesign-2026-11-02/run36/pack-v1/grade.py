"""Grade imerge.json against PR #47 (python -I -B grade.py imerge.json). Last line: VALID ... or INVALID ...

Per-layer merge m = (full - empty) p50 max-rank us for the token case (best exchange); layer 20
extra = (layer20 full - tokens full) for that exchange. Rank skew 2.6 us is MEASURED run 26 (not
re-measured here: every replay follows a device barrier). (a) MODEL from PR #47:
real-trace p50 gross 74.4, run 26 p50 gross 253.9 us/step; 8 merged layers + layer 20 extra.
"""
import json, sys
r = json.load(open(sys.argv[1]))
res = r['results']
bad = [k for k, v in res.items() if 'error' in v or not all(v.get('correct_random_ties', [False]))]
ok_x = [x for x in ('nccl', 'symm_one_shot') if f'tokens/{x}' in res and f'tokens/{x}' not in bad and f'layer20/{x}' not in bad]
for k, v in res.items():
    print(k, json.dumps(v)[:400])
if not ok_x:
    print(f'INVALID: no exchange variant ran correctly (bad: {bad})'); sys.exit(1)
def p50(k, s): return res[k][s]['max_rank_us_p50']
best = min(ok_x, key=lambda x: p50(f'tokens/{x}', 'full') - p50(f'tokens/{x}', 'empty'))
m = p50(f'tokens/{best}', 'full') - p50(f'tokens/{best}', 'empty')
extra = p50(f'layer20/{best}', 'full') - p50(f'tokens/{best}', 'full')
per = m + 2.6
real = 74.4 - 8 * per - extra
long = 253.9 - 8 * per - extra
inside = 'INSIDE' if 7 <= per <= 20 else ('BELOW' if per < 7 else 'ABOVE')
print(f"VALID MEASURED merge ({best}, {r['world']}x {r['gpu']}) {m:.2f} us/layer (exchange {p50(f'tokens/{best}', 'exchange') - p50(f'tokens/{best}', 'empty'):.2f}, "
      f"merge {p50(f'tokens/{best}', 'merge') - p50(f'tokens/{best}', 'empty'):.2f}), layer20 extra {extra:.2f}; + skew 2.6 (run 26) = {per:.2f} vs frozen [7, 20]: {inside}; "
      f"(a) MODEL net real-trace p50 {real:+.1f} us/step (break-even needs <= 9.5/layer), run 26 p50 336K {long:+.1f} us/step; bad variants {bad or 'none'}")

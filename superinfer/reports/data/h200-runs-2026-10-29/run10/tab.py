import json, collections, statistics as st, sys
d = json.load(open(sys.argv[1]))
t = collections.defaultdict(lambda: collections.defaultdict(list))
per = collections.defaultdict(lambda: collections.defaultdict(list))
for x in d['results']:
    c = x['candidate'].split(':')[-1]
    t[x['type']]['vllm'].append(x['ref_us']['p50']); per['vllm'][x['layer']].append(x['ref_us']['p50'])
    if 'cand_us' in x:
        t[x['type']][c].append(x['cand_us']['p50']); per[c][x['layer']].append(x['cand_us']['p50'])
cands = [c for c in per if c != 'vllm']
print('context', d['args']['context'], 'layers', d['args']['layers'], '| type: median p50 us', 'vllm', *cands)
for k, v in sorted(t.items()):
    print(' ', k, *[round(st.median(v[c]), 1) if v[c] else '-' for c in ['vllm'] + cands])
for c in ['vllm'] + cands:
    print('  sum over %d layers %s: %.1f us' % (len(per[c]), c, sum(st.median(v) for v in per[c].values())))

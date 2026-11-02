import json, sys
p = sys.argv[1] + '/probe/'
g = json.load(open(p + 'graph-accuracy.json')); o = json.load(open(p + 'oracle-baseline.json'))
f = lambda m: f"{m['rel_l2']:.5f}/{m['max_error_over_max_reference']:.5f}" if m.get('finite') else 'NONFINITE'
print('frozen', [f(m) for m in o['outputs']], [f(m) for m in o['shared_chain']])
for r in g:
    print(r['kind'][:4], r['name'], r['repeat'], 'full', [f(m) for m in r['oracle_outputs']],
          'chain', [f(m) for m in r['shared_chain_oracle']], 'routed', r['routed_bitwise'])
a = json.load(open(p + 'accuracy.json'))
bad = [(r['name'], r['seed'], r['mode']) for r in a if not (r['vs_baseline']['pass'] and r['vs_oracle']['pass'] and r['baseline_oracle']['pass'])]
print('isolated rows', len(a), 'nonpass', bad, 'mutants rejected', all(not r['dropped_half_mutant']['pass'] for r in a))

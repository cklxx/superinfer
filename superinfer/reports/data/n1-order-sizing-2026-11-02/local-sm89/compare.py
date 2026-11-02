"""Compare N1-A local arms: bitwise output, graph edge, kernel order. python compare.py OFF ON"""
import json, re, sys
from pathlib import Path
import torch
off, on = map(Path, sys.argv[1:3])
res = {}
res['bitwise_equal'] = bool(torch.equal(torch.load(off / 'y.pt'), torch.load(on / 'y.pt')))
def graph(p):
    d = json.load(open(p / 'graph.json'))
    names = {i: n for i, n in d['nodes']}
    edges = {(names[a], names[b]) for a, b in d['edges']}
    return d, edges
(go, eo), (gn, en) = graph(off), graph(on)
res['nodes_off_on'] = [len(go['nodes']), len(gn['nodes'])]
res['edges_off_on'] = [len(go['edges']), len(gn['edges'])]
res['kernel_multiset_equal'] = sorted(n for _, n in go['nodes']) == sorted(n for _, n in gn['nodes'])
res['edges_only_on'] = sorted(en - eo)
res['edges_only_off'] = sorted(eo - en)
res['meta'] = [json.load(open(off / 'meta.json')), json.load(open(on / 'meta.json'))]
print(json.dumps(res, indent=1))
ok = (res['bitwise_equal'] and res['kernel_multiset_equal'] and res['nodes_off_on'][0] == res['nodes_off_on'][1]
      and res['edges_off_on'][1] == res['edges_off_on'][0] + 1 and not res['edges_only_off']
      and len(res['edges_only_on']) == 1 and 'gemm' in res['edges_only_on'][0][0])
print('N1-A LOCAL', 'PASS' if ok else 'FAIL', '(SM89 stand-in kernels; real SharedExperts wrapper)')
sys.exit(0 if ok else 1)

"""Synthetic pulls through grade.py: full positive path, rejection path, tamper."""
import hashlib, importlib.util, json, shutil, subprocess, sys, tempfile
from pathlib import Path
PACK = Path('/data/tmp/si-moe-n2-pack-v2/n2-h200-v2'); HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('m', PACK / 'n2_metrics.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
names = json.loads((PACK / 'candidate-admission.json').read_text())['eligible']
good = dict(finite=True, rel_l2=.004, max_error_over_max_reference=.005, bitwise=False)
good['pass'] = True
mut = dict(good, rel_l2=.5, max_error_over_max_reference=.5); mut['pass'] = False

def build(root, reject=False):
    probe = root / 'probe'; probe.mkdir(parents=True)
    w = lambda n, d: (probe / n).write_text(json.dumps(d))
    cand = dict(good, rel_l2=.0045 if reject else .002)  # .0045 > 1.10*.004 -> rejected
    shared = [dict(name=n, seed=s, mode=mo, vs_baseline=good, vs_oracle=good, baseline_oracle=good,
                   baseline_repeats=[good] * 5, dropped_half_mutant=mut)
              for n in names for s in (31, 32) for mo in ('production', 'placement')]
    graphs = [dict(kind=k, name=n, repeat=r, outputs=[good] * 3, routed_bitwise=[True] * 3,
                   oracle_outputs=[good if n == 'baseline' else cand] * 3,
                   shared_chain_oracle=[good if n == 'baseline' else cand] * 3)
              for k in ('primary', 'diagnostic') for n in ['baseline', *names]
              for r in (range(5) if n == 'baseline' else range(1))]
    oracle = {'outputs': [good] * 3, 'shared_chain': [good] * 3}
    adm = m.accuracy_admission(names, shared, graphs, oracle)
    for n, d in (('runtime-gate.json', {'status': 'PASS'}), ('measure-runtime-gate.json', {'status': 'PASS'}),
                 ('accuracy.json', shared), ('graph-accuracy.json', graphs), ('oracle-baseline.json', oracle),
                 ('accuracy-admission.json', adm)):
        w(n, d)
    (root / 'run.log').write_text('VERDICT N2 RUNTIME PASS\nN2 DONE rc=0; output=x\n')
    if reject:
        w('result.json', {'verdict': 'REJECTED-ACCURACY'})
    else:
        tune = {}
        for i, n in enumerate(names):
            rows = [dict(pair=j, config=n, order=[], baseline_us=100.0, candidate_us=98.0 - i) for j in range(5)]
            w(f'tune-{n}.json', rows); tune[n] = rows
        sel = names[-1]
        w('selection.json', {'selected': sel, 'tuning': tune})
        held = [dict(pair=j, config=sel, order=[], baseline_us=100.0 + j % 3, candidate_us=95.0) for j in range(20)]
        w(f'confirmation-{sel}.json', held)
        net = m.paired_grade(held); w('net-grade.json', net)
        ring = [[10 + i, 1000 + i, i % 132] for i in range(264)]
        sh = [[50 + i, 500 + i, i, i] for i in range(18)] + [[7, 7, i % 132, i % 132] for i in range(18, 132)]
        rows = [{'replay': i, 'baseline': {'shared_live_at_routes': True},
                 sel: {'ring_rows': ring, 'shared_rows': sh},
                 'paired_decomposition': {'outside_middle_saved_us': 0.5, 'net_saved_us': 4.0}} for i in range(20)]
        w('placement-raw.json', rows)
        w('result.json', {'verdict': 'POSITIVE_FIXTURE_BOUND', 'selected': sel, 'promotion_bar_met': True})
    files = sorted(p for p in root.rglob('*') if p.is_file())
    (root / 'PULL_SHA256SUMS').write_text(''.join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(root)}\n" for p in files))

def grade(root):
    out = root.parent / (root.name + '.json')
    subprocess.run([sys.executable, '-I', str(HERE / 'grade.py'), str(root), str(PACK), str(out)], check=True)
    return json.loads(out.read_text())

with tempfile.TemporaryDirectory(dir='/data/tmp') as t:
    t = Path(t)
    build(t / 'pos'); r = grade(t / 'pos')
    assert r['grade'] == 'N2 POSITIVE_FIXTURE_BOUND', r
    assert r['measured']['diagnostic']['candidate_same_sm'] == 20 and r['rubric']['promotion_bar_met']
    build(t / 'rej', reject=True); r = grade(t / 'rej')
    assert r['grade'] == 'N2 REJECTED-ACCURACY', r
    build(t / 'tam'); (t / 'tam/probe/net-grade.json').write_text('{}'); r = grade(t / 'tam')
    assert r['grade'] == 'INVALID/BLOCKED' and r['blocked_at'] == 'manifest', r
    build(t / 'lie'); p = t / 'lie/probe/result.json'
    p.write_text(json.dumps({'verdict': 'POSITIVE_FIXTURE_BOUND', 'selected': names[0], 'promotion_bar_met': True}))
    lines = [l for l in (t / 'lie/PULL_SHA256SUMS').read_text().splitlines() if 'result.json' not in l]
    lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./probe/result.json")
    (t / 'lie/PULL_SHA256SUMS').write_text('\n'.join(lines) + '\n'); r = grade(t / 'lie')
    assert r['blocked_at'] == 'verdict', r
print('GRADER CPU TESTS PASS: positive, rejection, tamper, probe/result disagreement')

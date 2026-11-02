"""N1 µs/layer -> µs/step via the run 27 DAG replay (MODEL on MEASURED inputs).
imgpy -I dag_n1.py DAG_DIR"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1]); import sim
D = Path(sys.argv[1]) / 'data'
gs = [sim.load(D / f'run27-{r}.npz') for r in sim.ROLES]
base = [g.replay()[1] for g in gs]
def step(pat, us=None, factor=None):
    total = 0.0
    for g, b in zip(gs, base):
        hit = sim.match(g, pat)
        if us is not None:
            cut = np.where(hit, us * 1e3, 0.0)
            f = lambda i, w, cut=cut: np.maximum(w - cut[i], 0)
        else:
            f = lambda i, w, hit=hit: w * factor if hit[i] else w
        _, span = g.replay(f); total = total + (span - b) / 1e3
    return float(np.median(total))
print('roles', sim.ROLES, 'w13_ring launches per role', [int(sim.match(g, r'^w13_ring$').sum()) for g in gs])
for us in (1.0, 2.0, 4.4, 8.1, 10.9):
    print(f'w13_ring -{us} us/launch: step {step(r"^w13_ring$", us=us):.1f} us')

"""Median kernel start/end per natural order (python -I -B timeline.py order.json > timeline.txt).

Times in µs from MoE input ready (the LamportMHC all-reduce + mHC kernel end), MEASURED.
Rows without a prenorm kernel in the window are skipped. shared_end is the first shared W2
after the ring: in order A the layer's own W2 runs before the ring, so it is the next layer's.
"""
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modes_lib import mode  # noqa: E402

d = json.load(open(sys.argv[1]))
for tr in ('sbdn.sqlite', 'capture.sqlite'):
    for m in ('normal', 'A:', 'B:'):
        R = [r for r in d['rows'] if r['trace'] == tr and r['prenorm'] and mode(r).startswith(m)]
        f = lambda fn: round(st.median([fn(r) for r in R]), 2)  # noqa: E731
        print(f"{tr} {m.rstrip(':')} n={len(R)} "
              f"prenorm {f(lambda r: r['prenorm'][0][0])}->{f(lambda r: r['prenorm'][0][1])} "
              f"humming {f(lambda r: r['hum'][0])}->{f(lambda r: r['hum'][1])} "
              f"topk {f(lambda r: r['topk'][0])}->{f(lambda r: r['topk'][1])} "
              f"ring {f(lambda r: r['ring'][0])}->{f(lambda r: r['ring'][1])} "
              f"routed_end {f(lambda r: r['routed_end'])} shared_end {f(lambda r: r['shared_end'])}")

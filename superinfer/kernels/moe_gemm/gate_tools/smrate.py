# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-SM W13/W2 streaming rate stability across launches (run 15 CSVs)."""

import csv
import statistics as st
import sys
from collections import defaultdict


def rates(path, kernel):
    per = defaultdict(list)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["kernel"] != kernel:
            continue
        s, e, n = float(r["stream"]), float(r["end"]), int(r["items"])
        per[int(r["smid"])].append((n / (e - s), e))
    return {k: (st.mean(x for x, _ in v), max(e for _, e in v)) for k, v in per.items()}


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den


paths = sys.argv[1:]
for k in ("w13", "w2"):
    rs = [rates(p, k) for p in paths]
    sms = sorted(set.intersection(*(set(r) for r in rs)))
    print(f"{k}: {len(sms)} SMs")
    for i, p in enumerate(paths):
        v = [rs[i][s][0] for s in sms]
        print(
            f"  {p}: rate items/us min {min(v):.3f} p50 {st.median(v):.3f} "
            f"max {max(v):.3f} max/min {max(v) / min(v):.2f}"
        )
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            a = [rs[i][s][0] for s in sms]
            b = [rs[j][s][0] for s in sms]
            print(f"  corr rate {i}-{j}: {corr(a, b):+.2f}")
    # slowest 10 SMs in launch 0, rank in others
    order = [sorted(sms, key=lambda s: rs[i][s][0]) for i in range(len(paths))]
    slow0 = order[0][:10]
    print("  slowest10 in 0:", slow0)
    for i in range(1, len(paths)):
        print(f"  their ranks in {i}:", [order[i].index(s) for s in slow0])
    # tpc / gpc pattern: smid parity
    a = [rs[0][s][0] for s in sms]
    ev = [x for s, x in zip(sms, a) if s % 2 == 0]
    od = [x for s, x in zip(sms, a) if s % 2]
    print(f"  launch0 even-SM mean {st.mean(ev):.3f} odd {st.mean(od):.3f}")

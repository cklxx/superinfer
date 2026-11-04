# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# check_standin.py TRUTH.json STEPS.csv: the parser's phases and gaps against the
# stand-in's own measurements (perf_counter phases, CUDA-event gaps). PASS within 50 us.
import csv
import json
import sys

TOL = 50.0
with open(sys.argv[1]) as f:
    truth = json.load(f)
with open(sys.argv[2]) as f:
    rows = list(csv.DictReader(f))
worst, n_checked, bad = 0.0, 0, []
for row in rows:
    r, n = row["rank"], int(row["step"])
    t = truth[r]
    for name, vals in t["truth"].items():
        col = "host:" + name.split(": ", 1)[1]
        got = float(row[col])
        d = abs(got - vals[n - 1])
        worst, n_checked = max(worst, d), n_checked + 1
        if d > TOL:
            bad.append((r, n, col, got, vals[n - 1]))
    if n >= 2 and row["gap_us"]:
        want = t["gaps_us"][n - 2]
        d = abs(float(row["gap_us"]) - want)
        worst, n_checked = max(worst, d), n_checked + 1
        if d > TOL:
            bad.append((r, n, "gap_us", float(row["gap_us"]), want))
eng = truth["engine"]["truth"]
for name, vals in eng.items():
    col = "engine:" + name.split(": ", 1)[1]
    got = sorted({float(row[col]) for row in rows if row.get(col)})
    n_checked += 1
    if not any(abs(g - v) <= TOL for g in got for v in vals):
        bad.append(("engine", "-", col, got[:3], vals[:3]))
print(f"checked {n_checked}, worst |diff| {worst:.1f} us, {len(bad)} over {TOL} us")
for b in bad[:10]:
    print("  OVER", b)
print("STANDIN-PARSE PASS" if not bad else "STANDIN-PARSE FAIL")
sys.exit(1 if bad else 0)

"""Recompute run 56 headline numbers from the files in this directory.

Run: python3 -I results.py  (from this directory)
"""

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LEGS = {"abba-b1": "stack", "abba-a1": "main", "abba-a2": "main", "abba-b2": "stack"}


def bench(leg, key):
    text = open(os.path.join(HERE, "laneA", leg, "bench", "bench.log")).read()
    return float(re.search(re.escape(key) + r"\s*\(?[a-z/]*\)?:\s*([0-9.]+)", text).group(1))


itl = {leg: bench(leg, "Median ITL") for leg in LEGS}
for leg, cfg in LEGS.items():
    print(f"{leg:8s} {cfg:5s} median ITL {itl[leg]:.2f} ms, output tok/s {bench(leg, 'Output token throughput'):.2f}")
m = (itl["abba-a1"] + itl["abba-a2"]) / 2
s = (itl["abba-b1"] + itl["abba-b2"]) / 2
print(f"mean median ITL main {m:.3f} ms, stack {s:.3f} ms, stack/main {s / m:.4f} ({(s / m - 1) * 100:+.1f}%)")
for line in open(os.path.join(HERE, "laneA", "p1on2", "step-light.log")):
    if line.startswith("STEP-LIGHT"):
        print(line.rstrip())

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G3 readout from stream_stamps.py --dump CSVs (chain or SI_MERGED).

usage: g3_summary.py D FILE.csv [FILE.csv ...]

Per file (us from the first W13 warp): W13 stream-start p50, W13 end
p50/max, W2 end p50/max; routed bytes (D experts x (W13 + W2) logical bytes)
over [W13 stream-start p50, W2 end max] (whole) and over [.., W2 end p50]
(steady); tail = W2 end max - p50.
"""

import csv
import sys

W13, W2 = 1152 * 5120 * 17 // 32, 5120 * 576 * 17 // 32


def q(v, p):
    v = sorted(v)
    return v[int(p * (len(v) - 1))]


d = int(sys.argv[1])
nbytes = d * (W13 + W2)
for path in sys.argv[2:]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    k13 = [r for r in rows if r["kernel"] == "w13" and int(r["items"]) > 0]
    k2 = [r for r in rows if r["kernel"] == "w2" and int(r["items"]) > 0]
    s13 = q([float(r["stream"]) for r in k13], 0.5)
    e13 = [float(r["end"]) for r in k13]
    e2 = [float(r["end"]) for r in k2]
    whole, steady = max(e2) - s13, q(e2, 0.5) - s13
    print(
        f"{path}: W13 stream-start p50 {s13:.1f}  W13 end p50 {q(e13, 0.5):.1f} "
        f"max {max(e13):.1f}  W2 end p50 {q(e2, 0.5):.1f} max {max(e2):.1f}  "
        f"whole {nbytes / whole / 1e6:.2f} TB/s  steady {nbytes / steady / 1e6:.2f} "
        f"TB/s  tail {max(e2) - q(e2, 0.5):.1f} us"
    )

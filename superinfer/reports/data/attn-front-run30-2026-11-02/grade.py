# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only attribution; argument is the pulled attn-front directory."""

import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
rng = np.random.default_rng(30)
variants = (0, 4, 2, 1, 3, 7)
files = sorted((root / "raw").glob("*.npz"))
assert {file.name for file in files} == {
    "front-r0-c0.npz",
    "front-r1-c136000.npz",
    "front-r2-c136000.npz",
    "front-r2-c32768.npz",
}
for file in files:
    d = np.load(file, allow_pickle=False)
    n = 200
    ratio = int(file.stem.split("-r")[1].split("-")[0])
    ncta = 60 if ratio else 12
    print("\nPOINT", file.name)
    spans, frozen = {}, {}
    for v in variants:
        raw = d[f"marks{v}"]
        assert raw.shape == (n, 132, 17, 2)
        assert d[f"us{v}"].shape == (n,)
        ns = raw[:, :, :, 0]
        # Subtract integer timestamps before converting to floating point.
        spans[v] = (ns[:, :, 8].max(1) - ns[:, :, 0].min(1)) / 1e3
        absolute = ns.astype(float)
        frozen[v] = (absolute[:, :, 8].max(1) - absolute[:, :, 0].min(1)) / 1e3
        print(
            f"MEASURED v{v} integer-first span {np.median(spans[v]):.3f}; "
            f"frozen float-first {np.median(frozen[v]):.3f} us"
        )
    for a, b in [(7, 0), (4, 0), (2, 0), (3, 2), (7, 4), (1, 4), (3, 1), (7, 3)]:
        ix = rng.integers(0, n, (10000, n))
        delta = np.median(spans[a][ix], 1) - np.median(spans[b][ix], 1)
        gd = np.median(d[f"us{a}"][ix], 1) - np.median(d[f"us{b}"][ix], 1)
        lo, hi = np.percentile(delta, [2.5, 97.5])
        glo, ghi = np.percentile(gd, [2.5, 97.5])
        print(
            f"MEASURED v{a}-v{b} cost: "
            f"span {np.median(spans[a]) - np.median(spans[b]):.3f} "
            f"CI [{lo:.3f},{hi:.3f}]; "
            f"unmarked {np.median(d[f'us{a}']) - np.median(d[f'us{b}']):.3f} "
            f"CI [{glo:.3f},{ghi:.3f}] us"
        )
    for v in variants:
        raw = d[f"marks{v}"]
        ns, clk = raw[:, :ncta, :, 0], raw[:, :ncta, :, 1]
        assert (ns[:, :, [0, 9, 10, 11, 12, 13, 1]] > 0).all()
        starts = raw[:, :, 0, 0].min(1)
        print(f"MEASURED v{v} per-CTA median(launch median(CTA)):")
        for a, b in [(16, 9), (9, 10), (10, 11), (11, 12), (12, 13), (9, 1)]:
            dt = np.median(np.median((ns[:, :, b] - ns[:, :, a]) / 1e3, 1))
            cycles = np.median(np.median(clk[:, :, b] - clk[:, :, a], 1))
            print(f"  {a}->{b}: {dt:.3f} us / {cycles:.0f} cycles")
        for mark in (9, 10):
            last = np.median((ns[:, :, mark].max(1) - starts) / 1e3)
            print(f"  last mark{mark} after first start: {last:.3f} us")
    tail = (d["tail"][:, :, 0].max(1) - d["tail_marks"][:, :, 8, 0].max(1)) / 1e3
    print("MEASURED teardown p10/p50/p90 us", np.percentile(tail, [10, 50, 90]))

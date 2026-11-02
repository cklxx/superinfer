# ruff: noqa: E501, B023
"""Size warp-specialization levers from run-30 v0 marks (CPU only, integer ns)."""

import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
L = np.arange(200)
for f in sorted((root / "raw").glob("*.npz")):
    raw = np.load(f, allow_pickle=False)["marks0"]
    ns = raw[:, :, :, 0].astype(np.int64)
    t0 = ns[:, :, 0].min(1)[:, None, None]
    at = np.where(ns >= 0, (ns - t0) / 1e3, np.nan)
    ratio = int(f.stem.split("-r")[1].split("-")[0])
    nA = 60 if ratio else 12
    print(f"\n== {f.name} v0 MEASURED")
    d67 = at[:, :, 7] - at[:, :, 6]
    print(
        f" 6->7 across CTAs: p5 {np.median(np.nanpercentile(d67, 5, 1)):.2f} p50 "
        f"{np.median(np.nanmedian(d67, 1)):.2f} p95 {np.median(np.nanpercentile(d67, 95, 1)):.2f}"
    )
    for name, c in (
        ("3-tile 0-55", np.arange(56)),
        ("2-tile 56-131", np.arange(56, 132)),
    ):
        d57 = at[:, c, 7] - at[:, c, 5] if c[0] < 128 else None
        print(
            f"  {name}: 6->7 med {np.median(np.nanmedian(d67[:, c], 1)):.2f}; "
            f"5->7 (copy issue->landed or z) med {np.median(np.nanmedian(at[:, c[c < 128], 7] - at[:, c[c < 128], 5], 1)):.2f}; "
            f"7->8 med {np.median(np.nanmedian(at[:, c, 8] - at[:, c, 7], 1)):.2f}"
        )
    gemv = at[:, :, 8] - at[:, :, 7]
    end = np.nanmax(at[:, :, 8], 1)
    for zl in (0.4, 0.8, 1.2):
        new = np.nanmax(at[:, :, 6] + zl + gemv, 1)
        print(
            f"  wo_b prestaged, z load {zl:.1f}: saving {np.median(end - new):.2f} us "
            f"(p10 {np.percentile(end - new, 10):.2f}, p90 {np.percentile(end - new, 90):.2f})"
        )
    # front: F1 CTAs
    f1 = at[:, :112, 15]
    print(
        f" F1 done (mark15) CTAs 0-{nA - 1}: med {np.median(np.nanmedian(f1[:, :nA], 1)):.2f} max {np.median(np.nanmax(f1[:, :nA], 1)):.2f}; "
        f"CTAs {nA}-111: med {np.median(np.nanmedian(f1[:, nA:], 1)):.2f} max {np.median(np.nanmax(f1[:, nA:], 1)):.2f}; "
        f"last F1 tile {np.median(np.nanmax(f1, 1)):.2f}"
    )
    print(
        f" mHC CTAs 116-131 mark15 (mHC end) med {np.median(np.nanmedian(at[:, 116:, 15], 1)):.2f} max {np.median(np.nanmax(at[:, 116:, 15], 1)):.2f}"
    )
    q = at[:, :, 16]
    print(
        f" q tiles done (16): CTAs <{nA} med {np.median(np.nanmedian(q[:, :nA], 1)):.2f}; F1-only med {np.median(np.nanmedian(q[:, nA:112], 1)):.2f}; "
        f"116-130 max {np.median(np.nanmax(q[:, 116:131], 1)):.2f}; 131 {np.median(q[:, 131]):.2f}"
    )
    print(
        f" F1-only CTAs 15->16 (barrier+norm+wq_b) med {np.median(np.nanmedian(q[:, nA:112] - f1[:, nA:], 1)):.2f}; "
        f"last F1 tile -> F1-only q done {np.median(np.nanmedian(q[:, nA:112], 1) - np.nanmax(f1, 1)):.2f}"
    )
    m9 = at[:, :nA, 9]
    m10 = at[:, :nA, 10]
    print(
        f" MLA CTAs own q done->9 {np.median(np.nanmedian(m9 - q[:, :nA], 1)):.2f}; 9 med {np.median(np.nanmedian(m9, 1)):.2f}; "
        f"last q tile -> median 10: {np.median(np.nanmedian(m10, 1) - np.nanmax(q, 1)):.2f}"
    )
    for a, b, lab in ((1, 14, "1->14"), (14, 2, "14->2 combine task")):
        c = np.arange(132)
        print(
            f"  {lab}: CTA med {np.median(np.nanmedian(at[:, c, b] - at[:, c, a], 1)):.2f}"
        )

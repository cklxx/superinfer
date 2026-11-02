# ruff: noqa: E501, B023
"""Run-30 v0 per-mark timeline and per-role intervals (CPU only, integer ns)."""

import sys
from pathlib import Path

import numpy as np

ORDER = [0, 15, 16, 9, 10, 11, 12, 13, 1, 14, 2, 3, 4, 5, 6, 7, 8]
root = Path(sys.argv[1])
for f in sorted((root / "raw").glob("*.npz")):
    raw = np.load(f, allow_pickle=False)["marks0"]  # [launch, cta, mark, (ns, clk)]
    ns = raw[:, :, :, 0].astype(np.int64)
    t0 = ns[:, :, 0].min(1)[:, None]
    ok = ns >= 0
    at = np.where(ok, (ns - t0[:, :, None]) / 1e3, np.nan)
    print(
        f"\n== {f.name} v0 (MEASURED, median over 200 launches; us after first CTA start)"
    )
    print("mark  first   median  last   (CTAs with mark)")
    for m in ORDER:
        a = at[:, :, m]
        n = int(np.median(np.sum(~np.isnan(a), 1)))
        print(
            f"{m:4d} {np.median(np.nanmin(a, 1)):7.2f} {np.median(np.nanmedian(a, 1)):7.2f} "
            f"{np.median(np.nanmax(a, 1)):7.2f}  ({n})"
        )

    def iv(a, b, ctas, label):
        d = at[:, ctas, b] - at[:, ctas, a]
        print(
            f"  {label:44s} med {np.median(np.nanmedian(d, 1)):6.2f}  "
            f"p90-CTA {np.median(np.nanpercentile(d, 90, 1)):6.2f}"
        )

    wa = np.arange(128)
    allc = np.arange(132)
    print(" per-CTA intervals (median over launches of CTA median / CTA p90):")
    iv(2, 3, wa, "wo_a: combine done -> wo_a weights in smem")
    iv(3, 4, wa, "wo_a: weights in -> combine group ready")
    iv(4, 5, wa, "wo_a: input ready -> tile done (act load+GEMV)")
    iv(5, 6, allc, "z barrier: own wo_a done (5) -> all z (6)")
    iv(6, 7, allc, "wo_b: z ready -> wo_b weights in (+z act load)")
    iv(7, 8, allc, "wo_b: weights in -> end (2-3 tiles)")
    iv(7, 8, np.arange(56), "  wo_b 3-tile CTAs 0-55")
    iv(7, 8, np.arange(56, 132), "  wo_b 2-tile CTAs 56-131")
    # which CTA is last at key marks
    for m in (15, 16, 1, 2, 5, 8):
        last = np.nanargmax(at[:, :, m], 1)
        vals, cnt = np.unique(last, return_counts=True)
        top = sorted(zip(cnt, vals))[-3:][::-1]
        print(
            f"  last CTA at mark {m}: "
            + ", ".join(f"{v} ({c / 2:.0f}%)" for c, v in top)
        )
    # critical-path cut: last mark k -> last mark k+1
    lm = {m: np.nanmax(at[:, :, m], 1) for m in ORDER}
    print(
        " last-to-last gaps:",
        " ".join(
            f"{a}->{b} {np.median(lm[b] - lm[a]):.2f}" for a, b in zip(ORDER, ORDER[1:])
        ),
    )
    # did weights or the counter bind for wo_a on the CTA that finishes wo_a last?
    late = np.nanargmax(at[:, :128, 5], 1)
    w = at[np.arange(200), late, 3]
    c = at[np.arange(200), late, 4]
    d2 = at[np.arange(200), late, 2]
    print(
        f"  last wo_a CTA: combine done {np.median(d2):.2f}, weights {np.median(w):.2f}, input ready {np.median(c):.2f}"
    )
    late = np.nanargmax(at[:, :, 8], 1)
    print(
        f"  last-ending CTA: z {np.median(at[np.arange(200), late, 6]):.2f}, wo_b weights {np.median(at[np.arange(200), late, 7]):.2f}, end {np.median(at[np.arange(200), late, 8]):.2f}"
    )

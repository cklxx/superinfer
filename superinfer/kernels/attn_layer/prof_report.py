# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only: the serving layer launch's per-CTA marks, as
check_back_half's ``timeline`` prints the harness's.

Reads the ``layer<id>_pid<pid>.npy`` files that SUPERINFER_ATTN_PROF writes
(``[launches, CTAs, marks, (globaltimer ns, clock64)]``): per mark, the
earliest / median / latest CTA in us after the launch's earliest CTA start,
the per-CTA time since the previous mark, and the median SM MHz; medians over
launches.

    python superinfer/kernels/attn_layer/prof_report.py FILE.npy [...]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_back_half import MARKS  # noqa: E402


def report(path: str) -> None:
    a = np.load(path).astype(np.float64)
    order = [i for i, _ in MARKS]
    pr = a[:, :, order]
    pr[pr < 0] = np.nan
    ns, clk = pr[..., 0], pr[..., 1]
    at = (ns - np.nanmin(ns[:, :, 0], axis=1)[:, None, None]) / 1e3
    span_ns = ns[:, :, -1] - ns[:, :, 0]
    ghz = (clk[:, :, -1] - clk[:, :, 0]) / span_ns
    prev = np.fmax.accumulate(np.where(np.isnan(clk), -np.inf, clk), axis=2)
    steps = (clk[:, :, 1:] - prev[:, :, :-1]) / np.nanmedian(ghz) / 1e3
    print(
        f"{Path(path).name}: {len(a)} launches, SM {np.nanmedian(ghz) * 1e3:.0f} "
        "MHz (us, median over launches)"
    )
    print("  mark                     first  median    last | per-CTA since prev")
    for i, (_, name) in enumerate(MARKS):
        if np.isnan(at[:, :, i]).all():
            continue
        cols = [
            np.nanmedian(f(at[:, :, i], axis=1))
            for f in (np.nanmin, np.nanmedian, np.nanmax)
        ]
        line = f"  {name:22s} " + " ".join(f"{c:7.2f}" for c in cols)
        if i:
            line += f" | {np.nanmedian(np.nanmedian(steps[:, :, i - 1], 1)):7.2f}"
        print(line)


if __name__ == "__main__":
    for f in sys.argv[1:]:
        report(f)

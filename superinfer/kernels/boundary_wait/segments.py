# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-ordinal boundary wait and per-rank segment times (CLAIMS.md sizing).

    python superinfer/kernels/boundary_wait/segments.py DIR

From the same ``rank<r>.pt`` as parse_stamps.py. The segment before boundary
k on rank r is its own-clock time from the collector release at k - 1 to the
publisher's stores issued at k: the rank's work for that sublayer. Prints per
decode-step ordinal the mean poll wait, mean segment, mean rank spread
(max - min) of the segment and the late-rank shares, then:

- late-rank persistence (late rank at k equals that at k - 1; 0.25 if
  random);
- systematic imbalance: sum over ordinals of the largest per-rank mean
  segment deviation from the ordinal mean;
- sum over ordinals of the mean segment spread.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_stamps as ps  # noqa: E402


def main():
    directory = sys.argv[1]
    states = ps.load(directory, 4)
    per = [ps.launches(s["records"][ps.COLLECTOR], ps.CLUSTER, 40)[0] for s in states]
    bounds = ps.common(per)
    world = bounds.shape[1]
    issued = np.zeros(bounds.shape[:2], dtype=np.int64)
    for r, s in enumerate(states):
        pubs = [
            ps.launches(s["records"][k], 1, len(s["counters"][k]))[0]
            for k in range(ps.COLLECTOR)
        ]
        issued[:, r] = ps.publishers_for(bounds[:, r], np.concatenate(pubs))
    cuts = np.nonzero(np.diff(bounds[:, 0, 0]) > 400e3)[0] + 1
    steps = np.split(np.arange(len(bounds)), cuts)[1:-1]
    modal = max(set(map(len, steps)), key=[len(s) for s in steps].count)
    order = np.array([s for s in steps if len(s) == modal])  # [steps, ordinals]
    poll = (bounds[:, :, 3] - bounds[:, :, 2]) / 1e3
    seg = np.full(poll.shape, np.nan)
    seg[1:] = (issued[1:] - bounds[:-1, :, 3]) / 1e3
    wait, late, segs = poll.max(1)[order], poll.argmin(1)[order], seg[order]
    print(f"{len(order)} decode steps of {modal} boundaries")
    print("ordinal  wait_us  segment_us  spread_us  late-rank shares")
    spreads = []
    for k in range(modal):
        share = np.bincount(late[:, k], minlength=world) / len(late)
        spread = float(np.nanmean(segs[:, k].max(1) - segs[:, k].min(1)))
        spreads.append(spread)
        print(
            f"{k:7d}  {wait[:, k].mean():7.2f}  {np.nanmean(segs[:, k]):10.2f}  "
            f"{spread:9.2f}  {np.round(share, 2).tolist()}"
        )
    mean_seg = np.nanmean(segs, 0)
    deviation = mean_seg - mean_seg.mean(1, keepdims=True)
    print(
        f"late-rank persistence {(late[:, 1:] == late[:, :-1]).mean():.3f} (0.25 "
        f"random); systematic imbalance {np.nansum(deviation.max(1)):.1f} us/step; "
        f"segment spread sum {np.nansum(spreads):.1f} us/step; poll wait "
        f"{wait.sum(1).mean():.1f} us/step"
    )


if __name__ == "__main__":
    main()

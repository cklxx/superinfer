# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Boundary wait from the Lamport mHC kernels' stamps (CLAIMS.md).

    python superinfer/kernels/boundary_wait/parse_stamps.py DIR [--json OUT]

DIR holds ``rank<r>.pt`` from ``SUPERINFER_MHC_STAMPS`` (all_reduce_mhc.py).
Per rank, CTA records are grouped into launches (launches of one kernel never
overlap: each waits on its predecessor's completion through PDL) and keyed by
CTA 0's launch count, which matches across ranks. All waits use one rank's
own clock:

- ``poll wait`` = last CTA release - first CTA first poll, per rank;
- ``entry wait`` = last CTA release - first CTA entry, per rank (includes the
  collector's PDL wait for its own publisher).

Per boundary the wait is the max over ranks (the earliest rank's); the rank
with the least poll wait is the late rank. Steps split at launch gaps above
``--step-gap-us``; steps with the modal boundary count are decode steps, and
their per-step sums give the result, with a 95% t interval over 10
contiguous blocks of steps. Pairwise globaltimer offsets are bounded from
causality: a collector releases only after every peer's publisher issued its
stores, so offset(r) - offset(p) lies in
[max(publish_r - release_p), min(release_r - publish_p)], per 20 ms window
(the GPUs' timers drift by a few ppm).
"""

import argparse
import json
import os
import statistics
import sys

import numpy as np

COLLECTOR = 2
CLUSTER = 5  # collector CTAs per token
T975 = {9: 2.262}
# CLAIMS.md: per-step poll wait, MODEL [L, U] and the 2% bar
CLAIM_L, CLAIM_U, BAR, HALF_WIDTH = 150.0, 330.0, 170.0, 85.0


def load(directory: str, world: int) -> list[dict]:
    import torch

    states = []
    for rank in range(world):
        state = torch.load(os.path.join(directory, f"rank{rank}.pt"))
        state["records"] = [r.numpy() for r in state["records"]]
        state["counters"] = [c.numpy() for c in state["counters"]]
        states.append(state)
    return states


def launches(rows: np.ndarray, ctas_per_grid_x: int, cap: int):
    """Written records [rows, 8] -> [launches, 8]: min entry, max PDL release,
    min third stamp (first poll / stores issued), max release, max last stamp,
    gridDim.x, Lamport stage, launch count of CTA 0. Returns (launches,
    dropped groups)."""
    if not len(rows):
        return np.zeros((0, 8), dtype=np.int64), 0
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    last = np.where(rows[:, 4] != 0, rows[:, 4], rows[:, 2])
    out, dropped, start, end = [], 0, 0, last[0]
    for i in range(1, len(rows) + 1):
        if i < len(rows) and rows[i, 0] <= end:
            end = max(end, last[i])
            continue
        group, tail = rows[start:i], last[start:i]
        tags, anchor = group[:, 5], group[group[:, 7] == 0]
        grid = int(tags[0] >> 32)
        if (
            (tags == tags[0]).all()
            and len(anchor) == 1
            and len(group) == min(grid * ctas_per_grid_x, cap)
        ):
            out.append(
                [
                    group[:, 0].min(),
                    group[:, 1].max(),
                    group[:, 2].min(),
                    group[:, 3].max(),
                    tail.max(),
                    grid,
                    int(tags[0] & 0xFFFFFFFF),
                    anchor[0, 6],
                ]
            )
        else:
            dropped += 1
        if i < len(rows):
            start, end = i, last[i]
    return np.array(out, dtype=np.int64).reshape(-1, 8), dropped


def common(per_rank: list[np.ndarray]) -> np.ndarray:
    """[boundaries, ranks, 8] over the launch counts every rank recorded."""
    keys = set(per_rank[0][:, 7].tolist())
    for got in per_rank[1:]:
        keys &= set(got[:, 7].tolist())
    if not keys:
        raise ValueError("ranks share no launches")
    order = np.array(sorted(keys))
    stacked = []
    for got in per_rank:
        index = {int(k): i for i, k in enumerate(got[:, 7])}
        stacked.append(got[[index[int(k)] for k in order]])
    return np.stack(stacked, 1)


def publishers_for(collectors: np.ndarray, publishers: np.ndarray) -> np.ndarray:
    """Per collector launch, the min stores-issued stamp of the publisher
    launch that precedes it on the same rank (0 if none)."""
    if not len(publishers):
        return np.zeros(len(collectors), dtype=np.int64)
    order = np.argsort(publishers[:, 0])
    entries = publishers[order, 0]
    idx = np.searchsorted(entries, collectors[:, 0], side="right") - 1
    issued = np.zeros(len(collectors), dtype=np.int64)
    ok = idx >= 0
    # launches(): field 2 is the min over CTAs of the stores-issued stamp
    issued[ok] = publishers[order[idx[ok]], 2]
    return issued


def offsets(bounds: np.ndarray, issued: np.ndarray, window_ms: float = 20.0) -> dict:
    """Pairwise offset(r) - offset(p) intervals, ns, from causality, per window
    of ``window_ms`` on rank r's clock: H200 globaltimers drift apart by a few
    ppm (run 25), so one interval over seconds is not consistent. Reports the
    median interval width, the drift fitted over window midpoints, and whether
    every window's interval is non-empty."""
    world = bounds.shape[1]
    release = bounds[:, :, 3]
    out = {}
    for r in range(world):
        for p in range(r + 1, world):
            ok = (issued[:, r] > 0) & (issued[:, p] > 0)
            if not ok.any():
                out[f"{r}-{p}"] = {"consistent": False, "matched": 0}
                continue
            upper = release[ok, r] - issued[ok, p]
            lower = issued[ok, r] - release[ok, p]
            when = bounds[ok, r, 0]
            window = (when - when[0]) // int(window_ms * 1e6)
            rows = []
            for w in np.unique(window):
                sel = window == w
                rows.append(
                    (when[sel].mean(), lower[sel].max(), upper[sel].min(), sel.sum())
                )
            t, lo, up, n = (np.array(c, dtype=float) for c in zip(*rows))
            drift = (
                float(np.polyfit((t - t[0]) / 1e9, (lo + up) / 2, 1)[0]) / 1e3
                if len(rows) > 1 and t[-1] - t[0] > 1e8
                else None
            )
            out[f"{r}-{p}"] = {
                "lower_ns": int(lo[0]),
                "upper_ns": int(up[0]),
                "width_ns": int(np.median(up - lo)),
                "windows": len(rows),
                "inconsistent_windows": int((lo > up).sum()),
                "drift_ppm": drift,
                "consistent": bool((lo <= up).all()),
            }
    return out


def block_interval(values: list[float], blocks: int = 10):
    m = statistics.mean(values)
    if len(values) < 2 * blocks:
        return m, float("nan"), float("nan")
    size = len(values) // blocks
    means = [statistics.mean(values[i * size : (i + 1) * size]) for i in range(blocks)]
    h = T975[blocks - 1] * statistics.stdev(means) / blocks**0.5
    return m, m - h, m + h


def analyze(states: list[dict], step_gap_us: float = 400.0) -> dict:
    world = len(states)
    per_rank, dropped = [], []
    for state in states:
        caps = [len(c) for c in state["counters"]]
        got, bad = launches(state["records"][COLLECTOR], CLUSTER, caps[COLLECTOR])
        per_rank.append(got)
        dropped.append(bad)
    bounds = common(per_rank)  # [b, ranks, 8]
    issued = np.zeros(bounds.shape[:2], dtype=np.int64)
    for r, state in enumerate(states):
        caps = [len(c) for c in state["counters"]]
        pubs = [launches(state["records"][k], 1, caps[k])[0] for k in range(COLLECTOR)]
        issued[:, r] = publishers_for(bounds[:, r], np.concatenate(pubs))
    poll = (bounds[:, :, 3] - bounds[:, :, 2]) / 1e3  # us
    entry = (bounds[:, :, 3] - bounds[:, :, 0]) / 1e3
    wait_poll, wait_entry = poll.max(1), entry.max(1)
    floor = poll.min(1)
    late = poll.argmin(1)
    starts = bounds[:, 0, 0]
    cuts = np.nonzero(np.diff(starts) > step_gap_us * 1e3)[0] + 1
    steps = np.split(np.arange(len(bounds)), cuts)[1:-1]  # drop partial ends
    counts = [len(s) for s in steps]
    modal = statistics.mode(counts) if counts else 0
    decode = [s for s in steps if len(s) == modal]
    sums = {
        "poll_wait": [float(wait_poll[s].sum()) for s in decode],
        "entry_wait": [float(wait_entry[s].sum()) for s in decode],
        "poll_floor": [float(floor[s].sum()) for s in decode],
        "poll_excess": [float((wait_poll[s] - floor[s]).sum()) for s in decode],
    }
    summary = {}
    for name, values in sums.items():
        if not values:
            continue
        m, lo, hi = block_interval(values)
        summary[name] = {
            "mean": m,
            "ci95": [lo, hi],
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
        }
    idx = np.concatenate(decode) if decode else np.zeros(0, dtype=int)
    per_ordinal = {
        "poll_wait_mean": [
            float(np.mean([wait_poll[s[k]] for s in decode])) for k in range(modal)
        ]
        if decode
        else [],
        "late_rank_counts": [
            np.bincount([late[s[k]] for s in decode], minlength=world).tolist()
            for k in range(modal)
        ]
        if decode
        else [],
    }
    return {
        "ranks": world,
        "launches_per_rank": [len(p) for p in per_rank],
        "dropped_groups_per_rank": dropped,
        "boundaries": len(bounds),
        "step_counts": {
            int(k): int(v) for k, v in zip(*np.unique(counts, return_counts=True))
        },
        "boundaries_per_decode_step": modal,
        "decode_steps": len(decode),
        "per_step_us": summary,
        "late_rank_share": (np.bincount(late[idx], minlength=world) / max(len(idx), 1))
        .round(3)
        .tolist(),
        "per_boundary_poll_wait_us": {
            "p50": float(np.percentile(wait_poll[idx], 50)) if len(idx) else None,
            "p90": float(np.percentile(wait_poll[idx], 90)) if len(idx) else None,
        },
        "per_ordinal": per_ordinal,
        "clock_offsets": offsets(bounds, issued),
        "timer_min_step_ns": int(np.min(np.diff(np.unique(bounds[:, :, :5].ravel())))),
        "_rows": [
            (step, k, int(bounds[b, 0, 7]), *poll[b].round(3), *entry[b].round(3))
            for step, s in enumerate(decode)
            for k, b in enumerate(s)
        ],
    }


def verdict(result: dict) -> str:
    s = result["per_step_us"].get("poll_wait")
    if s is None:
        return "BOUNDARY-WAIT FAIL: no decode steps"
    m, (lo, hi) = s["mean"], s["ci95"]
    h = (hi - lo) / 2
    meets = hi >= 0.8 * CLAIM_L and lo <= 1.2 * CLAIM_U
    call = (
        "CONTINUE candidate (boundaries, optimization-rules 3.6)"
        if lo >= BAR
        else "below the 170 us bar"
        if hi < BAR
        else "straddles the 170 us bar"
    )
    return (
        f"BOUNDARY-WAIT {'PASS' if meets and h <= HALF_WIDTH else 'FAIL'}: "
        f"per-step poll wait {m:.1f} us, 95% CI [{lo:.1f}, {hi:.1f}] "
        f"(half-width {h:.1f} <= {HALF_WIDTH}); CLAIMS [L,U]=[{CLAIM_L:.0f},"
        f"{CLAIM_U:.0f}], CI must meet [{0.8 * CLAIM_L:.0f}, {1.2 * CLAIM_U:.0f}]"
        f": {'meets' if meets else 'MISSES'}; {call}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--step-gap-us", type=float, default=400.0)
    p.add_argument("--json")
    p.add_argument("--csv", help="per decode-step boundary: poll / entry waits")
    a = p.parse_args()
    result = analyze(load(a.directory, a.world), a.step_gap_us)
    printable = {k: v for k, v in result.items() if not k.startswith("_")}
    text = json.dumps(printable, indent=1, default=lambda o: o.item())
    if a.json:
        with open(a.json, "w") as f:
            f.write(text)
    if a.csv:
        with open(a.csv, "w") as f:
            ranks = range(result["ranks"])
            f.write(
                ",".join(
                    ["step", "ordinal", "launch"]
                    + [f"poll_r{r}" for r in ranks]
                    + [f"entry_r{r}" for r in ranks]
                )
                + "\n"
            )
            for row in result["_rows"]:
                f.write(",".join(map(str, row)) + "\n")
    s = result["per_step_us"]
    print(
        f"MEASURED stamps: {result['decode_steps']} decode steps of "
        f"{result['boundaries_per_decode_step']} collector boundaries, launches "
        f"per rank {result['launches_per_rank']}, dropped groups "
        f"{result['dropped_groups_per_rank']}, common {result['boundaries']}"
    )
    for name in ("poll_wait", "entry_wait", "poll_floor", "poll_excess"):
        if name in s:
            v = s[name]
            print(
                f"  per-step {name}: mean {v['mean']:.1f} us, 95% CI "
                f"[{v['ci95'][0]:.1f}, {v['ci95'][1]:.1f}], p50 {v['p50']:.1f}, "
                f"p90 {v['p90']:.1f}"
            )
    print(f"  late rank share {result['late_rank_share']}")
    for pair, o in result["clock_offsets"].items():
        print(
            f"  clock offset {pair}: [{o.get('lower_ns')}, {o.get('upper_ns')}] ns, "
            f"width "
            f"{o.get('width_ns')} ns (median over {o.get('windows')} windows), drift "
            f"{o.get('drift_ppm')} ppm{'' if o['consistent'] else ' INCONSISTENT'}"
        )
    print(f"  globaltimer min step {result['timer_min_step_ns']} ns")
    print(verdict(result))
    sys.exit(0)


if __name__ == "__main__":
    main()

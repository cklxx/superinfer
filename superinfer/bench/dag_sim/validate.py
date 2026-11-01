# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Validation of the what-if replay (README "Validation"). All inputs MEASURED.

    imgpy -I validate.py [DATA_DIR]

V0 identity: run 27 and run 24, unmodified replay -> every node end exact.
V1 typical launch: per (rank, node) medians of launch latency, work and
   collective post-arrival time over run 27's 26 launches, replayed as one
   launch, vs the measured median span.
V2 launch-to-launch (run 27): latencies fixed at their medians, each launch's
   own works -> predicted span per launch vs measured. Baselines: the median
   span (no model) and the linear critical-path estimate (median span plus the
   work change of the nodes on the median launch's binding chain).
V3 cross-run (run 24 node trace on run 27's topology): run 27 median latencies,
   run 24 works -> run 24 spans, with the same baselines.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sim  # noqa: E402


def rel_root(g):
    t0 = np.where(g.traced[None, None], g.start, np.inf).min(2, keepdims=True)
    return g.start - t0


def medians(g):
    med = lambda a: np.nanmedian(a, 1, keepdims=True)  # noqa: E731
    return med(g.lam), med(g.work), med(g.post), med(rel_root(g))


def binding_chain(g, end, rank=0, launch=0):
    """Nodes on the latest-end predecessor walk of one replayed launch."""
    e = end[rank, launch]
    i = int(np.argmax(np.where(g.traced, e, -np.inf)))
    chain = []
    while True:
        chain.append(i)
        p = g.preds[i]
        if not p:
            break
        i = max(p, key=lambda j: e[j])
    return np.array(chain)


def errors(pred, meas):
    d = (pred - meas) / 1e3
    return (
        f"median |err| {np.median(np.abs(d)):.1f} us, bias {np.median(d):+.1f}, "
        f"p90 |err| {np.percentile(np.abs(d), 90):.1f}, max |err| {np.abs(d).max():.1f}"
    )


def main():
    data = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "data")
    for role in sim.ROLES:
        g27 = sim.load(data / f"run27-{role}.npz")
        g24 = sim.load(data / f"run24-{role}.npz")
        print(f"== {role}")
        for name, g in (("run 27", g27), ("run 24", g24)):
            end, span = g.replay()
            err = np.abs(end - g.end)[:, :, g.traced].max()
            print(
                f"V0 {name}: {g.start.shape[0]} ranks x {g.start.shape[1]} launches, "
                f"max |end' - end| {err:.0f} ns; measured median span "
                f"{np.median(g.measured_span()) / 1e3:.1f} us; collective "
                f"instances outside the sync model {g.bad_collective}"
            )
        lam, work, post, root = medians(g27)
        _, span = g27.replay(lam=lam, work=work, post=post, root=root)
        meas = np.median(g27.measured_span())
        print(
            f"V1 typical launch: replayed span (median over ranks) "
            f"{np.median(span) / 1e3:.1f} us vs measured median {meas / 1e3:.1f} us "
            f"({(np.median(span) - meas) / 1e3:+.1f})"
        )
        end_med, _ = g27.replay(lam=lam, work=work, post=post, root=root)
        chain = binding_chain(g27, end_med)
        wmed = np.nanmedian(g27.work, 1, keepdims=True)
        for name, g in (("V2 run 27", g27), ("V3 run 24", g24)):
            _, pred = g.replay(lam=lam, root=root)
            meas = g.measured_span()
            ref = np.median(g27.measured_span())
            linear = ref + (g.work[:, :, chain] - wmed[:, :, chain]).sum(2)
            print(
                f"{name} ({meas.size} rank-launches, measured median "
                f"{np.median(meas) / 1e3:.1f} us):"
            )
            print(f"   DAG replay      {errors(pred, meas)}")
            print(f"   chain-linear    {errors(linear, meas)}")
            print(f"   median only     {errors(np.full_like(meas, ref), meas)}")


if __name__ == "__main__":
    main()

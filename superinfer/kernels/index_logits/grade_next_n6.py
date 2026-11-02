# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grade bench_next_n6.py's points.jsonl against CLAIMS.md record 1 (X1-X6).

Prints one line per prediction and a last line ``VERDICT GO|STOP ...``, or
``INVALID ...`` when the measurement itself is unusable (X1 failed, points
missing). Pure Python.

    python grade_next_n6.py points.jsonl [--self-test]
"""

import json
import sys

# (layout, L, layers a step) at run 26 lengths and at real-trace p50.
RUN26 = (("ratio 1", 338454, 5), ("ratio 2", 169227, 3))
REAL = (("ratio 1", 76000, 5), ("ratio 2", 38000, 3))
BAR = 60.0
X2 = {("ratio 1", 338454): (21.3, 26.8), ("ratio 2", 169227): (15.3, 18.5)}
X4_CLAIM, X4_STOP = 0.055, 0.074
X5_BAND = (-39.0, 83.0)
X6_RATIO = 0.6


def slope(points, layout, arm, lo=32768, hi=400000):
    xs = [p["L"] / 1e3 for p in points if p["layout"] == layout and lo <= p["L"] <= hi]
    ys = [p[arm]["p50"] for p in points if p["layout"] == layout and lo <= p["L"] <= hi]
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def step_saving(at, rows, arm):
    total = 0.0
    for layout, L, layers in rows:
        p = at.get((layout, L))
        if p is None:
            return None
        total += layers * (p["flat"]["p50"] - p[arm]["p50"])
    return total


def grade(points):
    out = []
    at = {(p["layout"], p["L"]): p for p in points}
    bad = [p for p in points if p["errors"]]
    if not points:
        return ["INVALID no points"]
    if bad:
        out.append(
            f"X1 FAIL: {len(bad)} points, first {bad[0]['layout']} "
            f"L={bad[0]['L']}: {bad[0]['errors'][:2]}"
        )
        return out + ["INVALID X1 failed: the arm is not exact, STOP"]
    out.append(
        f"X1 PASS: logits torch.equal and top-512 equal at all {len(points)} points"
    )
    for (layout, L), (lo, hi) in X2.items():
        p = at.get((layout, L))
        if p is None:
            return out + [f"INVALID missing {layout} L={L}"]
        v = p["n6"]["p50"]
        out.append(
            f"X2 {layout} L={L}: n6 {v:.2f} us (flat {p['flat']['p50']:.2f}) "
            f"band [{lo}, {hi}] {'in' if lo <= v <= hi else 'OUT'}"
        )
    x3 = step_saving(at, RUN26, "n6")
    real = step_saving(at, REAL, "n6")
    if x3 is None:
        return out + ["INVALID missing run 26 points"]
    out.append(
        f"X3 step saving at run 26 lengths: {x3:+.1f} us/step (bar {BAR}) "
        + ("PASS" if x3 >= BAR else "FAIL")
    )
    if real is not None:
        out.append(
            f"REAL step saving at real-trace p50 lengths: {real:+.1f} us/step "
            "(reported; MODEL [+20, +35])"
        )
    s6, sf = slope(points, "ratio 1", "n6"), slope(points, "ratio 1", "flat")
    s4 = slope(points, "ratio 1", "n4")
    if None in (s6, sf, s4):
        return out + ["INVALID too few ratio-1 points for slopes"]
    out.append(
        f"X4 ratio-1 slope n6 {s6:.4f} us/1K (claim <= {X4_CLAIM}, "
        f"stop > {X4_STOP}); flat {sf:.4f}"
    )
    x5 = step_saving(at, RUN26, "n4+n2")
    out.append(
        f"X5 4+2 step saving {x5:+.1f} us/step "
        f"(MODEL [{X5_BAND[0]}, {X5_BAND[1]}], reported)"
    )
    x6 = s4 <= X6_RATIO * sf
    out.append(
        f"X6 n4 slope {s4:.4f} vs {X6_RATIO} x flat {X6_RATIO * sf:.4f}: "
        + ("holds" if x6 else "FAILS (copies model withdrawn)")
    )
    stops = []
    if x3 < BAR:
        stops.append(f"X3 {x3:+.1f} < {BAR}")
    if s6 > X4_STOP:
        stops.append(f"X4 slope {s6:.4f} > {X4_STOP}")
    if not x6:
        stops.append("X6 failed")
    if stops:
        out.append("VERDICT STOP: " + "; ".join(stops))
    else:
        out.append(
            f"VERDICT GO: X1 exact, X3 {x3:+.1f} us/step, real trace {real:+.1f}"
        )
    return out


def _fixture(n6_slope, errors=()):
    pts = []
    for layout, a, b in (("ratio 1", 8.19, 0.1112), ("ratio 2", 8.75, 0.1002)):
        for L in (32768, 38000, 76000, 100000, 169227, 256000, 338454, 400000):
            k = L / 1e3
            pts.append(
                dict(
                    layout=layout,
                    L=L,
                    errors=list(errors),
                    **{
                        "flat": {"p50": a + b * k},
                        "n6": {"p50": a + n6_slope * k},
                        "n4": {"p50": a + b / 3 * k},
                        "n4+n2": {"p50": 2 * a + b / 2 * k},
                    },
                )
            )
    return pts


def self_test():
    cases = [
        (_fixture(0.040), "VERDICT GO"),
        (_fixture(0.100), "VERDICT STOP"),
        (_fixture(0.040, errors=["row 0: 3 of 9 logits differ"]), "INVALID"),
        ([], "INVALID"),
    ]
    for pts, want in cases:
        got = grade(pts)[-1]
        assert got.startswith(want), (want, got)
        print(f"self-test ok: {want} -> {got}")
    print("GRADE SELF-TEST PASS")


def main():
    if "--self-test" in sys.argv:
        self_test()
        return 0
    with open(sys.argv[1]) as f:
        points = [json.loads(line) for line in f if line.strip()]
    for line in grade(points):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
"""Aggregate accept-repeat.sh's per-repeat REAL-AL lines into one verdict line.

    python3 -I accept_repeat_report.py OUT_DIR ARM_A ARM_B REFERENCE

Reads every `REAL-AL: <arm>-r<rep> AL <x> over <n> drafts` line under OUT_DIR,
groups by arm, and prints a single `ACCEPT-REPEAT:` line.

At three repeats per arm there is no statistical power to find, only to lose:
the smallest one-sided p an exact permutation test can return over two arms of
three is 1/C(6,3) = 0.05, and that needs the arms' ranges to be fully disjoint.
So the test this reports is deliberately the blunt one -- disjoint ranges or
not -- rather than a t-test that would imply more resolution than six numbers
carry.

The verdict also reports whether the difference clears the 0.078 AL threshold
(2% at the A-stack step), because a difference can be real and still not be
worth shipping, which is the state the 11-01 rows are already in.
"""

from __future__ import annotations

import math
import re
import sys
from itertools import combinations
from pathlib import Path

THRESHOLD = 0.078  # AL difference worth 2% at the A-stack step
LINE = re.compile(r"REAL-AL:\s+(?P<arm>\S+?)-r(?P<rep>\d+)\s+AL\s+(?P<al>[0-9.]+)")


def collect(root: Path) -> dict[str, list[float]]:
    """Arm name -> AL per repeat, in repeat order."""
    found: dict[str, dict[int, float]] = {}
    for path in sorted(root.rglob("real_al.txt")):
        for match in LINE.finditer(path.read_text()):
            arm = match["arm"]
            found.setdefault(arm, {})[int(match["rep"])] = float(match["al"])
    return {arm: [reps[k] for k in sorted(reps)] for arm, reps in found.items()}


def spread(values: list[float]) -> float:
    return max(values) - min(values) if values else math.nan


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def disjoint(a: list[float], b: list[float]) -> bool:
    """True when every value of one arm beats every value of the other."""
    return min(a) > max(b) or min(b) > max(a)


def permutation_p(a: list[float], b: list[float], direction: float = 1.0) -> float:
    """One-sided exact permutation p on the difference of means, in the
    direction of `direction`'s sign (the reference's: A - B > 0 when positive).

    Enumerates every way to split the pooled values into groups of the original
    sizes and counts how many reach a difference at least as large as observed.
    """
    if direction < 0:
        a, b = b, a
    pooled = a + b
    observed = mean(a) - mean(b)
    total = extreme = 0
    for pick in combinations(range(len(pooled)), len(a)):
        left = [pooled[i] for i in pick]
        right = [pooled[i] for i in range(len(pooled)) if i not in set(pick)]
        total += 1
        if (mean(left) - mean(right)) >= observed - 1e-12:
            extreme += 1
    return extreme / total if total else math.nan


def verdict(a: list[float], b: list[float], reference: float) -> str:
    if len(a) < 2 or len(b) < 2:
        return "INCONCLUSIVE"
    if not disjoint(a, b):
        return "NOISE"
    if reference and (mean(a) - mean(b)) * reference < 0:
        return "REVERSED"
    return "SURVIVES"


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    root, arm_a, arm_b, reference = (
        Path(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        float(sys.argv[4]),
    )
    found = collect(root)
    a, b = found.get(arm_a, []), found.get(arm_b, [])
    if not a or not b:
        print(
            f"ACCEPT-REPEAT: INCONCLUSIVE no AL found for "
            f"{arm_a if not a else arm_b} under {root}"
        )
        return 1

    diff = mean(a) - mean(b)
    state = verdict(a, b, reference)
    detail = (
        f"ACCEPT-REPEAT: {state} {arm_a} vs {arm_b} "
        f"n={len(a)}/{len(b)} "
        f"AL {mean(a):.4f} (spread {spread(a):.4f}) vs "
        f"{mean(b):.4f} (spread {spread(b):.4f}) "
        f"diff {diff:+.4f} vs reference {reference:+.4f} "
        f"ranges {'disjoint' if disjoint(a, b) else 'overlap'}"
    )
    if len(a) >= 2 and len(b) >= 2:
        detail += f" p={permutation_p(a, b, reference or 1.0):.3f}"
    detail += (
        f" threshold {THRESHOLD}: {'clears' if abs(diff) >= THRESHOLD else 'below'}"
    )
    print(detail)
    for arm, values in ((arm_a, a), (arm_b, b)):
        # real_al_client.py prints AL to 3 decimals; do not imply a fourth.
        print(f"  {arm}: " + " ".join(f"{v:.3f}" for v in values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

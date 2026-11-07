# SPDX-License-Identifier: Apache-2.0
"""Does the Markov table survive FP8? A CPU gate that runs before any GPU time is spent.

The plan item is "test FP8 for the Markov table and the draft LM head, with real acceptance as the
correctness gate". Real acceptance needs weights and a device. This module is the part that does
not: it quantises a table to E4M3 exactly as the kernel would, and reports how much of the
selection changes, so a bad format is caught on the desktop instead of on a rented H200.

What it measures, and what it deliberately does not:

* MEASURED: the E4M3 round-trip error per value, the fraction of rows whose argmax survives
  quantisation, and the change in top-1 margin.
* NOT measured: acceptance length. That number only exists once a drafter runs on a device, so
  this gate is a filter, not a result. A table that loses selections here cannot pass there.

Pure Python on purpose: it must run on a laptop with no numpy and no weights, and the same
arithmetic has to hold wherever it is rerun.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

E4M3_MAX = 448.0
E4M3_MIN_NORMAL = 2.0**-6
E4M3_MIN_SUBNORMAL = 2.0**-9


def quantize_e4m3(value: float) -> float:
    """Round to the nearest E4M3 value (4 exponent bits, 3 mantissa bits, no infinities)."""
    if value != value:  # NaN stays NaN; the table never holds one, and pretending otherwise hides a bug
        raise ValueError("NaN in the table")
    if value == 0.0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    if magnitude > E4M3_MAX:
        return sign * E4M3_MAX
    if magnitude < E4M3_MIN_SUBNORMAL / 2:
        return 0.0
    if magnitude < E4M3_MIN_NORMAL:
        # Subnormals are multiples of 2**-9; round half to even on that grid.
        steps = magnitude / E4M3_MIN_SUBNORMAL
        return sign * round_half_even(steps) * E4M3_MIN_SUBNORMAL
    fraction, exponent = math.frexp(magnitude)  # magnitude = fraction * 2**exponent, 0.5 <= fraction < 1
    mantissa = fraction * 2.0  # now 1 <= mantissa < 2, and value = mantissa * 2**(exponent - 1)
    exponent -= 1
    mantissa = round_half_even(mantissa * 8.0) / 8.0
    if mantissa >= 2.0:
        mantissa, exponent = 1.0, exponent + 1
    result = math.ldexp(mantissa, exponent)
    return sign * min(result, E4M3_MAX)


def round_half_even(value: float) -> int:
    """The tie rule E4M3 conversion uses; away-from-zero ties would bias the table upward."""
    lower = math.floor(value)
    remainder = value - lower
    if remainder > 0.5:
        return int(lower) + 1
    if remainder < 0.5:
        return int(lower)
    return int(lower) if lower % 2 == 0 else int(lower) + 1


@dataclass
class RowReport:
    rows: int
    kept: int
    max_abs_error: float
    max_rel_error: float
    min_margin_delta: float

    @property
    def kept_ratio(self) -> float:
        return self.kept / self.rows if self.rows else 0.0


def quantize_row(row: list[float]) -> list[float]:
    """One row of the table at a per-row scale, which is what the kernel feeds the tensor cores."""
    peak = max((abs(v) for v in row), default=0.0)
    if peak == 0.0:
        return list(row)
    scale = peak / E4M3_MAX  # per-row scale: the largest weight maps to the format maximum
    return [quantize_e4m3(v / scale) * scale for v in row]


def compare_rows(rows: list[list[float]]) -> RowReport:
    """How many rows keep their argmax, and how far the values move."""
    kept = 0
    max_abs = 0.0
    max_rel = 0.0
    margin = 0.0
    for row in rows:
        if not row:
            continue
        quantised = quantize_row(row)
        before = max(range(len(row)), key=lambda i: (row[i], -i))
        after = max(range(len(quantised)), key=lambda i: (quantised[i], -i))
        if before == after:
            kept += 1
        for original, changed in zip(row, quantised):
            error = abs(original - changed)
            max_abs = max(max_abs, error)
            if original:
                max_rel = max(max_rel, error / abs(original))
        if len(row) > 1:
            margin += _top_margin(quantised) - _top_margin(row)
    return RowReport(rows=len(rows), kept=kept, max_abs_error=max_abs, max_rel_error=max_rel, min_margin_delta=margin)


def _top_margin(values: list[float]) -> float:
    """Distance between the winner and the runner-up: how much error the selection tolerates."""
    ordered = sorted(values, reverse=True)
    return ordered[0] - ordered[1]


def gate(report: RowReport, min_kept_ratio: float, max_rel_error: float) -> tuple[bool, str]:
    ok = report.kept_ratio >= min_kept_ratio and report.max_rel_error <= max_rel_error
    line = (
        "MARKOV-FP8-GATE: {status} rows={rows} kept={kept} kept_ratio={ratio:.6f} "
        "max_abs_error={abs_err:.6g} max_rel_error={rel_err:.6g} "
        "thresholds kept>={min_kept} rel<={max_rel}".format(
            status="PASS" if ok else "FAIL",
            rows=report.rows,
            kept=report.kept,
            ratio=report.kept_ratio,
            abs_err=report.max_abs_error,
            rel_err=report.max_rel_error,
            min_kept=min_kept_ratio,
            max_rel=max_rel_error,
        )
    )
    return ok, line


def load_rows(path: Path) -> list[list[float]]:
    """JSONL of numeric rows; a whole JSON array of rows is accepted too."""
    text = path.read_text().strip()
    if not text:
        raise ValueError(f"{path}: empty")
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not rows or not all(isinstance(row, list) for row in rows):
        raise ValueError(f"{path}: expected a list of rows")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="JSON or JSONL of numeric rows (one per vocabulary row)")
    parser.add_argument("--min-kept-ratio", type=float, default=0.999)
    parser.add_argument("--max-rel-error", type=float, default=0.07)  # E4M3 has 3 mantissa bits
    args = parser.parse_args()
    ok, line = gate(compare_rows(load_rows(args.table)), args.min_kept_ratio, args.max_rel_error)
    print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Bench caller: optionally read a measurement report, then pass its alpha to the library."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

from superinfer.mpk.adapters.mirage.single_card import ALPHA_US, Refused, bench


def measured_alpha(path: Path) -> float:
    """Read an explicitly requested 10,240-byte NCCL alpha report at the caller boundary."""
    match = re.search(r"^# .*: ([0-9.]+) µs per 10,240 B allreduce", path.read_text(), re.MULTILINE)
    if not match:
        raise Refused(f"cannot read the measured alpha from {path}")
    alpha = float(match[1])
    if not math.isfinite(alpha) or alpha <= 0:
        raise Refused(f"invalid measured alpha {alpha} in {path}")
    return alpha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--alpha-report", type=Path, help="override the default measured alpha with this report")
    args, remaining = parser.parse_known_args(argv)
    try:
        alpha = measured_alpha(args.alpha_report) if args.alpha_report is not None else ALPHA_US
        return bench(remaining, alpha=alpha)
    except (OSError, Refused) as exc:
        print(f"BENCH-W4A8: FAIL {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

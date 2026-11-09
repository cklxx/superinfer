# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Turn time_markov_shard.py output into the one MARKOV-RETIME verdict line.

The H200 run is a go/no-go for the SXM session: the record-2 (shard-cublas) saving,
minus the 5 x 3.9 us exchange MODEL, decides whether the shard goes in front of the
SXM measurements at a 90 us gate. The number to take is the one after `minus exchange
MODEL`; it is already net. Run 25's shard-cublas line read gross +118.14 us and net
+98.64 us, so it clears the 90 us gate (subtracting the exchange again would be wrong).

    python scripts/markov_retime_verdict.py /data/evidence/time.log --gate-us 90
    MARKOV-RETIME: saving=98.64 ci=[98.44,98.83] gate=90 -> INCLUDE
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SAVING_RE = re.compile(
    r"SAVING shard-cublas vs stock:.*?"
    r"minus exchange MODEL [\d.]+ us:\s*"
    r"(?P<mean>[+-]?\d+(?:\.\d+)?) us,\s*"
    r"CI \[\s*(?P<lo>[+-]?\d+(?:\.\d+)?),\s*"
    r"(?P<hi>[+-]?\d+(?:\.\d+)?)\]"
)


def parse_saving(text: str) -> tuple[float, float, float] | None:
    """Mean and 95% CI of the net record-2 saving, or None when the line is absent."""
    matches = list(SAVING_RE.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    return (
        float(match.group("mean")),
        float(match.group("lo")),
        float(match.group("hi")),
    )


def verdict_line(saving: tuple[float, float, float] | None, gate_us: float) -> str:
    gate = f"{gate_us:g}"
    if saving is None:
        return (
            f"MARKOV-RETIME: saving=n/a ci=[n/a,n/a] gate={gate} -> EXCLUDE "
            "(no shard-cublas SAVING line)"
        )
    mean, lo, hi = saving
    decision = "INCLUDE" if mean >= gate_us else "EXCLUDE"
    return (
        f"MARKOV-RETIME: saving={mean:.2f} ci=[{lo:.2f},{hi:.2f}] "
        f"gate={gate} -> {decision}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--gate-us", type=float, default=90.0)
    args = parser.parse_args(argv)
    text = args.log.read_text(errors="replace") if args.log.exists() else ""
    saving = parse_saving(text)
    print(verdict_line(saving, args.gate_us))
    return 0 if saving is not None else 1


if __name__ == "__main__":
    sys.exit(main())

"""Compare legacy and direct-H200 r6sim dumps of the same graph; step totals remain MODEL."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("legacy", type=Path)
    ap.add_argument("h200", type=Path)
    a = ap.parse_args()
    try:
        old, new = (json.loads(p.read_text()) for p in (a.legacy, a.h200))
        if old["graph"] != new["graph"] or [t[:2] for t in old["tasks"]] != [t[:2] for t in new["tasks"]]:
            raise ValueError("not the same graph/task order")
        sources = new["price_sources"]
        rows = defaultdict(lambda: [0, 0.0, 0.0])
        for before, after, source in zip(old["tasks"], new["tasks"], sources, strict=True):
            part, kind, us = before
            key = (part, kind, source)
            rows[key][0] += 1
            rows[key][1] += us
            rows[key][2] += after[2]
        print(f"PRICES inputs: legacy {a.legacy} | H200 {a.h200}")
        print(f"PRICES MODEL static ms: legacy {old['ms']['static']:.3f} | H200-backed {new['ms']['static']:.3f}")
        print(f"PRICES MODEL retained event hop {new['hop_us']} us; AR/skew/post and uncovered prices unchanged (prices.sh)")
        for (part, kind, source), (n, before, after) in sorted(rows.items()):
            print(
                f"PRICES p{part} {kind} x{n}: mean/task us legacy MODEL {before / n:.6f} | "
                f"new {after / n:.6f}; sum us {before:.6f} | {after:.6f}; {source}"
            )
        print(f"PRICES: PASS {len(old['tasks'])} tasks compared; H200-backed step is MODEL, not measured wall time")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"PRICES: FAIL {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

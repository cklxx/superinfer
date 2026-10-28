"""PREFILL-SKIP-AB: the DSpark step graph with MPK_PREFILL_SKIP=1 (a prefill pass before the prompt's last skips the
draft and back parts, wire.prefill_skip) against MPK_PREFILL_SKIP=0, from two node-dspark.sh run directories on the
same prompts. The skip must change no decoded id and no accept count: the last prefill pass still drafts.

    python scripts/prefill_skip_ab.py --off <node-dspark-* dir> --on <node-dspark-* dir>

Reads each run's result.json (dspark_launch: per prompt its decoded ids, eagle3_commit's histogram `hist` and
`ttft_ms`). Prints, per prompt,
  PREFILL-SKIP-AB: <name> ids <identical|differ at <i>> hist <off> vs <on> TTFT <off> -> <on> ms
then `PREFILL-SKIP-AB: PASS|FAIL ...`, PASS when every prompt's ids and histogram are identical.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def first_difference(a: list[int], b: list[int]) -> int | None:
    n = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    return None if n == len(a) == len(b) else n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--on", type=Path, required=True)
    a = ap.parse_args(argv)
    say = lambda what: print(f"PREFILL-SKIP-AB: {what}", flush=True)  # noqa: E731
    lack = [f"{role} ({run})" for role, run in (("off", a.off), ("on", a.on)) if not (run / "result.json").is_file()]
    if lack:
        say(f"FAIL no result.json for {' or '.join(lack)}: its node-dspark.sh run failed or did not run")
        return 1
    off, on = ({r["name"]: r for r in json.loads((run / "result.json").read_text())["runs"]} for run in (a.off, a.on))
    bad, ttft = [], []
    for name in sorted(off.keys() | on.keys()):
        if name not in off or name not in on:
            bad.append(f"{name} only {'on' if name in on else 'off'}")
            continue
        o, n = off[name], on[name]
        at = first_difference(o["ids"], n["ids"])
        if at is not None:
            bad.append(f"{name} ids differ at {at}")
        if o["hist"] != n["hist"]:
            bad.append(f"{name} hist {o['hist']} vs {n['hist']}")
        if o.get("ttft_ms") is not None and n.get("ttft_ms") is not None:
            ttft.append((o["ttft_ms"], n["ttft_ms"]))
        say(f"{name} ids {'identical' if at is None else f'differ at {at}'} hist {o['hist']} vs {n['hist']} TTFT "
            f"{o.get('ttft_ms')} -> {n.get('ttft_ms')} ms")
    times = (f"TTFT median {statistics.median(t for t, _ in ttft):.1f} -> {statistics.median(t for _, t in ttft):.1f} ms"
             if ttft else "TTFT n/a")
    if bad or not off:
        say(f"FAIL {'; '.join(bad) or 'no prompts'}; {times}; {a.off} vs {a.on}")
        return 1
    say(f"PASS {len(off)} prompts, ids and accept histograms identical; {times}; {a.off} vs {a.on}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

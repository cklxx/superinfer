"""PREFILL-SKIP-AB: the DSpark step graph with MPK_PREFILL_SKIP=1 (a prefill pass before the prompt's last skips the
draft and back parts, wire.prefill_skip) against MPK_PREFILL_SKIP=0, from two node-dspark.sh run directories on the
same prompts. The skip must change no decoded id and no accept count: the last prefill pass still drafts. With
--rows, a third run at MPK_PREFILL_SKIP=1 MPK_PREFILL_ROWS=8 (the target and the front at 8 rows, 8 prompt tokens a
prefill pass, a verify pass still k + 1) against --on: no decoded id and no decode pass's accept count may change
(`decode_hist`, the histogram without the prefill passes, whose count and bins follow the chunk width), its TTFT
and ITL beside (the decode passes run an 8-row plan with k + 1 rows live: the ITL is the cost).

    python scripts/prefill_skip_ab.py --off <node-dspark-* dir> --on <node-dspark-* dir> [--rows <node-dspark-* dir>]

Reads each run's result.json (dspark_launch: per prompt its decoded ids, eagle3_commit's histogram `hist`,
`decode_hist`, `ttft_ms` and `itl_ms`). Prints, per prompt,
  PREFILL-SKIP-AB: <name> ids <identical|differ at <i>> hist <off> vs <on> TTFT <off> -> <on> ms
  PREFILL-SKIP-AB: <name> rows 8 ids <...> decode hist <on> vs <rows> TTFT <on> -> <rows> ms ITL <on> -> <rows> ms
then `PREFILL-SKIP-AB: PASS|FAIL ...`, PASS when every prompt's ids and histograms are identical.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Callable
from pathlib import Path


def first_difference(a: list[int], b: list[int]) -> int | None:
    n = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    return None if n == len(a) == len(b) else n


def median(pairs: list[tuple[float, float]], what: str) -> str:
    if not pairs:
        return f"{what} n/a"
    a, b = statistics.median(x for x, _ in pairs), statistics.median(y for _, y in pairs)
    return f"{what} median {a:.1f} -> {b:.1f} ms" + (f" ({100 * (b - a) / a:+.1f}%)" if what == "ITL" and a else "")


def compare(old: dict, new: dict, hist: str, label: str, say: Callable[[str], None]) -> tuple[list[str], dict]:
    """Per prompt of `old` and `new` (name -> result row): the ids and the `hist` key compared, a line each; the
    differences, and the (old, new) pairs of each timing both have."""
    bad, times = [], {"ttft_ms": [], "itl_ms": []}
    for name in sorted(old.keys() | new.keys()):
        if name not in old or name not in new:
            bad.append(f"{label}{name} only in {'the second' if name in new else 'the first'} run")
            continue
        o, n = old[name], new[name]
        at = first_difference(o["ids"], n["ids"])
        if at is not None:
            bad.append(f"{label}{name} ids differ at {at}")
        oh, nh = o.get(hist, o["hist"]), n.get(hist, n["hist"])
        if oh != nh:
            bad.append(f"{label}{name} {hist.replace('_', ' ')} {oh} vs {nh}")
        for key, pairs in times.items():
            if o.get(key) is not None and n.get(key) is not None:
                pairs.append((o[key], n[key]))
        line = (f"{name} {label}ids {'identical' if at is None else f'differ at {at}'} {hist.replace('_', ' ')} {oh} vs "
                f"{nh} TTFT {o.get('ttft_ms')} -> {n.get('ttft_ms')} ms")
        say(line + (f" ITL {o.get('itl_ms')} -> {n.get('itl_ms')} ms" if label else ""))
    return bad, times


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--on", type=Path, required=True)
    ap.add_argument("--rows", type=Path, help="the MPK_PREFILL_SKIP=1 MPK_PREFILL_ROWS=8 run")
    a = ap.parse_args(argv)
    say = lambda what: print(f"PREFILL-SKIP-AB: {what}", flush=True)  # noqa: E731
    roles = [("off", a.off), ("on", a.on)] + ([("rows", a.rows)] if a.rows else [])
    lack = [f"{role} ({run})" for role, run in roles if not (run / "result.json").is_file()]
    if lack:
        say(f"FAIL no result.json for {' or '.join(lack)}: its node-dspark.sh run failed or did not run")
        return 1
    off, on, *rows = ({r["name"]: r for r in json.loads((run / "result.json").read_text())["runs"]} for _, run in roles)
    bad, times = compare(off, on, "hist", "", say)
    summary = median(times["ttft_ms"], "TTFT")
    if rows:
        more, wide = compare(on, rows[0], "decode_hist", "rows 8 ", say)
        bad += more
        summary += f"; rows 8: {median(wide['ttft_ms'], 'TTFT')}, {median(wide['itl_ms'], 'ITL')}"
    runs = " vs ".join(str(run) for _, run in roles)
    if bad or not off:
        say(f"FAIL {'; '.join(bad) or 'no prompts'}; {summary}; {runs}")
        return 1
    say(f"PASS {len(off)} prompts, ids and accept histograms identical; {summary}; {runs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

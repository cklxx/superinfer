"""NEXT-PREFETCH-AB: the next-layer weight prefetch (MPK_NEXT_PREFETCH=1, patch 0046) against the default, from two
node-profile.sh run directories: the kinds whose weights it prefetches, each kind's exec per task off and on.

    python scripts/prefetch_ab.py --off <node-profile-* dir> --on <node-prefetch-profile-* dir>

Reads rank 0's `kind <name> x<n>: exec per task median <us> us (p90 <us>), ...` lines from each profile.txt
(mpk_profile) and the `<off> ms off` per position of each verdict.txt (node-profile.sh's PASS line; else the wall per
iteration median of profile.txt). Prints, per kind (every kind line whose name holds the pattern),
  NEXT-PREFETCH-AB: <pattern> <kind> off <p50> us (p90 <p90>) on <p50> us (p90 <p90>)
the prefetch task's own exec (on only), the step, and last `NEXT-PREFETCH-AB: PASS|FAIL ...`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

KINDS = ("q_b_proj", "wv_group", "o_proj", "router_gate")  # the layer's weights 0046 prefetches into L2
PREFETCH = "v41_prefetch"
KIND = re.compile(r"^MPK-PROFILE rank 0: kind (.+?) x\d+: exec per task median ([0-9.]+) us \(p90 ([0-9.]+)\)")


def read(run: Path) -> tuple[dict[str, tuple[float, float]], str | None]:
    """The kind lines of rank 0 (kind -> p50, p90 us) and the step: ms per position off the profiler, else the wall
    per iteration with it."""
    text = (run / "profile.txt").read_text()
    kinds = {m[1]: (float(m[2]), float(m[3])) for m in map(KIND.match, text.splitlines()) if m}
    verdict = run / "verdict.txt"
    m = re.search(r": PASS ([0-9.]+) ms off", verdict.read_text()) if verdict.exists() else None
    if m:
        return kinds, f"{m[1]} ms per position (profiler off)"
    m = re.search(r"^MPK-PROFILE rank 0: .*wall per iteration median ([0-9.]+) ms", text, re.M)
    return kinds, m and f"{m[1]} ms per iteration (profiler on)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--on", type=Path, required=True)
    a = ap.parse_args(argv)
    say = lambda what: print(f"NEXT-PREFETCH-AB: {what}", flush=True)  # noqa: E731
    lack = [f"{role} ({run})" for role, run in (("off", a.off), ("on", a.on)) if not (run / "profile.txt").is_file()]
    if lack:  # an empty --off: the profile step left no run directory
        say(f"FAIL no profile.txt for {' or '.join(lack)}: its node-profile.sh run failed or did not run")
        return 1
    (off, off_step), (on, on_step) = read(a.off), read(a.on)
    missing = []
    for pattern in KINDS:
        names = sorted(k for k in off.keys() | on.keys() if pattern in k and PREFETCH not in k)
        if not names:
            missing.append(pattern)
        for k in names:
            o, n = off.get(k), on.get(k)
            say(f"{pattern} {k} off {f'{o[0]:.2f} us (p90 {o[1]:.2f})' if o else '-'} "
                f"on {f'{n[0]:.2f} us (p90 {n[1]:.2f})' if n else '-'}")
    tasks = [(k, v) for k, v in on.items() if k.startswith(PREFETCH)]
    for k, (p50, p90) in tasks:
        say(f"prefetch {k} on {p50:.2f} us (p90 {p90:.2f})")
    say(f"step off {off_step or '-'}, on {on_step or '-'}")
    why = [f"no kind holds {', '.join(missing)}"] if missing else []
    why += [] if tasks else [f"no {PREFETCH} task in the on profile (was MPK_NEXT_PREFETCH=1 set?)"]
    if why:
        say(f"FAIL {'; '.join(why)}; {a.off} vs {a.on}")
        return 1
    say(f"PASS {len(KINDS)} kinds and {len(tasks)} prefetch kind(s); {a.off} vs {a.on}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

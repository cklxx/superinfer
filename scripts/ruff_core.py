#!/usr/bin/env python3
"""RUFF-CORE (docs/core-standards.md C8): the core's Python style, ratcheted.

    python scripts/ruff_core.py [--base REF] [--baseline FILE]

The core's Python is every .py under superinfer/mpk/, tracked or untracked-unignored. Against the merge base of HEAD
and --base (default main; RUFF_CORE_BASE), with the working tree's changes included:
  - a new file is clean: no `ruff check` finding and `ruff format --check` passes;
  - a changed file is clean on its changed lines: no `ruff check` finding on a line the diff adds or changes, and no
    line `ruff format` would rewrite among them (the rest of the file is cleaned by its own one-file PR);
  - the core's total `ruff check` count is at most the first number in --baseline (scripts/ruff-core-baseline.txt),
    which only ever goes down.
Prints `RUFF-CORE: PASS|FAIL ...` (at most 12 file:line findings on FAIL); exit 0 only on PASS. --fix first runs
`ruff format` on the new files and `ruff format --range` on each changed hunk (lint findings stay the author's).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CORE = "superinfer/mpk/"
ROOT = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], check=True, capture_output=True, text=True).stdout.strip())
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def ruff(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "ruff", *args], cwd=ROOT, capture_output=True, text=True)


def core_files() -> list[str]:
    files = git("ls-files", "--cached", "--others", "--exclude-standard", "--", f"{CORE}*.py").split()
    return sorted({f for f in files if (ROOT / f).is_file()})


def changed_hunks(base: str, path: str) -> list[range]:
    """The working tree's lines of `path` that the diff against `base` adds or changes, one range per hunk."""
    hunks = []
    for line in git("diff", "-U0", base, "--", path).splitlines():
        m = HUNK.match(line)
        if m and m[4] != "0":
            start = int(m[3])
            hunks.append(range(start, start + (1 if m[4] is None else int(m[4]))))
    return hunks


def format_lines(path: str) -> set[int]:
    """The lines of `path` that `ruff format` would rewrite (the `-` lines of its diff; an insertion counts the line
    it goes before)."""
    out, lines, old, replacing = ruff("format", "--diff", path).stdout, set(), 0, False
    for line in out.splitlines():
        m = HUNK.match(line)
        if m:
            old, replacing = int(m[1]), False
        elif not old:  # the --- / +++ header, before the first hunk
            continue
        elif line.startswith("-"):
            lines.add(old)
            old, replacing = old + 1, True
        elif line.startswith("+"):  # the tail of a replacement belongs to the lines it replaces
            lines.add(old - 1 if replacing else old)
        else:
            old, replacing = old + 1, False
    return lines


def statement_range(tree: ast.Module, hunk: range) -> range:
    """`hunk` widened until it holds whole statements (ruff's range formatting formats whole logical lines, and a
    compound statement only with its body): each statement whose own lines (a compound statement's: its header)
    overlap the range is taken whole, until none sticks out."""
    lo, hi, grown = hunk.start, hunk.stop - 1, True
    while grown:
        grown = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.stmt):
                continue
            body = getattr(node, "body", None)
            head = max(node.lineno, body[0].lineno - 1) if isinstance(body, list) and body else node.end_lineno
            if node.lineno <= hi and head >= lo and (node.lineno < lo or node.end_lineno > hi):
                lo, hi, grown = min(lo, node.lineno), max(hi, node.end_lineno), True
    return range(lo, hi + 1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", default=os.environ.get("RUFF_CORE_BASE", "main"))
    p.add_argument("--baseline", type=Path, default=ROOT / "scripts/ruff-core-baseline.txt")
    p.add_argument("--fix", action="store_true", help="first ruff-format the new files and the changed lines")
    a = p.parse_args(argv)
    if ruff("--version").returncode:
        print(f"RUFF-CORE: FAIL no ruff in {sys.executable}")
        return 1
    files = core_files()
    base = git("merge-base", "HEAD", a.base).strip()
    known = set(git("ls-tree", "-r", "--name-only", base, "--", CORE).split())
    touched = set(git("diff", "--name-only", base, "--", CORE).split()) | (set(files) - known)
    touched = sorted(f for f in touched if f in files)
    new = [f for f in touched if f not in known]
    if a.fix:
        for f in touched:  # a changed file's hunks bottom-up, so the ones above keep their line numbers
            if f in new:
                ruff("format", f)
                continue
            for hunk in reversed(changed_hunks(base, f)):
                hunk = statement_range(ast.parse((ROOT / f).read_text()), hunk)
                ruff("format", f, f"--range={hunk.start}-{hunk.stop - 1}")
    report = ruff("check", "--output-format", "json", "--exit-zero", *files)
    findings = json.loads(report.stdout or "[]")
    baseline = int(re.search(r"\d+", a.baseline.read_text())[0])
    bad: list[str] = []
    for f in touched:
        rows = None if f in new else {n for hunk in changed_hunks(base, f) for n in hunk}  # None: every line
        for x in findings:
            if Path(x["filename"]).resolve() == (ROOT / f).resolve() and (rows is None or x["location"]["row"] in rows):
                bad.append(f"{f}:{x['location']['row']}: {x['code']} {x['message']}")
        if f in new:
            if ruff("format", "--check", f).returncode:
                bad.append(f"{f}: not ruff-formatted (a new file)")
        else:
            bad += [f"{f}:{n}: ruff format rewrites this changed line" for n in sorted(format_lines(f) & rows)]
    total = len(findings)
    what = (
        f"{total} findings in {len(files)} core files (baseline {baseline}); {len(touched) - len(new)} changed and "
        f"{len(new)} new files clean on their changed lines against {a.base} {base[:8]}"
    )
    if total > baseline:
        bad.insert(0, f"the core has {total} ruff findings, over the baseline {baseline}")
    if bad:
        more = "; ..." if len(bad) > 12 else ""
        print(
            f"RUFF-CORE: FAIL {len(bad)} problem(s): "
            + "; ".join(bad[:12])
            + more
            + (" (--fix formats them)" if any("ruff format" in b or "not ruff-formatted" in b for b in bad) else "")
        )
        return 1
    print(f"RUFF-CORE: PASS {what}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

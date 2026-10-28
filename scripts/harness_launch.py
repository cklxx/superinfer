#!/usr/bin/env python3
"""Device-free C6 gate: every harness CUDA launch is one SI_CUDA_LAUNCH statement.

Scans superinfer/mpk/**/*_harness.cu and scripts/*.cu, including untracked sources.
Comments and literals are ignored, not preprocessor branches: even dormant launch
sites must be checked. This is a source convention check, not a CUDA execution test.
Production .cuh launches and non-chevron launch APIs (e.g. cudaLaunchCooperativeKernel)
are outside this scan; those API calls must check their returned CUDA status separately.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

WRAPPER = "SI_CUDA_LAUNCH"
# Preserve offsets/newlines so diagnostics refer to the source, including multiline macros.
NON_CODE = re.compile(r'R"([^\s()\\]{0,16})\(.*?\)\1"|/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
TOKEN = re.compile(r"[A-Za-z_]\w*|<<<|>>>|[^\s]")


def code_only(source: str) -> str:
    source = re.sub(r"\\\n", " \n", source)
    return NON_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), source)


def unchecked(source: str) -> tuple[int, list[int]]:
    """Return (launch count, offending byte offsets); a wrapper must contain exactly one launch."""
    code = code_only(source)
    tokens = list(TOKEN.finditer(code))
    words = [t.group() for t in tokens]
    stack: list[int] = []
    pairs: dict[int, int] = {}
    parents: dict[int, int | None] = {}
    for i, word in enumerate(words):
        parents[i] = stack[-1] if stack else None
        if word == "(":
            stack.append(i)
        elif word == ")" and stack:
            pairs[stack.pop()] = i
    bad, count = [], 0
    for i, word in enumerate(words):
        if word != "<<<":
            continue
        count += 1
        start = parents[i]
        end = pairs.get(start) if start is not None else None
        good = start is not None and start > 0 and words[start - 1] == WRAPPER and end is not None
        if good:
            body = words[start + 1 : end]
            # No extra statements, nested launches, or a trailing unchecked call in the wrapper.
            good = body.count("<<<") == 1 and body.count(">>>") == 1 and ";" not in body
            close = words.index(">>>", i + 1, end) if good else end
            good = good and words[close + 1] == "(" and pairs.get(close + 1) == end - 1
        if not good:
            bad.append(tokens[i].start())
    return count, bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root.resolve()
    files = sorted((root / "superinfer/mpk").rglob("*_harness.cu")) + sorted((root / "scripts").glob("*.cu"))
    count = errors = 0
    for path in files:
        source = path.read_text()
        launches, bad = unchecked(source)
        count += launches
        for offset in bad:
            line = source.count("\n", 0, offset) + 1
            print(f"HARNESS-LAUNCH: FAIL {path.relative_to(root)}:{line}: launch must be one {WRAPPER}(kernel<<<...>>>(...)) statement")
        errors += len(bad)
        if launches and not re.search(r'^\s*#\s*include\s*"[^"\n]*harness_launch\.cuh"', source, re.M):
            print(f"HARNESS-LAUNCH: FAIL {path.relative_to(root)}:1: missing shared harness_launch.cuh include")
            errors += 1
        if re.search(rf"^\s*#\s*(?:define|undef)\s+{WRAPPER}\b", code_only(source), re.M):
            print(f"HARNESS-LAUNCH: FAIL {path.relative_to(root)}:1: cannot override shared {WRAPPER}")
            errors += 1
    if not count:
        print("HARNESS-LAUNCH: FAIL no CUDA launches found")
        errors += 1
    if not errors:
        print(f"HARNESS-LAUNCH: PASS {count} checked launches in {len(files)} sources (device-free)")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

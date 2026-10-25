#!/usr/bin/env python3
"""Lint docs/, scripts/, superinfer/ and tests/ against docs/vocabulary.md.

Rules (one id per line of output, `file:line rule-id: text`):

  go            the bare token `GO`; only `NO-GO` is allowed
  stub          the word `stub` for anything but `StubEngine` (the class, its module, the `--engine stub`
                value, a `"stub"` literal, or "stub engine")
  matrix        "kernel 矩阵" / "kernel matrix" on a line that names neither docs/kernels.md nor kernel rows,
                role rows, probe rows or matrix rows
  mpk-family    `mpk` used as a family name; only deepinfer/kernels.toml may do that
  model-family  a `model_family` string literal that is not a `ModelFamily` value
  count-kind    (markdown) a count of `rows`/`kernels`/`probes`/`lines`/`entries` on a line that names a
                kernel table, with no count kind (option, role, kernel row, role row, probe row, matrix row)
  count-table   (markdown) a count of a named kind in a paragraph that names no table
                (a `.toml`/`.md` file such as `deepinfer/kernels.toml`, the probe, the kernel test map)

Prints `VOCABULARY: CLEAN` and exits 0 when there is no violation; otherwise exits 1.

  check_vocabulary.py [--known REPORT] [--write-known REPORT] [PATH ...]

PATH limits the scan to those files (default: every tracked file under the four trees).
--known reads the per-(file, rule) counts between the KNOWN markers of that report and exits 0 when no
(file, rule) exceeds its known count: violations already handed to their owners do not block the gate,
a new one does, and only the lines of the groups over their count are printed. --write-known
regenerates that block from the current tree.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from superinfer.models.registry import ModelFamily  # noqa: E402

SCAN = ("docs", "scripts", "superinfer", "tests")
SUFFIXES = {".md", ".py", ".sh", ".yaml", ".yml", ".toml", ".txt", ".html"}
# The vocabulary defines the banned words, the defect list names them, this script matches them, the
# report quotes them. Same quoting set as tests/server/test_verdicts.py QUOTES_THE_BAN.
EXEMPT = {"docs/vocabulary.md", "docs/facts-fix-plan.md", "scripts/check_vocabulary.py", "docs/reports/fact-lint.md"}
FAMILIES = {f.value for f in ModelFamily}
BEGIN, END = "<!-- KNOWN:BEGIN -->", "<!-- KNOWN:END -->"

GO = re.compile(r"(?<![A-Za-z0-9_])(?<!NO-)GO(?![A-Za-z0-9_])")
STUB_OK = re.compile(
    r"StubEngine|engine[./]stub(?:\.py)?|--engine[ =]stub|engine\s*(?:=|==|:)\s*[\"'`]?stub|"
    r"case\s+\"stub\"|[\"']stub[\"']|_build_stub|\bstub\}?\.py|stub\s*引擎|stub[-_ ](?:engine|server|model|instance)s?|"
    r"stub\s*[,|/]\s*(?:deepinfer|router)|deepinfer or stub",
    re.IGNORECASE,
)
STUB = re.compile(r"(?<![A-Za-z0-9])stubs?(?![A-Za-z0-9])", re.IGNORECASE)
MATRIX = re.compile(r"kernel\s*(?:矩阵|matrix)", re.IGNORECASE)
# Naming docs/kernels.md, or quoting its title, names the matrix-row table.
MATRIX_DOC = re.compile(r"kernels\.md|\(SM90\) kernel matrix")
ROW_KINDS = re.compile(r"(?:kernel|role|probe|matrix) rows?", re.IGNORECASE)
MPK_FAMILY = re.compile(r"famil(?:y|ies)[^\n]{0,15}?\bmpk\b|\bmpk\b[`\"'\s]{0,3}(?:probe\s+)?famil|\[docs\.mpk\]",
                        re.IGNORECASE)
FAMILY_LITERAL = re.compile(r"model[_-]family[\"'`]?\s*(?:==|=|:|\s)\s*[\"'`]([A-Za-z0-9_.-]+)[\"'`]")
COUNT = re.compile(
    r"(?<![\w./×-])(?<!× )\d+ +(kernel rows?|role rows?|probe rows?|matrix rows?|options?|roles?|"
    r"rows?|kernels?|probes?|lines?|entries|entry)\b",
    re.IGNORECASE,
)
VAGUE = re.compile(r"rows?|kernels?|probes?|lines?|entries|entry", re.IGNORECASE)
TABLES = re.compile(r"[\w/.-]+\.(?:toml|md)\b|\btoml\b|\bprobe\b|kernel test map", re.IGNORECASE)


def files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "--", *SCAN], cwd=ROOT, check=True, capture_output=True, text=True)
    return sorted(p for p in out.stdout.splitlines()
                  if Path(p).suffix in SUFFIXES and "/fixtures/" not in p and p not in EXEMPT)


def paragraphs(lines: list[str]) -> list[str]:
    """The paragraph (run of non-blank lines) each line belongs to."""
    result, start = [""] * len(lines), 0
    for i in range(len(lines) + 1):
        if i == len(lines) or not lines[i].strip():
            block = "\n".join(lines[start:i])
            for j in range(start, i):
                result[j] = block
            start = i + 1
    return result


def check_line(path: str, line: str, paragraph: str) -> list[str]:
    found = []
    if GO.search(line):
        found.append("go")
    if STUB.search(STUB_OK.sub(" ", line)):
        found.append("stub")
    if MATRIX.search(line) and not ROW_KINDS.search(line) and not MATRIX_DOC.search(line):
        found.append("matrix")
    if path != "deepinfer/kernels.toml" and MPK_FAMILY.search(line):
        found.append("mpk-family")
    if any(v not in FAMILIES and v != "mpk" for v in FAMILY_LITERAL.findall(line)):
        found.append("model-family")
    if path.endswith(".md"):
        for kind in COUNT.findall(line):
            if VAGUE.fullmatch(kind):
                if TABLES.search(line) and "count-kind" not in found:
                    found.append("count-kind")
            elif not TABLES.search(paragraph) and "count-table" not in found:
                found.append("count-table")
    return found


def violations(paths: list[str]) -> list[tuple[str, int, str, str]]:
    result = []
    for path in paths:
        lines = (ROOT / path).read_text(errors="replace").splitlines()
        for number, (line, paragraph) in enumerate(zip(lines, paragraphs(lines)), 1):
            for rule in check_line(path, line, paragraph):
                result.append((path, number, rule, line.strip()))
    return result


def read_known(report: Path) -> Counter:
    text = report.read_text()
    block = text[text.index(BEGIN) + len(BEGIN):text.index(END)]
    known = Counter()
    for line in block.splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[2].isdigit():
            known[(cells[0], cells[1])] = int(cells[2])
    return known


def write_known(report: Path, found: list[tuple[str, int, str, str]]) -> None:
    counts = Counter((path, rule) for path, _, rule, _ in found)
    rows = ["", "| file | rule | count |", "|---|---|---|"]
    rows += [f"| `{f}` | `{r}` | {n} |" for (f, r), n in sorted(counts.items())]
    rows += [f"| total | | **{len(found)}** |", "", "```text"]
    rows += [f"{path}:{number} {rule}: {text[:160]}" for path, number, rule, text in found]
    rows += ["```", ""]
    text = report.read_text()
    head, tail = text[:text.index(BEGIN) + len(BEGIN)], text[text.index(END):]
    report.write_text(head + "\n".join(rows) + tail)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--known", type=Path)
    parser.add_argument("--write-known", type=Path)
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()
    found = violations(args.paths or files())
    counts = Counter((path, rule) for path, _, rule, _ in found)
    known = read_known(args.known) if args.known else Counter()
    new = {key: n - known[key] for key, n in counts.items() if n > known[key]}
    for path, number, rule, text in found:
        if not args.known or (path, rule) in new:
            print(f"{path}:{number} {rule}: {text[:160]}")
    if args.write_known:
        write_known(args.write_known, found)
    if not found:
        print("VOCABULARY: CLEAN")
        return 0
    by_rule = Counter(rule for _, _, rule, _ in found)
    print(f"VOCABULARY: {len(found)} violations ({', '.join(f'{r} {n}' for r, n in sorted(by_rule.items()))})")
    if not args.known:
        return 1
    for (path, rule), extra in sorted(new.items()):
        print(f"NEW: {path} {rule} +{extra}")
    for (path, rule), n in sorted(known.items()):
        if counts[(path, rule)] < n:
            print(f"FIXED: {path} {rule} {n} -> {counts[(path, rule)]} (regenerate with --write-known)")
    print(f"VOCABULARY: {sum(new.values())} new beyond {args.known}")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())

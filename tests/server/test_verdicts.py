"""The three verdict words of docs/vocabulary.md: one `RENTAL:` line in the repo, no bare go-verdict anywhere.

`LOCAL-CHECK` is scripts/boot-check.sh's result (tests/server/test_boot_check.py), `SERVICE-GATE` is
the six criteria of docs/readiness-to-boot.md, and `RENTAL` is that file's last line, nowhere else.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
READINESS = ROOT / "docs" / "readiness-to-boot.md"
SCANNED = ("docs", "scripts", "superinfer", "tests")
SUFFIXES = {".md", ".py", ".sh", ".yaml", ".yml", ".toml", ".txt", ".html"}
# The vocabulary, the defect list, the briefs that assign it, the lint and its report (which quotes every
# violation it hands over) quote the banned forms on purpose. Same set as scripts/check_vocabulary.py EXEMPT.
QUOTES_THE_BAN = {ROOT / "docs" / "vocabulary.md", ROOT / "docs" / "facts-fix-plan.md",
                  ROOT / "docs" / "reports" / "fact-lint.md", ROOT / "scripts" / "check_vocabulary.py",
                  *(ROOT / "docs").glob("brief-fact-fix-*.md")}
BARE = re.compile(r"(?<![\w-])G" r"O(?![\w-])")  # split so this file does not match itself
RENTAL = re.compile(r"^RENTAL: (NO-GO|G" r"O) — \S.*$")


def text_files() -> list[Path]:
    # Tracked files only: untracked scratch notes in a checkout are not the repo.
    out = subprocess.run(["git", "ls-files", "--", "*.md", *SCANNED], cwd=ROOT, check=True, capture_output=True, text=True)
    files = {ROOT / name for name in out.stdout.splitlines()}
    return sorted(path for path in files
                  if path.suffix in SUFFIXES and path.is_file() and (path.parent == ROOT or path.parts[len(ROOT.parts)] in SCANNED))


def rental_lines() -> list[tuple[Path, int, str]]:
    return [(path, number, line) for path in text_files()
            for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1)
            if line.startswith("RENTAL:")]


def test_the_only_rental_line_is_the_last_line_of_readiness():
    lines = rental_lines()
    assert [(path, number) for path, number, _ in lines] == [
        (READINESS, len(READINESS.read_text().splitlines()))], lines
    assert RENTAL.match(lines[0][2]), lines[0][2]


def test_service_gate_counts_the_passing_criteria():
    text = READINESS.read_text()
    results = re.findall(r"^\| ([1-6]) \| [^|]+ \| [^|]+ \| (.+) \|$", text, re.M)
    assert [number for number, _ in results] == list("123456")
    passed = sum(result.startswith("**PASS**") for _, result in results)
    gates = re.findall(r"^SERVICE-GATE: (\d+)/6$", text, re.M)
    assert gates == [str(passed)], "readiness-to-boot.md must carry one `SERVICE-GATE: n/6` line after its table"
    rental = text.splitlines()[-1]
    assert re.findall(r"SERVICE-GATE: (\d+)/6", rental) in ([], [str(passed)]), rental
    if not rental.startswith("RENTAL: NO-GO"):
        assert passed == 6, "the rental cannot be approved below SERVICE-GATE: 6/6"


def test_no_file_emits_a_bare_go():
    authoritative = READINESS.read_text().splitlines()[-1]
    found = []
    for path in text_files():
        if path in QUOTES_THE_BAN:
            continue
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if BARE.search(line) and not (path == READINESS and line == authoritative):
                found.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:120]}")
    assert found == [], "\n".join(found)

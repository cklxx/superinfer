"""Render the marked kernel tables from deepinfer/kernels.toml."""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

from superinfer.kernels.table import docs_sections, probe_rows

_COLUMNS = ("key", "source", "computes", "status", "fallback")
_DEFAULT_PATH = Path(__file__).resolve().parents[2] / "docs" / "kernels.md"


def render(markdown: str) -> str:
    rows = probe_rows()
    for family, titles in docs_sections().items():
        lines = [
            "| " + " | ".join(titles[column] for column in _COLUMNS) + " |",
            "|" + "---|" * len(_COLUMNS),
        ]
        for row in rows:
            if row.family == family:
                cells = [f"`{row.key}`", row.source, row.computes, row.status, row.fallback]
                lines.append("| " + " | ".join(cells) + " |")
        opening = f"<!-- kernels:{family} -->"
        closing = f"<!-- /kernels:{family} -->"
        pattern = re.compile(rf"^{re.escape(opening)}\n.*?^{re.escape(closing)}$", re.M | re.S)
        replacement = opening + "\n\n" + "\n".join(lines) + "\n\n" + closing
        markdown, count = pattern.subn(lambda match: replacement, markdown)
        if count != 1:
            raise ValueError(f"Expected one marked kernel table for {family}, found {count}")
    return markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="diff stale tables and exit 1")
    parser.add_argument("path", nargs="?", type=Path, default=_DEFAULT_PATH)
    args = parser.parse_args()
    original = args.path.read_text()
    rendered = render(original)
    if args.check:
        if original != rendered:
            sys.stdout.writelines(difflib.unified_diff(
                original.splitlines(keepends=True), rendered.splitlines(keepends=True),
                fromfile=str(args.path), tofile=f"{args.path} (rendered)",
            ))
            raise SystemExit(1)
    else:
        args.path.write_text(rendered)


if __name__ == "__main__":
    main()

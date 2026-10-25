#!/usr/bin/env python3
"""Check docs/kernel-test-map.md against deepinfer/kernels.toml and the kernel tests.

Fails (exit 1) when:
  (a) a test function name is defined twice under tests/server/kernels/ (two files, or twice in one file);
  (b) a `covered` row's test function does not exist, a `gap:` row's does, a row's function exists while
      the row is still `pending` and its owner is not the `--worker` being checked, or (with --final) a
      row is still `pending`;
  (c) a test in a bucket file lacks `@pytest.mark.kernel_role(family, role, kernel)`, or its triple is not
      the row that names this file and function, or that row's owner is not the file's bucket;
  (d) a test file, or a test function in one, under tests/server/kernels/numerics/ is not in the map;
  and when the role rows differ from the toml's distinct (family, role, kernel) options.

  check_test_uniqueness.py [--final] [--worker OPT-X]

--worker treats that owner's `pending` rows whose test exists as covered, so a worker can check its
branch before the lead updates the map.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "docs" / "kernel-test-map.md"
TOML = ROOT / "deepinfer" / "kernels.toml"
KERNEL_TESTS = ROOT / "tests" / "server" / "kernels"
NUMERICS = KERNEL_TESTS / "numerics"


def cells(line: str) -> list[str]:
    return [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]


def tables(text: str) -> dict[str, list[list[str]]]:
    """Rows of each markdown table, keyed by the heading above it."""
    found: dict[str, list[list[str]]] = {}
    heading, header_seen = "", False
    for line in text.splitlines():
        if line.startswith("#"):
            heading, header_seen = line.lstrip("#").strip(), False
        elif line.startswith("|"):
            if not header_seen:
                header_seen = True
                found[heading] = []
            elif not set(line) <= set("|-: "):
                found[heading].append(cells(line))
        else:
            header_seen = False
    return found


def toml_options() -> set[tuple[str, str, str]]:
    data = tomllib.loads(TOML.read_text())
    return {(family, role, option["kernel"])
            for family, body in data["families"].items()
            for role, spec in body.get("roles", {}).items()
            for option in spec.get("options", [])}


def kernel_role(decorators: list[ast.expr]) -> tuple[str, ...] | None:
    for node in decorators:
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "kernel_role"):
            return tuple(arg.value if isinstance(arg, ast.Constant) else ast.unparse(arg) for arg in node.args)
    return None


def test_functions(path: Path) -> list[tuple[str, tuple[str, ...] | None]]:
    """(name, kernel_role triple) of every test function: module level and in Test* classes."""
    tree = ast.parse(path.read_text(), str(path))
    found = []
    for node in tree.body:
        bodies = [node] if not isinstance(node, ast.ClassDef) else (node.body if node.name.startswith("Test") else [])
        for item in bodies:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                found.append((item.name, kernel_role(item.decorator_list)))
    return found


def check(final: bool, worker: str | None) -> tuple[list[str], list[str], dict[str, int]]:
    errors: list[str] = []
    notes: list[str] = []
    sections = tables(MAP.read_text())
    globs = {row[0]: row[1] for row in sections.get("Buckets", []) if row[1] != "none"}
    rows = sections.get("Role rows", [])
    extras = sections.get("Other test functions in `numerics/`", [])

    # The rows are the toml's options, each once.
    keys = [(r[0], r[1], r[2]) for r in rows]
    for key in sorted({k for k in keys if keys.count(k) > 1}):
        errors.append(f"map: option listed twice: {'/'.join(key)}")
    for key in sorted(toml_options() - set(keys)):
        errors.append(f"(b) map: kernels.toml option has no row: {'/'.join(key)}")
    for key in sorted(set(keys) - toml_options()):
        errors.append(f"map: row is not a kernels.toml option: {'/'.join(key)}")

    # Every test function under tests/server/kernels, by name.
    defined: dict[str, list[str]] = defaultdict(list)
    functions: dict[str, dict[str, tuple[str, ...] | None]] = {}
    for path in sorted(KERNEL_TESTS.rglob("test_*.py")):
        rel = path.relative_to(ROOT).as_posix()
        found = test_functions(path)
        functions[rel] = dict(found)
        for name, _ in found:
            defined[name].append(rel)
    for name, paths in sorted(defined.items()):
        if len(paths) > 1:
            errors.append(f"(a) duplicate test function {name}: {', '.join(paths)}")

    def bucket_of(rel: str) -> str | None:
        name = Path(rel).name
        owners = [owner for owner, glob in globs.items() if owner != "legacy" and fnmatch.fnmatch(name, glob)]
        return owners[0] if rel.startswith(NUMERICS.relative_to(ROOT).as_posix() + "/") and owners else None

    # (b) row status against the tree; rows name files of their own bucket.
    by_test: dict[tuple[str, str], list[tuple[str, str, str, str]]] = defaultdict(list)
    counts = {"rows": len(rows), "covered": 0, "pending": 0, "gap": 0}
    for family, role, kernel, rel, name, owner, status in rows:
        key = f"{family}/{role}/{kernel}"
        by_test[(rel, name)].append((family, role, kernel, owner))
        if owner not in globs:
            errors.append(f"map: {key}: unknown owner {owner!r}")
        elif owner != "legacy" and bucket_of(rel) != owner:
            errors.append(f"map: {key}: {rel} is outside {owner}'s glob {globs[owner]}")
        exists = name in functions.get(rel, {})
        if status == "covered":
            counts["covered"] += 1
            if not exists:
                errors.append(f"(b) {key}: covered by {rel}::{name}, which does not exist")
        elif status == "pending":
            if exists and owner == worker:
                counts["covered"] += 1
                notes.append(f"{key}: {rel}::{name} exists ({owner}); the lead marks it covered at merge")
            elif exists:
                counts["pending"] += 1
                errors.append(f"(b) {key}: {rel}::{name} exists but the row is still pending; mark it covered")
            else:
                counts["pending"] += 1
                (errors if final else notes).append(f"(b) {key}: pending, no test yet ({owner})")
        elif status.startswith("gap:") and status[4:].strip():
            counts["gap"] += 1
            if exists:
                errors.append(f"(b) {key}: marked {status!r} but {rel}::{name} exists")
        else:
            errors.append(f"map: {key}: status must be covered, pending or 'gap: <reason>', not {status!r}")
    for (rel, name), owners in by_test.items():
        if len(owners) > 1 and any(o[3] != "legacy" for o in owners):
            errors.append(f"map: {rel}::{name} is the test of {len(owners)} rows; a worker test covers exactly one")

    # (c) and (d): every numerics test file and function is in the map; bucket tests name their row.
    listed = {rel for rel, _ in by_test} | {row[0] for row in extras}
    extra_names = {(row[0], row[1]) for row in extras}
    for rel, found in sorted(functions.items()):
        if not rel.startswith(NUMERICS.relative_to(ROOT).as_posix() + "/"):
            continue
        if rel not in listed:
            errors.append(f"(d) {rel} is not listed in {MAP.relative_to(ROOT)}")
            continue
        bucket = bucket_of(rel)
        for name, triple in found.items():
            if (rel, name) not in by_test and (rel, name) not in extra_names:
                errors.append(f"(d) {rel}::{name} is not listed in {MAP.relative_to(ROOT)}")
            if bucket is None:
                continue
            if triple is None:
                errors.append(f"(c) {rel}::{name} has no @pytest.mark.kernel_role(family, role, kernel)")
            elif (*triple, bucket) not in by_test.get((rel, name), []):
                errors.append(f"(c) {rel}::{name} claims {'/'.join(triple)}, which is not the {bucket} row "
                              f"naming this test")
    for (rel, name) in extra_names:
        if name not in functions.get(rel, {}):
            errors.append(f"(d) map lists {rel}::{name}, which does not exist")
    counts["test_functions"] = sum(len(f) for r, f in functions.items() if r.startswith(NUMERICS.relative_to(ROOT).as_posix()))
    return errors, notes, counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--final", action="store_true", help="refuse pending rows")
    parser.add_argument("--worker", help="treat this owner's pending rows whose test exists as covered")
    parser.add_argument("-v", "--verbose", action="store_true", help="print notes (pending rows)")
    args = parser.parse_args(argv)
    errors, notes, counts = check(args.final, args.worker)
    if args.verbose:
        for note in notes:
            print(f"note: {note}")
    for error in errors:
        print(f"FAIL: {error}")
    summary = (f"kernel test map: {counts['rows']} option rows, {counts['covered']} covered, {counts['pending']} pending, "
               f"{counts['gap']} gap; {counts['test_functions']} numerics test functions; {len(errors)} errors")
    print(summary)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

"""Every unfilled body names its owning group, so `grep NotImplementedError` is the work list."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PACKAGE = Path(__file__).parents[2] / "superinfer"
TAG = re.compile(r"^group [A-G]$")


def _raises():
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Raise) and node.exc is not None:
                exc = node.exc
                name = exc.func if isinstance(exc, ast.Call) else exc
                if isinstance(name, ast.Name) and name.id == "NotImplementedError":
                    yield path.relative_to(PACKAGE.parent), node.lineno, exc


def test_every_not_implemented_has_group_tag():
    bad = []
    count = 0
    for path, line, exc in _raises():
        count += 1
        args = exc.args if isinstance(exc, ast.Call) else []
        if not (len(args) == 1 and isinstance(args[0], ast.Constant) and TAG.match(str(args[0].value))):
            bad.append(f"{path}:{line}")
    # every stub was filled by the groups, so count is 0 here; the rule that matters
    # is that no untagged NotImplementedError may exist.
    assert bad == []

"""The engine stays swappable: only the adapter may import deepinfer, and nothing imports it (or
torch, or mirage) at module level, so the HTTP process starts without a GPU stack."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).parents[2] / "superinfer"
ADAPTER = PACKAGE / "engine" / "deepinfer_adapter.py"
HEAVY = ("deepinfer", "torch", "mirage")


def _imports(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield node, [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node, [node.module]


def test_only_adapter_imports_deepinfer():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path == ADAPTER:
            continue
        for node, names in _imports(ast.parse(path.read_text())):
            if any(n.split(".")[0] == "deepinfer" for n in names):
                offenders.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert offenders == []


def test_no_module_level_heavy_imports():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in tree.body:  # top-level statements only; imports inside functions are allowed
            for _, names in _imports(node):
                if any(n.split(".")[0] in HEAVY for n in names):
                    offenders.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert offenders == []


def test_server_import_pulls_no_heavy_modules():
    code = "import sys, superinfer.server.__main__, superinfer.engine.deepinfer_adapter, superinfer.engine.mpk; " \
           f"print(sorted(m for m in sys.modules if m.split('.')[0] in {HEAVY!r}))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"

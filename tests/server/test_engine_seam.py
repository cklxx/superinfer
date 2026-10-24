"""The engine stays swappable: only the adapter, worker ports and offline bench may import deepinfer; nothing imports it (or
torch, or mirage) at module level, so the HTTP process starts without a GPU stack."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).parents[2] / "superinfer"
ADAPTER = PACKAGE / "engine" / "deepinfer_adapter.py"
PORTS = PACKAGE / "models" / "ports"  # Owner D-2; docs/CHANGE-REQUESTS.md, group E.
BENCH = PACKAGE / "bench"  # Offline H200 harness, never imported by the server; CR-BENCH-1.
HEAVY = ("deepinfer", "torch", "mirage")


def _imports(tree: ast.AST, *, descend_functions: bool = True):
    pending = [tree]
    while pending:
        node = pending.pop()
        if not descend_functions and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Import):
            yield node, [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node, [node.module]
        pending.extend(ast.iter_child_nodes(node))


def test_only_adapter_worker_ports_and_bench_import_deepinfer():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path == ADAPTER or path.is_relative_to(PORTS) or path.is_relative_to(BENCH):
            continue
        for node, names in _imports(ast.parse(path.read_text())):
            if any(n.split(".")[0] == "deepinfer" for n in names):
                offenders.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert offenders == []


def test_no_module_level_heavy_imports():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text())
        # Module/class/conditional bodies execute on import. Function bodies do not.
        for node, names in _imports(tree, descend_functions=False):
            if any(n.split(".")[0] in HEAVY for n in names):
                offenders.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert offenders == []


def test_server_import_pulls_no_heavy_modules():
    code = "import sys, superinfer.server.__main__, superinfer.engine.deepinfer_adapter, superinfer.engine.mpk; " \
           f"print(sorted(m for m in sys.modules if m.split('.')[0] in {HEAVY!r}))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_server_does_not_import_worker_ports():
    code = ("import sys, superinfer.server.__main__, superinfer.engine.deepinfer_adapter; "
            "print(sorted(m for m in sys.modules if m.startswith('superinfer.models.ports')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"

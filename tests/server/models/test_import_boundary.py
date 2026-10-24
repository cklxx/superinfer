from __future__ import annotations

import ast
import subprocess
import sys

import pytest

from tests.server.test_engine_seam import _imports


@pytest.mark.parametrize("source,expected", [
    ("import torch", ["torch"]),
    ("if True:\n import torch", ["torch"]),
    ("class A:\n import torch", ["torch"]),
    ("def worker():\n import torch", []),
    ("async def worker():\n import torch", []),
    ("class A:\n def worker(self):\n  import torch", []),
])
def test_import_guard_distinguishes_module_execution_from_lazy_functions(source, expected):
    assert [name for _, names in _imports(ast.parse(source), descend_functions=False) for name in names] == expected


def test_cpu_plan_imports_do_not_pull_in_gpu_stack():
    code = ("import sys; from superinfer.models.ports import glm53, kimi_k3, h200, worker; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'deepinfer', 'mirage')))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"

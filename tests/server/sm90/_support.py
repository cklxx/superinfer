"""Execute production definitions with CPU dependency doubles for CUDA libraries."""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def definitions(monkeypatch, path, names, **namespace):
    tree = ast.parse((ROOT / path).read_text())
    nodes = []
    for node in tree.body:
        label = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            label = node.targets[0].id
        if label in names:
            nodes.append(node)
    assert len(nodes) == len(names), (path, names)
    module = types.ModuleType("sm90_cpu_" + Path(path).stem)
    module.__dict__.update(namespace)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), path, "exec"), module.__dict__)
    return module


def native_module(monkeypatch, name, profile):
    import deepinfer
    from deepinfer.platform import PlatformGPU

    platform = PlatformGPU()
    platform.precision_profile = profile
    monkeypatch.setitem(deepinfer.__dict__, "PLATFORM", platform)
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "PLATFORM", platform)
    return module

"""Shared fixtures for tests."""

from __future__ import annotations

import ast
import os
from collections.abc import Generator
from pathlib import Path

import pytest


_TEST_DEFINITIONS = pytest.StashKey[dict[str, tuple[Path, int]]]()


def pytest_collectstart(collector):
    """Reject shadowed definitions and test names duplicated across files."""
    if not isinstance(collector, pytest.Module):
        return
    module_path = collector.path
    try:
        module = ast.parse(module_path.read_bytes(), filename=str(module_path))
    except SyntaxError:
        return  # Let pytest report malformed Python through its normal collector.
    scopes = [("<module>", module.body)]
    duplicates = []
    definitions = collector.config.stash.setdefault(_TEST_DEFINITIONS, {})
    for scope, body in scopes:
        classes = {}
        for node in body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                scopes.append((f"{scope}.{node.name}", node.body))
                if node.name in classes:
                    duplicates.append(f"{module_path}: {scope}.{node.name}: lines {classes[node.name]} and {node.lineno}")
                classes[node.name] = node.lineno
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                location = (module_path, node.lineno)
                previous = definitions.setdefault(node.name, location)
                if previous != location:
                    duplicates.append(f"{node.name}: {previous[0]}:{previous[1]} and {module_path}:{node.lineno}")
    if duplicates:
        raise pytest.UsageError("duplicate test names:\n" + "\n".join(duplicates))


@pytest.fixture(autouse=True)
def _clean_env() -> Generator[None]:
    """Snapshot os.environ before each test and restore it afterwards.

    This prevents environment variables changed during one test from leaking
    into subsequent tests in the same pytest process.
    """
    saved = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(saved)

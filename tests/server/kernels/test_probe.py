from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

probe_module = importlib.import_module("superinfer.kernels.probe")


def test_matrix_parity(monkeypatch):
    monkeypatch.setattr(probe_module, "_device_capability", lambda: (None, "test: no device"))
    family = None
    expected = []
    for line in (Path(__file__).parents[3] / "docs/kernels.md").read_text().splitlines():
        if line.startswith("## MPK engine"):
            family = "mpk"
        elif line.startswith("## "):
            match = re.search(r"\(`([^`]+)`\)", line)
            family = match[1] if match else None
        if line.startswith("| `"):
            assert family is not None
            expected.append((family, line.split("`")[1]))
    rows = probe_module.probe()
    actual = [(row.model_family, row.kernel) for row in rows]
    assert actual == expected
    assert len(actual) == len(set(actual)) == 56
    assert all(row.status == "no_device" and row.device_capability is None for row in rows)


def test_no_device_does_not_import_kernel_packages(monkeypatch):
    def import_module(name):
        assert name == "torch"
        raise ModuleNotFoundError("no CPU torch installed")

    monkeypatch.setattr(probe_module.importlib, "import_module", import_module)
    assert all(row.status == "no_device" for row in probe_module.probe())


@pytest.mark.parametrize("cuda", [
    SimpleNamespace(is_available=lambda: False),
    SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: (9, 0)),
])
def test_device_detection(monkeypatch, cuda):
    monkeypatch.setattr(probe_module.importlib, "import_module", lambda name: SimpleNamespace(cuda=cuda))
    capability, _ = probe_module._device_capability()
    assert capability == ((9, 0) if cuda.is_available() else None)


@pytest.mark.parametrize("architectures,status", [((90,), "ok"), ((100,), "unsupported_arch"), ((), "unsupported_arch")])
def test_architecture_status(monkeypatch, architectures, status):
    monkeypatch.setattr(probe_module, "_device_capability", lambda: ((9, 0), ""))
    monkeypatch.setattr(probe_module, "_KERNELS", (probe_module._Kernel("test", "entry", "pkg", "entry", architectures),))
    monkeypatch.setattr(probe_module.importlib, "import_module", lambda name: SimpleNamespace(entry=object()))
    row, = probe_module.probe()
    assert row.status == status
    assert row.device_capability == (9, 0)


@pytest.mark.parametrize("failure", [ModuleNotFoundError("missing"), OSError("extension ABI"), RuntimeError("build failed")])
def test_broken_package_is_one_not_built_row(monkeypatch, failure):
    monkeypatch.setattr(probe_module, "_device_capability", lambda: ((9, 0), ""))
    monkeypatch.setattr(probe_module, "_KERNELS", (
        probe_module._Kernel("test", "broken", "broken", "entry"),
        probe_module._Kernel("test", "good", "good", "entry"),
    ))

    def import_module(name):
        if name == "broken":
            raise failure
        return SimpleNamespace(entry=object())

    monkeypatch.setattr(probe_module.importlib, "import_module", import_module)
    rows = probe_module.probe()
    assert [row.status for row in rows] == ["not_built", "ok"]
    assert str(failure) in rows[0].detail


def test_missing_symbol_is_not_built(monkeypatch):
    monkeypatch.setattr(probe_module, "_device_capability", lambda: ((9, 0), ""))
    monkeypatch.setattr(probe_module, "_KERNELS", (probe_module._Kernel("test", "entry", "pkg", "entry"),))
    monkeypatch.setattr(probe_module.importlib, "import_module", lambda name: SimpleNamespace())
    assert probe_module.probe()[0].status == "not_built"


def test_json_lines_without_torch():
    # Force a deterministic CPU-only subprocess even on a developer's GPU machine.
    code = """
import sys
sys.modules['torch'] = None
from superinfer.kernels.probe import main
main()
"""
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, check=True)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(rows) == 56
    assert all(row["status"] == "no_device" and row["device_capability"] is None for row in rows)
    assert result.stderr == ""

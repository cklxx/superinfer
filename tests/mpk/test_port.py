"""CR-MPKRT-2: the wall around device runtimes, as black-box checks on the tree and the port.

(a) no `mirage` (any case) in superinfer/**/*.py outside superinfer/mpk/adapters/; port.py imports no adapter and
    names none; (b) every adapter package's binder and runtime class satisfy the port; (c) a copy of the tree without
    superinfer/mpk/adapters/mirage/ imports the port and passes every `portable` test.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from superinfer.mpk import port

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "superinfer"
ADAPTERS = PACKAGE / "mpk" / "adapters"
PORT = PACKAGE / "mpk" / "port.py"


def _adapter_dirs() -> list[Path]:
    return sorted(p for p in ADAPTERS.iterdir() if (p / "__init__.py").is_file())


@pytest.mark.portable
def test_no_mirage_outside_the_adapters_and_port_imports_no_adapter():
    hits = [f"{path.relative_to(ROOT)}:{n}" for path in sorted(PACKAGE.rglob("*.py"))
            if ADAPTERS not in path.parents
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if re.search("mirage", line, re.IGNORECASE)]
    assert hits == [], hits

    tree = ast.parse(PORT.read_text(encoding="utf-8"))
    imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert not [m for m in imported if m.startswith(port.ADAPTERS_PACKAGE) or "adapters" in m.split(".")], imported
    assert all(node.level == 0 for node in ast.walk(tree) if isinstance(node, ast.ImportFrom))
    source = PORT.read_text(encoding="utf-8")
    named = [p.name for p in _adapter_dirs() if re.search(rf"\b{re.escape(p.name)}\b", source, re.IGNORECASE)]
    assert named == [], f"port.py names adapters {named}"


def test_every_adapter_package_satisfies_the_port():
    dirs = _adapter_dirs()
    assert [d.name for d in dirs] == sorted(n.rsplit(".", 1)[1] for n in port.adapter_modules())
    assert (ADAPTERS / "mirage") in dirs, "the mirage adapter is in this tree"
    binders = port.adapters()
    assert sorted(binders) == sorted(d.name for d in dirs), "every adapter package exposes BINDER, named as its dir"
    for name, binder in binders.items():
        assert isinstance(binder, port.RuntimeBinder), name
        assert port.conformance_errors(type(binder), port.RuntimeBinder) == [], name
        assert isinstance(binder.accelerators, tuple) and isinstance(binder.priority, int), name
        runtime = binder.runtime_class
        assert port.conformance_errors(runtime) == [], (name, port.conformance_errors(runtime))
        assert all(callable(getattr(runtime, m, None)) for m in
                   ("load_weight", "prefill", "decode", "free", "close", "run_decode", "metrics")), name
        why = binder.unavailable()
        assert why is None or (isinstance(why, str) and "\n" not in why), (name, why)


def test_a_forced_adapter_that_cannot_run_raises(monkeypatch):
    with pytest.raises(ValueError, match="no adapter named"):
        port.select("no-such-adapter")
    for name, binder in port.adapters().items():
        if binder.unavailable() is not None:  # forced, unavailable: one line, never a fallback
            with pytest.raises(RuntimeError, match="forced but unavailable"):
                port.select(name)


def _portable_copy(dest: Path) -> None:
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "runs")
    shutil.copytree(PACKAGE, dest / "superinfer", ignore=skip)
    shutil.rmtree(dest / "superinfer" / "mpk" / "adapters" / "mirage")
    for name in ("tests", "lab", "scripts", "docs"):
        shutil.copytree(ROOT / name, dest / name, ignore=skip)
    for name in ("pyproject.toml", ".gitignore"):
        shutil.copy2(ROOT / name, dest / name)
    (dest / "deepinfer").symlink_to(ROOT / "deepinfer", target_is_directory=True)  # a sibling engine, not an adapter
    # lab/ stamps every run with the commit: the copy is its own repository, one commit without the adapter
    git = ["git", "-c", "user.name=portable", "-c", "user.email=portable@localhost", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "tree without superinfer/mpk/adapters/mirage"]):
        subprocess.run([*git, *args], cwd=dest, check=True, capture_output=True, timeout=120)


def test_the_tree_without_the_mirage_adapter_imports_the_port_and_passes_the_portable_tests(tmp_path):
    copy = tmp_path / "tree"
    _portable_copy(copy)
    assert not (copy / "superinfer/mpk/adapters/mirage").exists()
    env = {**os.environ, "PYTHONPATH": str(copy), "SUPERINFER_RUN_GPU": "0"}
    env.pop(port.RUNTIME_ENV, None)
    probe = ("import superinfer, superinfer.mpk.port as port, superinfer.engine.mpk, superinfer.server.launch; "
             "from pathlib import Path; "
             f"assert Path(superinfer.__file__).resolve().parent == Path({str(copy / 'superinfer')!r}).resolve(); "
             "assert port.adapter_names() == tuple(m.rsplit('.', 1)[1] for m in port.adapter_modules()); "
             "assert 'mirage' not in port.adapter_names(); print('PORT', port.adapter_names())")
    done = subprocess.run([sys.executable, "-c", probe], cwd=copy, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    # only modules that carry the marker are collected: the rest may import the deleted adapter, which is the point
    marked = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").rglob("test_*.py")
                    if "pytest.mark.portable" in p.read_text(encoding="utf-8"))
    assert len(marked) >= 8, marked
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-m", "portable", "-p", "no:cacheprovider", *marked],
                          cwd=copy, env=env, capture_output=True, text=True, timeout=600)
    tail = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else done.stderr
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    passed = re.search(r"(\d+) passed", tail)
    assert passed and int(passed.group(1)) >= 20 and not re.search(r"failed|error|skipped", tail), tail


class _StubBinder:
    """A binder that never binds: what I-8 selection sees of an adapter."""

    priority = 0
    runtime_class = object

    def __init__(self, name: str, accelerators: tuple[str, ...], why: str | None) -> None:
        self.name, self.accelerators, self.why = name, accelerators, why

    def unavailable(self, **_):
        return self.why

    def bind(self, plan, **_):
        raise AssertionError("selection must not bind")

    def family_backend(self, model_family):
        return None


@pytest.mark.portable
def test_automatic_selection_never_crosses_device_kinds(monkeypatch):
    """I-8 (docs/mpk-v41-run.md §10): CUDA visible -> only adapters serving cuda; no CUDA -> only accelerator-less."""
    import types

    cuda = {"visible": True}
    monkeypatch.setitem(sys.modules, "torch",
                        types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda["visible"])))
    host = _StubBinder("host", (), None)
    device = _StubBinder("device", ("cuda",), "no native core")
    monkeypatch.setattr(port, "adapters", lambda: {"device": device, "host": host})
    monkeypatch.delenv(port.RUNTIME_ENV, raising=False)

    # a CUDA node whose cuda adapter cannot run: refused with its reason, never the accelerator-less adapter
    with pytest.raises(RuntimeError, match="device: no native core"):
        port.select()
    device.why = None
    assert port.select() is device
    assert port.select("host") is host  # forced by name, it still binds

    # a CPU-only node: the accelerator-less adapter, even when a cuda adapter claims it can run
    cuda["visible"] = False
    assert port.select() is host
    host.why = "torch is not installed"
    with pytest.raises(RuntimeError, match="host: torch is not installed"):
        port.select()
    with pytest.raises(RuntimeError, match="forced but unavailable"):
        port.select("host")  # forced: no fallback to the device adapter

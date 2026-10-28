"""superinfer.mpk.flags, the gate's C2 check (docs/core-standards.md): PASS on this tree, and on a stand-in tree a new
switch with no entry, an entry nothing reads and a switch name built at run time each fail by name, and an
untracked tree (the linked runtime/deps) is not read."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def flags(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "superinfer.mpk.flags", *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=120)


def git(tree: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tree, check=True,
                   capture_output=True)


def stand_in(tree: Path) -> Path:
    """A git tree whose core is one tracked file: a new switch, a registered one and a name built at run time."""
    core = tree / "superinfer" / "mpk"
    core.mkdir(parents=True)
    (core / "new.py").write_text('import os\n\nNEW = os.environ.get("MPK_NEW_SWITCH", "0")\n'
                                 'TILE = os.environ.get("MPK_MOE_LAYOUT")\nKIND = "fused"\n'
                                 'BUILT = os.environ.get(f"MPK_{KIND.upper()}")\n')
    git(tree, "init", "-q")
    git(tree, "add", "-A")
    return tree


def test_every_switch_the_core_reads_is_registered() -> None:
    done = flags()
    assert done.returncode == 0, done.stdout
    assert done.stdout.splitlines()[-1].startswith("FLAGS-CHECK: PASS ")


def test_an_unregistered_unread_or_built_switch_fails_by_name(tmp_path: Path) -> None:
    done = flags("--root", str(stand_in(tmp_path)))
    lines = done.stdout.splitlines()
    assert done.returncode == 1
    assert ("FLAGS-CHECK: MPK_NEW_SWITCH read at superinfer/mpk/new.py:3 has no entry in superinfer/mpk/flags.py"
            in lines)
    assert "FLAGS-CHECK: MPK_PREFILL_SKIP is registered but nothing under superinfer/mpk/ reads it" in lines
    assert not any(line.startswith("FLAGS-CHECK: MPK_MOE_LAYOUT ") for line in lines)  # registered and read
    assert ("FLAGS-CHECK: a switch name built at run time at superinfer/mpk/new.py:6: name it as a literal so it can "
            "be registered") in lines
    assert lines[-1].startswith("FLAGS-CHECK: FAIL ")


def test_an_untracked_tree_is_not_read(tmp_path: Path) -> None:
    """runtime/deps links third-party checkouts (z3's Python 2 examples): the check reads what git tracks, so an
    untracked file that does not parse, or names a switch, changes nothing."""
    tree = stand_in(tmp_path)
    before = flags("--root", str(tree))
    deps = tree / "superinfer" / "mpk" / "adapters" / "mirage" / "runtime" / "deps" / "z3"
    deps.mkdir(parents=True)
    (deps / "mini_quip.py").write_text('print "MPK_UNTRACKED_SWITCH"\n')
    (deps / "switch.py").write_text('X = "MPK_UNTRACKED_SWITCH"\n')
    (deps / "device.cu").write_text('auto x = getenv("MPK_UNTRACKED_SWITCH");\n')
    after = flags("--root", str(tree))
    assert before.returncode == 1 and before.stdout.splitlines()[-1].startswith("FLAGS-CHECK: FAIL ")
    assert (after.returncode, after.stdout, after.stderr) == (before.returncode, before.stdout, before.stderr)

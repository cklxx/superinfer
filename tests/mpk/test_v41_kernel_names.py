"""Every Mirage task the V4.1 plan resolves exists in the vendored Mirage tree.

The vendored tree is `third_party/mirage_mpk/` (MPKVENDOR). Until that branch is merged into this one the
files are read from git: `MPK_VENDOR_REF` (default `mpk-vendor`) through `git show <ref>:<path>`. Names come
from the plan, never from this file.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from functools import cache
from pathlib import Path

import pytest

from third_party.mirage_mpk.builders import deepseek_v4_1 as b41

ROOT = Path(__file__).resolve().parents[2]
VENDOR = "third_party/mirage_mpk"
CONFIG = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"
TASKS = "include/mirage/persistent_kernel/tasks"
RUNTIME_HEADER = "include/mirage/persistent_kernel/runtime_header.h"
PERSISTENT_KERNEL = "python/mirage/mpk/persistent_kernel.py"


@cache
def vendored(rel: str) -> str:
    """Text of a vendored file: the working tree when it has the vendor tree, else the vendor ref."""
    if (ROOT / VENDOR / "include").is_dir():
        path = ROOT / VENDOR / rel
        if not path.is_file():
            pytest.fail(f"{VENDOR}/{rel} is not in the vendored tree")
        return path.read_text()
    ref = os.environ.get("MPK_VENDOR_REF", "mpk-vendor")
    proc = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:{VENDOR}/{rel}"], capture_output=True, text=True)
    if proc.returncode:
        pytest.fail(f"{VENDOR}/include is absent and `git show {ref}:{VENDOR}/{rel}` failed: {proc.stderr.strip()}; "
                    "merge the MPKVENDOR branch or set MPK_VENDOR_REF")
    return proc.stdout


@cache
def plans() -> tuple[b41.GraphPlan, ...]:
    raw = json.loads(CONFIG.read_text())
    return tuple(b41.build_v41_graph(raw, seq_len=2048, max_new=256, include_mtp=mtp) for mtp in (False, True))


def _tasks() -> list[b41.MirageTask]:
    return list({t.register_name: t for p in plans() for t in p.tasks}.values())


# Arguments the plan always passes this way: V4.1 has no projection bias (`attention_bias: false`).
KNOWN = {"bias": None}


class _Unknown(Exception):
    """A branch condition that does not depend on target_cc and KNOWN alone."""


def _eval_cc(node: ast.expr, cc: int):
    """Value of an expression over `self.target_cc` and constants; anything else is _Unknown."""
    match node:
        case ast.Constant(value=v):
            return v
        case ast.Attribute(value=ast.Name(id="self"), attr="target_cc"):
            return cc
        case ast.Name(id=name) if name in KNOWN:
            return KNOWN[name]
        case ast.Compare(left=left, ops=ops, comparators=rights):
            values = [_eval_cc(left, cc), *(_eval_cc(x, cc) for x in rights)]
            table = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
                     ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
                     ast.In: lambda a, b: a in b, ast.Is: lambda a, b: a is b, ast.IsNot: lambda a, b: a is not b}
            return all(table[type(op)](a, b) for op, a, b in zip(ops, values, values[1:], strict=False))
        case ast.BoolOp(op=op, values=values):
            results = [_eval_cc(v, cc) for v in values]
            return all(results) if isinstance(op, ast.And) else any(results)
        case ast.Tuple(elts=elts):
            return tuple(_eval_cc(e, cc) for e in elts)
    raise _Unknown


def _names(node: ast.expr, cc: int) -> set[str]:
    if isinstance(node, ast.IfExp):
        try:
            return _names(node.body if _eval_cc(node.test, cc) else node.orelse, cc)
        except _Unknown:
            return _names(node.body, cc) | _names(node.orelse, cc)
    return {node.value} if isinstance(node, ast.Constant) and isinstance(node.value, str) else set()


def _registered(stmts: list[ast.stmt], cc: int) -> set[str]:
    """Register names a PersistentKernel method can pass to kn_graph.register_task at this target_cc."""
    out: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            try:
                out |= _registered(stmt.body if _eval_cc(stmt.test, cc) else stmt.orelse, cc)
            except _Unknown:  # a condition on another argument: either branch may run
                out |= _registered(stmt.body, cc) | _registered(stmt.orelse, cc)
            continue
        for node in ast.walk(stmt):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "register_task" and len(node.args) >= 2):
                out |= _names(node.args[1], cc)
    return out


@cache
def _methods() -> dict[str, ast.FunctionDef]:
    tree = ast.parse(vendored(PERSISTENT_KERNEL))
    return {f.name: f for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "PersistentKernel"
            for f in c.body if isinstance(f, ast.FunctionDef)}


def registered_at(method: str, cc: int) -> set[str]:
    assert method in _methods(), f"PersistentKernel.{method} is not defined in vendored {PERSISTENT_KERNEL}"
    return _registered(_methods()[method].body, cc)


def test_the_plan_resolves_tasks():
    assert _tasks(), "the plan resolved no Mirage task"
    for plan in plans():
        assert set(plan.kernels) == {t.register_name for t in plan.tasks}


@pytest.mark.parametrize("task", _tasks(), ids=lambda t: t.register_name)
def test_task_type_is_a_runtime_enumerator(task):
    assert re.search(rf"^\s*{re.escape(task.task_type)}\s*=\s*\d+\s*,", vendored(RUNTIME_HEADER), re.M), (
        f"{task.task_type} is not a TaskType in vendored {RUNTIME_HEADER}")


@pytest.mark.parametrize("task", _tasks(), ids=lambda t: t.register_name)
def test_impl_is_defined_in_its_task_header(task):
    text = vendored(f"{TASKS}/{task.header}")
    assert re.search(rf"\b{re.escape(task.impl)}\s*\(", text), f"{task.impl} is not in vendored {TASKS}/{task.header}"


@pytest.mark.parametrize("task", _tasks(), ids=lambda t: t.register_name)
def test_register_name_is_what_the_layer_method_registers_at_target_cc(task):
    registered = registered_at(task.layer_method, b41.TARGET_CC)
    assert registered == {task.register_name}, (
        f"PersistentKernel.{task.layer_method} registers {sorted(registered)} at target_cc {b41.TARGET_CC}, "
        f"not {task.register_name!r}")


def test_every_absent_task_is_absent_on_sm90():
    """The ops the plan marks MISSING really have no SM90 task: their layer methods register SM100 names only."""
    for method in ("moe_topk_sigmoid_routing_layer", "moe_topk_softmax_routing_layer", "moe_mul_sum_add_layer"):
        registered = registered_at(method, b41.TARGET_CC)
        assert registered and all(name.endswith("_sm100") for name in registered), (method, registered)
    missing = {op.name for p in plans() for op in p.missing}
    assert missing, "the plan claims no missing task; re-check the SM90 coverage"


@pytest.mark.gpu
def test_plan_has_no_missing_task_on_this_device():
    """On an H200 (`docs/mpk-v41-run.md` §3 N2): the run needs every op resolved. Fails until the SM90 tasks exist."""
    torch = pytest.importorskip("torch", reason="needs a device: CUDA torch is not installed")
    if not torch.cuda.is_available():
        pytest.skip("needs a device: no CUDA device visible")
    major, minor = torch.cuda.get_device_capability(0)
    if major * 10 + minor != b41.TARGET_CC:
        pytest.skip(f"needs a device: this one is sm{major}{minor}, the plan targets sm{b41.TARGET_CC}")
    plan = plans()[0]
    assert not plan.missing, f"no SM90 task for: {sorted({op.name for op in plan.missing})}"

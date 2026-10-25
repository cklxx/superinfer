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

from superinfer.mpk.builders import deepseek_v4_1 as b41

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


@cache
def registered_at(method: str, cc: int) -> set[str]:
    assert method in _methods(), f"PersistentKernel.{method} is not defined in vendored {PERSISTENT_KERNEL}"
    return _registered(_methods()[method].body, cc)


def test_every_emitted_op_matches_the_vendored_runtime():
    for plan in plans():
        plan_case = f"include_mtp={plan.include_mtp}"
        assert plan.tasks, f"{plan_case}: the plan resolved no Mirage task"
        assert plan.missing, f"{plan_case}: the plan claims no missing task; re-check the SM90 coverage"
        for op in plan.ops:
            case = f"{plan_case}, layer={op.layer}, op={op.name}, kernel={op.kernel}"
            try:
                task = op.task
                if task is None:
                    assert op.kernel is None and op.blockers, "unresolved op must explain its missing runtime"
                    continue
                assert op.kernel == task.register_name
                assert re.search(rf"^\s*{re.escape(task.task_type)}\s*=\s*\d+\s*,", vendored(RUNTIME_HEADER), re.M), (
                    f"{task.task_type} is not a TaskType in vendored {RUNTIME_HEADER}")
                text = vendored(f"{TASKS}/{task.header}")
                assert re.search(rf"\b{re.escape(task.impl)}\s*\(", text), (
                    f"{task.impl} is not in vendored {TASKS}/{task.header}")
                registered = registered_at(task.layer_method, plan.target_cc)
                assert registered == {task.register_name}, (
                    f"PersistentKernel.{task.layer_method} registers {sorted(registered)} at target_cc {plan.target_cc}, "
                    f"not {task.register_name!r}")
            except (Exception, pytest.fail.Exception) as exc:
                raise AssertionError(f"{case}: {exc}") from exc
        assert set(plan.kernels) == {t.register_name for t in plan.tasks}, plan_case

    # These missing runtime paths only register SM100 tasks in the vendored layer API.
    for method in ("moe_topk_sigmoid_routing_layer", "moe_topk_softmax_routing_layer", "moe_mul_sum_add_layer"):
        registered = registered_at(method, b41.TARGET_CC)
        assert registered and all(name.endswith("_sm100") for name in registered), (method, registered)

"""Every grid axis the wiring gives an MoE task is an axis the kernel splits work on: no task repeats another's.

The SM90 MoE linears were registered with grid (n, 1, 1) while their tensor maps split the output columns on grid.y
((-1, 1, -1) weight, (-1, 2, -1) output) and the task reads grid.x as its expert offset, stepped by a stride the
native registration fixes. Each of the n tasks computed every column of 1/stride of the experts: n/stride copies of
the GEMM, and with n < stride, experts never computed.

Kernel side, from the code: the tensor maps the real `PersistentKernel` layer methods record (test_tma_align's
stubbed native core), and the expert axis of every task whose impl (the plan's kernel table, `SM90_TASKS`) takes an
`expert_offset` and steps it by `EXPERT_STRIDE` (the runtime sets it from bid.x, Mirage runtime.cc:358). The stride
value itself is in the pinned Mirage tree's task_register.cc, read from MIRAGE_SRC when it is there. No literal op
list. On the CPU, no device.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.builders.deepseek_v4_1 import SM90_TASKS
from tests.mpk.test_tma_align import RUNTIME, _dense, _drive, _kernel, _load_persistent_kernel, _plans

ROOT = Path(__file__).resolve().parents[2]
MIRAGE_SRC = Path(os.environ.get("MIRAGE_SRC", Path.home() / "projects/mirage-mpk"))
MIRAGE_COMMIT = re.search(r"^MIRAGE_COMMIT=(\w+)", (ROOT / "scripts/build-mirage-native.sh").read_text(), re.M)[1]


def _expert_tasks() -> set[str]:
    """Register names whose SM90 impl walks experts from an `expert_offset` by `EXPERT_STRIDE`."""
    names = set()
    for ref in SM90_TASKS.values():
        src = (RUNTIME / "tasks" / ref.header.split(":")[0]).read_text()
        body = src[src.index(f"{ref.impl}("):] if f"{ref.impl}(" in src else ""
        if re.search(r"int const expert_offset\)", body) and "+= EXPERT_STRIDE" in body:
            names.add(ref.register_name)
    return names


def _mirage(path: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(MIRAGE_SRC), "show", f"{MIRAGE_COMMIT}:{path}"], check=True,
                              capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def _native_strides() -> dict[str, int] | None:
    """register name -> the EXPERT_STRIDE register_moe_linear_sm90_task emits, from the pinned Mirage tree."""
    src = _mirage("src/kernel/task_register.cc")
    if src is None:
        return None
    body = src[src.index("TaskRegister::register_moe_linear_sm90_task("):]
    w13, w2 = map(int, re.search(r"int const expert_stride = w13_linear \? (\d+) : (\d+);", body).groups())
    graph = _mirage("src/kernel/graph.cc")
    # graph.cc: the register name -> register_moe_linear_sm90_task(bgraph, params, <w13_linear>)
    calls = dict(re.findall(r'name == "(\w+)"\) \{\s*int variant_id = task_register->register_moe_linear_sm90_task\('
                            r'[^;]*?\b(true|false)\b', graph))
    assert calls, "graph.cc: no register_moe_linear_sm90_task call by register name"
    return {name: w13 if flag == "true" else w2 for name, flag in calls.items()}


def _wasted_axes(name: str, tb: Any, experts: set[str]) -> list[str]:
    """Grid axes with more than one task that no tensor map and no expert offset splits, or splits unevenly."""
    why = []
    for axis, n in enumerate(tb.grid):
        maps = [(t, imap[axis]) for t, imap in tb.inputs if imap[axis] >= 0]
        if n > 1 and not maps and not (axis == 0 and name in experts):
            why.append(f"grid axis {axis} starts {n} tasks that no tensor map splits: each computes the same work")
        why += [f"grid axis {axis} of {n} tasks cuts dim {d} of {t.dims} unevenly" for t, d in maps
                if t.dims[d] % n]
    return why


def _expert_cover(grid_x: int, stride: int, experts: int) -> list[int]:
    """How often each active-expert slot (at most `experts` are active) is visited: bid.x, bid.x + stride, ..."""
    seen = [0] * experts
    for bid in range(grid_x):
        for slot in range(bid, experts, stride):
            seen[slot] += 1
    return seen


def _moe_tasks(monkeypatch: pytest.MonkeyPatch, plan: Any) -> list[tuple[Any, str, Any]]:
    """Every task of every op in a stage that runs an expert task (the MoE block: router, shared and routed experts,
    combine)."""
    pk = _kernel(_load_persistent_kernel(monkeypatch))
    tasks, refused = _drive(pk, plan)
    assert all("no linear task count" in why for _, why in refused), refused
    experts = _expert_tasks()
    stages = {op.stage for op, name, _, _ in tasks if name in experts}
    return [(op, name, tb) for op, name, tb, _ in tasks if op.stage in stages]


def _expert_weight(tb: Any) -> tuple[Any, tuple[int, int, int]]:
    """The [experts, rows, cols] weight and its map: the 3-d input with one expert per active-expert mask slot."""
    (mask,) = [t for t, _ in tb.inputs if len(t.dims) == 1]
    (weight,) = [(t, imap) for t, imap in tb.inputs if len(t.dims) == 3 and t.dims[0] + 1 == mask.dims[0]]
    return weight


def test_the_expert_tasks_are_read_from_the_kernel_table() -> None:
    names = _expert_tasks()
    assert names and names <= set(wire.REGISTRARS), names
    assert names == set(wire.SM90_MOE_EXPERT_STRIDE)


@pytest.mark.parametrize("label,plan", _plans(), ids=lambda v: v if isinstance(v, str) else "")
def test_every_moe_grid_axis_is_one_the_kernel_splits(monkeypatch: pytest.MonkeyPatch, label: str, plan: Any) -> None:
    experts = _expert_tasks()
    moe = _moe_tasks(monkeypatch, plan)
    assert {name for _, name, _ in moe} >= experts, label  # not vacuous: every expert task registered
    bad = [f"{wire._label(op)} {name} grid {tb.grid}: {'; '.join(why)}"
           for op, name, tb in moe if (why := _wasted_axes(name, tb, experts))]
    assert not bad, "\n".join(bad)
    for op, name, tb in moe:
        if name in experts:
            weight, imap = _expert_weight(tb)
            # the column split is not disabled, and grid.x visits every active-expert slot exactly once
            assert tb.grid[imap.index(1)] > 1, (wire._label(op), tb.grid)
            assert set(_expert_cover(tb.grid[0], wire.SM90_MOE_EXPERT_STRIDE[name], weight.dims[0])) == {1}, \
                (wire._label(op), tb.grid)


def test_the_expert_axis_is_the_native_stride() -> None:
    strides = _native_strides()
    if strides is None:
        pytest.skip(f"no Mirage tree at {MIRAGE_SRC} with {MIRAGE_COMMIT} (set MIRAGE_SRC)")
    assert strides == wire.SM90_MOE_EXPERT_STRIDE


@pytest.mark.parametrize("method", ["moe_w13_linear_layer", "moe_w2_linear_layer"])
def test_the_old_grid_is_caught(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    """grid (n, 1, 1) over a 1024-column output: n tasks, none splitting the columns, n/stride copies of each expert."""
    pk = _kernel(_load_persistent_kernel(monkeypatch))
    e, h, cols, topk = 16, 2048, 1024, 4
    x = _dense((1, h), 2) if method == "moe_w13_linear_layer" else _dense((1, topk, h), 2)
    kw = dict(input=x, weight=_dense((e, cols, h), 2), moe_routing_indices=_dense((e, 1), 4),
              moe_mask=_dense((e + 1,), 4), output=_dense((1, topk, cols), 2), block_dim=wire.BLOCK)
    getattr(pk, method)(grid_dim=(wire._linear_tasks(cols), 1, 1), **kw)
    (name, tb), = pk.kn_graph.tasks
    weight, imap = _expert_weight(tb)
    assert tb.grid[imap.index(1)] == 1  # the columns are not split
    assert set(_expert_cover(tb.grid[0], wire.SM90_MOE_EXPERT_STRIDE[name], e)) != {1}  # experts recomputed
    assert not _wasted_axes(name, tb, _expert_tasks())  # grid.x alone is the expert axis: the stride check catches it

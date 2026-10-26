"""Inspect actual native task-graph JSON on CPU, without allocating model weights.

Requires the extension from scripts/build-mirage-native.sh. Meta tensors carry
the real plan's shapes through the production registrars and native emitter.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import pytest

try:  # the native solver is a build artefact of the GPU image, not of a checkout
    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as _pk  # noqa: F401
except ImportError as _exc:  # pragma: no cover - exercised on every machine without the build
    pytest.skip(f"needs a device: the native solver is not built here: {_exc}", allow_module_level=True)

import torch

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.builders import weights
from tests.mpk.test_tma_align import RUNTIME, _plans, _tma_params


def _planning_kernel():
    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm

    length, pages = 4096, 64
    meta = {"tokens": torch.empty((1, length), dtype=torch.int64, device="meta"),
            "input_tokens": torch.empty((1, 1), dtype=torch.int64, device="meta"),
            "output_tokens": torch.empty((1, 1), dtype=torch.int64, device="meta")}
    for key, size in {"qo_indptr_buffer": 2, "paged_kv_indptr_buffer_0": 2,
                      "paged_kv_indices_buffer_0": pages, "paged_kv_indices_snapshot_0": pages,
                      "paged_kv_last_page_len_buffer_0": 1, "num_new_tokens": 1, "prompt_lengths": 1}.items():
        meta[key] = torch.empty(size, dtype=torch.int32, device="meta")
    params = pkm.PersistentKernel.get_default_init_parameters()
    params.update(max_seq_length=length, max_num_pages=pages, page_size=wire.PAGE_SIZE,
                  meta_tensors=meta, target_cc=90)
    pk = pkm.PersistentKernel(**params)
    return pk, pkm, meta


def _emit_plan(plan):
    pk, pkm, meta = _planning_kernel()
    fused = {(op.index, key): torch.empty((op.repeat * shape[0], *shape[1:]), device="meta",
                                         dtype=torch.float32 if key in weights.COMPUTED_WEIGHTS else torch.bfloat16)
             for op in plan.ops for key, shape in op.weights.items()}
    wiring = wire._Wiring(pk, pkm, torch, plan, fused, meta)
    for op, _, register in wire.resolve(plan):
        register(wiring, op)
    graph = pk.kn_graph.generate_task_graph(1, 0)
    # The emitted pointers describe future cudaMalloc allocations. No meta
    # operand may accidentally reach the compilation or launch path.
    with pytest.raises(ValueError, match="meta tensor operands"):
        pk.compile()
    return json.loads(graph["json_file"]), graph["cuda_code"]


def _alignment_counts(graph):
    selectors = _tma_params()
    header = (RUNTIME / "include/mirage/persistent_kernel/runtime_header.h").read_text()
    names = {int(number): name for name, number in re.findall(r"\b(TASK_\w+)\s*=\s*(\d+)", header)}
    checked, bad = Counter(), []
    for index, task in enumerate(graph["all_tasks"]):
        name = names[task["task_type"]]
        if name not in selectors:
            continue
        checked[name] += 1
        operands = selectors[name](task["inputs"], task["outputs"])
        if any(t["offset"] % 16 for t in operands):
            bad.append((index, name, operands))
    assert checked
    return checked, bad


@pytest.mark.parametrize("label,plan", _plans(), ids=lambda v: v if isinstance(v, str) else "")
def test_native_v41_tma_plan_has_zero_unaligned_bases(label, plan, tmp_path):
    """1accfed baseline: H200 0/4977 violations; full 0/67289. Both must remain zero.

    That commit still emits 4112 H200 / 39784 full swapAB output slices as
    bases. The allocation-base assertion below fails against its native core.
    """
    graph, source = _emit_plan(plan)
    (tmp_path / f"{label}.json").write_text(json.dumps(graph))
    checked, bad = _alignment_counts(graph)
    print(f"{label}: {sum(checked.values())} TMA tasks; before=0 after={len(bad)} violating tasks")
    assert not bad, f"{label}: {len(bad)} violating TMA tasks: {bad[:10]}"
    swapab = [t for t in graph["all_tasks"] if t["task_type"] in (155, 156)]
    sliced = [t for t in swapab if t["outputs"][0]["offset"] != 0]
    assert not sliced, f"{label}: {len(sliced)} swapAB tasks still hand TMA an output slice base"
    assert "task_desc->task_metadata.task_offset" in source
    assert swapab
    for task in swapab:
        x, weight = task["inputs"][:2]
        out, = task["outputs"]
        # Weight rows and output columns partition together. Include the
        # weight view's row offset so repeated wv_group write-views are checked.
        row_bytes = x["dims"][1] * 2
        assert weight["offset"] % row_bytes == 0
        column = weight["offset"] // row_bytes
        assert task["task_offset"] == column
        assert column % 8 == 0
        assert column + out["dims"][1] <= out["strides"][0]


@pytest.mark.parametrize("with_residual", [False, True])
def test_native_swapab_output_views_preserve_row_and_column_offsets(with_residual):
    pk, pkm, _ = _planning_kernel()
    x = pk.attach_input(torch.empty((1, 128), dtype=torch.bfloat16, device="meta"), "x")
    weight = pk.attach_input(torch.empty((64, 128), dtype=torch.bfloat16, device="meta"), "weight")
    allocation = pk.new_tensor(dims=(3, 128), dtype=pkm.bfloat16, name="output_allocation")
    row = pk.narrow(allocation, 0, 1, 1)
    output = pk.narrow(row, 1, 8, 64)
    kwargs = dict(input=x, weight=weight, output=output, grid_dim=(8, 1, 1), block_dim=wire.BLOCK)
    if with_residual:
        kwargs["residual"] = pk.attach_input(torch.empty((1, 64), dtype=torch.bfloat16, device="meta"), "residual")
        pk.linear_with_residual_layer(**kwargs)
    else:
        pk.linear_layer(**kwargs)
    graph = json.loads(pk.kn_graph.generate_task_graph(1, 0)["json_file"])
    tasks = [t for t in graph["all_tasks"] if t["task_type"] in (155, 156)]
    assert len(tasks) == 8
    for column, task in zip(range(8, 72, 8), tasks, strict=True):
        out, = task["outputs"]
        assert out["base_ptr"] == "output_allocation" and out["offset"] == 0
        assert task["task_offset"] == 128 + column
        assert divmod(task["task_offset"], out["strides"][0]) == (1, column)

"""The wiring table against the real V4.1 plans, on CPU: coverage, the one-line refusal, the smoke subplan."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from superinfer.mpk.builders.deepseek_v4_1 import SM90_TASKS, GraphPlan, build_v41_graph, dense_attention
from superinfer.mpk.builders.weights import FIXTURE_CONFIG, synthetic_config
from superinfer.mpk.adapters.mirage.wire import (
    GLUE_KERNELS,
    REGISTRARS,
    UNWIRED_GLUE,
    WiringError,
    head_only,
    kernel_of,
    plan_gaps,
    resolve,
)

FULL = json.loads(FIXTURE_CONFIG.read_text())
ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "superinfer/mpk/adapters/mirage/runtime"
# The six glue kinds GLUE6 wired, and the ops each has in the full plan: 40 layers; the indexer only on the 8
# index source layers (index_source_layer_ids), the other sparse layers attend with their source's top-k
GLUE6 = {"attend_split": 40, "attend_merge": 40, "attn_inverse_rope": 40, "router_topk": 40, "index_logits": 8,
         "index_topk": 8}


def plans() -> Iterator[tuple[str, GraphPlan]]:
    yield "full", build_v41_graph(FULL, seq_len=2048, max_new=256)
    yield "synthetic-4", build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8)
    yield "synthetic-4-dense", build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8,
                                               attention_impl=dense_attention)


def test_every_op_maps_to_a_callable_and_the_six_glue_kinds_are_covered() -> None:
    assert {t.register_name for t in SM90_TASKS.values()} <= set(REGISTRARS)
    assert not UNWIRED_GLUE
    for label, plan in plans():
        glue = Counter()
        for op in plan.ops:
            kernel = kernel_of(op)
            assert kernel is not None and callable(REGISTRARS[kernel]), (label, op.name, kernel)
            if op.name in GLUE6:
                assert kernel == GLUE_KERNELS[op.name], (label, op.name)
                glue[op.name] += 1
        if label == "full":
            assert len(plan.ops) == 781 and dict(glue) == GLUE6, glue


@pytest.mark.parametrize("op_name", sorted(GLUE6))
def test_each_glue6_kernel_has_a_header_a_tasktype_a_native_branch_and_a_layer_method(op_name: str) -> None:
    """Covered means compilable: a REGISTRARS entry alone would fail at register_task on the node."""
    kernel = GLUE_KERNELS[op_name]
    stem = kernel.removesuffix("_sm90")  # v41_router_topk
    task_type = f"TASK_{stem.upper()}_SM90"
    patch = (ROOT / "scripts/mirage-native-patches/0001-v41-sm90-glue-tasks.patch").read_text()
    assert f'+  }} else if (name == "{kernel}") {{' in patch
    assert f"+int TaskRegister::register_{kernel}_task(" in patch
    assert f"+  task_type_to_name[{task_type}] = \"{task_type}\";" in patch
    assert f"kernel::{stem}_hopper_impl<" in patch
    assert f"  {task_type} = " in (RUNTIME / "include/mirage/persistent_kernel/runtime_header.h").read_text()
    assert f"+  {task_type} = " in patch  # the native core's own copy of the enum
    headers = (RUNTIME / "tasks/hopper/task_header.cuh").read_text()
    impl = f"{stem}_hopper_impl("
    found = [h for h in (RUNTIME / "tasks/hopper").glob("v41_*.cuh") if impl in h.read_text()]
    assert len(found) == 1 and f'#include "tasks/hopper/{found[0].name}"' in headers
    layer = (RUNTIME / "persistent_kernel.py").read_text()
    assert f'self._v41_task("{kernel}",' in layer


def test_the_full_plan_is_refused_in_one_line_at_its_first_input_without_a_producer() -> None:
    plan = build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8)
    with pytest.raises(WiringError) as real:
        resolve(plan)
    first = next(op for op in plan.ops if op.name == "attend_split")
    assert f"op attend_split#{first.index}" in str(real.value) and "input rows has no producer" in str(real.value)

    named = head_only(plan)
    named.ops[2] = replace(named.ops[2], kernel="no_such_kernel")
    with pytest.raises(WiringError) as refused:
        resolve(named)
    message = str(refused.value)
    assert "\n" not in message and "\n" not in str(real.value)
    assert f"op {named.ops[2].name}#2" in message and "kernel no_such_kernel" in message


def test_the_head_only_smoke_plan_resolves_every_op_and_every_input() -> None:
    for _, plan in plans():
        head = head_only(plan)
        steps = resolve(head)
        assert [op.name for op, _, _ in steps] == ["embedding", "final_norm", "lm_head", "argmax_partial",
                                                   "argmax_reduce"]
        assert all(fn is REGISTRARS[kernel] for _, kernel, fn in steps)
        assert not head.missing and head.param_bytes < plan.param_bytes


def test_a_same_named_tensor_of_another_size_is_refused() -> None:
    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    index = next(op for op in plan.ops if op.name == "index_logits")
    # give attend_split's rows and the index k a producer, so the first refusal is the index query
    ops = [replace(op, inputs={k: v for k, v in op.inputs.items() if k not in ("rows", "k", "candidates")})
           for op in plan.ops]
    with pytest.raises(WiringError) as err:
        resolve(replace(plan, ops=ops))
    assert f"op index_logits#{index.index}" in str(err.value)
    assert "input q (1, 32, 128) resolves to op q_b_proj" in str(err.value) and "(1, 32768)" in str(err.value)


def test_every_op_left_unwireable_has_a_written_reason_and_only_those() -> None:
    """The builder now carries the router scale and the attention sinks; what remains is the KV path the plan
    does not model (the rows the split attends over, the indexer's inputs), each with its reason."""
    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    gaps = plan_gaps(plan)
    assert Counter(op.name for op, _ in gaps) == {"attend_split": 40, "index_logits": 8}
    for op, why in gaps:
        if op.name == "attend_split":
            assert why.startswith("input rows has no producer earlier in the plan: the plan has no op that writes")
        else:
            assert why.startswith(f"input q (1, 32, 128) resolves to op q_b_proj#{op.index - 1}")
            for part in ("no index-query projection", "input k has no producer", "input weights has no producer",
                         "input k_scale has no producer"):
                assert part in why, why
    gapped = {op.index for op, _ in gaps}
    assert len(plan.ops) - len(gapped) == 733
    index_layers = [op.layer for op in plan.ops if op.name == "index_logits"]
    assert index_layers == FULL["text_config"]["index_source_layer_ids"]
    merge = next(op for op in plan.ops if op.name == "attend_merge")
    assert merge.weights == {"attn_sink": (64,)} and plan.derived["routed_scaling_factor"][0] == 1.5

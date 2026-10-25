"""The wiring table against the real V4.1 plans, on CPU: coverage, the one-line refusal, the smoke subplan."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace

import pytest

from superinfer.mpk.builders.deepseek_v4_1 import SM90_TASKS, GraphPlan, build_v41_graph, dense_attention
from superinfer.mpk.builders.weights import FIXTURE_CONFIG, synthetic_config
from superinfer.mpk.adapters.mirage.wire import REGISTRARS, WiringError, head_only, kernel_of, resolve

FULL = json.loads(FIXTURE_CONFIG.read_text())
UNWIRED = {"attend_split", "attend_merge", "attn_inverse_rope", "router_topk", "index_logits", "index_topk"}


def plans() -> Iterator[tuple[str, GraphPlan]]:
    yield "full", build_v41_graph(FULL, seq_len=2048, max_new=256)
    yield "synthetic-4", build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8)
    yield "synthetic-4-dense", build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8,
                                               attention_impl=dense_attention)


def test_every_named_kernel_maps_to_a_callable_and_only_the_six_glue_kinds_stay_unnamed() -> None:
    assert {t.register_name for t in SM90_TASKS.values()} <= set(REGISTRARS)
    for label, plan in plans():
        unwired = Counter()
        for op in plan.ops:
            kernel = kernel_of(op)
            if kernel is None:
                unwired[op.name] += 1
            else:
                assert callable(REGISTRARS[kernel]), (label, op.name, kernel)
        assert set(unwired) <= UNWIRED, (label, unwired)
        if label == "full":
            assert len(plan.ops) - sum(unwired.values()) == 605 and len(plan.ops) == 841, unwired


def test_an_unwired_op_is_refused_in_one_line_naming_op_and_kernel() -> None:
    plan = build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8)
    with pytest.raises(WiringError) as real:
        resolve(plan)
    first = next(op for op in plan.ops if kernel_of(op) is None)
    assert f"op {first.name}#{first.index}" in str(real.value) and "kernel None" in str(real.value)

    named = head_only(plan)
    named.ops[2] = replace(named.ops[2], kernel="no_such_kernel")
    with pytest.raises(WiringError) as fake:
        resolve(named)
    message = str(fake.value)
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

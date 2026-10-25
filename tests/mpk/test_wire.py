"""The wiring table against the real V4.1 plans, on CPU: coverage, the one-line refusal, the smoke subplan."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator
from typing import Any
from dataclasses import replace
from pathlib import Path

import pytest

from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import SM90_TASKS, GraphPlan, build_v41_graph, dense_attention
from superinfer.mpk.builders.v41_attention import V41AttentionShape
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
    unwired_kinds,
)

FULL = json.loads(FIXTURE_CONFIG.read_text())
ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "superinfer/mpk/adapters/mirage/runtime"
# The six glue kinds GLUE6 wired, and the ops each has in the full plan: 40 layers; the indexer only on the 8
# index source layers (index_source_layer_ids), the other sparse layers attend with their source's top-k
GLUE6 = {"attend_split": 40, "attend_merge": 40, "attn_inverse_rope": 40, "router_topk": 40, "index_logits": 8,
         "index_topk": 8}
# The KV and indexer front end (glue6-kv): glue kinds with no SM90 task, each in UNWIRED_GLUE with its reason, and
# the projections, which run on the copied linear task. Counts in the full plan: the window store and the row
# gather on all 40 layers, the compressor and index keys on the 4 KV sources, the index query on the 8 index sources
FRONT_GLUE = {"swa_kv_store": 40, "kv_gather": 40, "kv_compress": 4, "index_k_store": 4, "index_q_prep": 8}
FRONT_LINEAR = {"kv_compress_proj": 4, "index_k_proj": 4, "index_q_proj": 8, "index_weights_proj": 8}
SHAPE = V41AttentionShape.from_config(FULL)


def plans() -> Iterator[tuple[str, GraphPlan]]:
    yield "full", build_v41_graph(FULL, seq_len=2048, max_new=256)
    yield "synthetic-4", build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8)
    yield "synthetic-4-dense", build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8,
                                               attention_impl=dense_attention)


def test_every_op_maps_to_a_callable_or_is_a_front_end_glue_kind_with_a_written_reason() -> None:
    assert {t.register_name for t in SM90_TASKS.values()} <= set(REGISTRARS)
    assert set(UNWIRED_GLUE) == set(FRONT_GLUE) and not set(UNWIRED_GLUE) & set(GLUE_KERNELS)
    for name, why in UNWIRED_GLUE.items():  # the missing SM90 maths, and where DeepInfer computes it
        assert why.startswith("no SM90 task ") and re.search(r"deepinfer/\S+\.py:\d+", why), (name, why)
    for label, plan in plans():
        glue, front = Counter(), Counter()
        for op in plan.ops:
            kernel = kernel_of(op)
            if op.name in UNWIRED_GLUE:
                assert op.kernel is None and kernel is None and op.blockers, (label, op.name)
                front[op.name] += 1
                continue
            assert kernel is not None and callable(REGISTRARS[kernel]), (label, op.name, kernel)
            if op.name in GLUE6:
                assert kernel == GLUE_KERNELS[op.name], (label, op.name)
                glue[op.name] += 1
            if op.name in FRONT_LINEAR:
                assert kernel == SM90_TASKS["linear_layer"].register_name, (label, op.name)
                front[op.name] += 1
        if label == "full":
            assert len(plan.ops) == 901 and dict(glue) == GLUE6, glue
            assert dict(front) == FRONT_GLUE | FRONT_LINEAR, front
            assert unwired_kinds(plan) == sorted(FRONT_GLUE)
        if label.endswith("dense"):
            assert not front, front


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


def test_the_full_plan_is_refused_in_one_line_at_its_first_front_end_glue_op_with_its_reason() -> None:
    plan = build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8)
    assert plan_gaps(plan) == []  # every input has a producer: the refusal is the missing task, not the dataflow
    with pytest.raises(WiringError) as real:
        resolve(plan)
    first = next(op for op in plan.ops if op.name in UNWIRED_GLUE)
    split = next(op for op in plan.ops if op.name == "attend_split")
    assert first.name == "swa_kv_store" and first.index < split.index
    assert f"op swa_kv_store#{first.index} (layer 0) kernel None has no registration function" in str(real.value)
    assert str(real.value).endswith(f"plan ops unwired): {UNWIRED_GLUE['swa_kv_store']}"), real.value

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
    # without index_q_prep, the index query `q` resolves to the previous layer's attention q
    ops = [replace(op, index=i) for i, op in enumerate(op for op in plan.ops if op.name != "index_q_prep")]
    index = next(op for op in ops if op.name == "index_logits")
    previous = max(op.index for op in ops if op.name == "q_b_proj" and op.index < index.index)
    gaps = plan_gaps(replace(plan, ops=ops))
    op, why = gaps[0]
    assert op is index and len(gaps) == FRONT_GLUE["index_q_prep"], gaps
    assert why.startswith(f"input q (1, 32, 128) resolves to op q_b_proj#{previous} (layer 1)'s q (1, 32768)"), why
    assert "input weights has no producer" in why, why


def test_every_op_left_unwireable_has_a_written_reason_and_only_those() -> None:
    """The plan produces the rows the split attends over and every indexer input, so it has no dataflow gap; what
    remains unwireable is the front-end glue with no SM90 task, each kind with its reason in UNWIRED_GLUE."""
    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    assert plan_gaps(plan) == []
    unwired = [op for op in plan.ops if REGISTRARS.get(kernel_of(op) or "") is None]
    assert Counter(op.name for op in unwired) == FRONT_GLUE
    assert all(op.kernel is None and UNWIRED_GLUE[op.name] for op in unwired)
    assert len(plan.ops) - len(unwired) == 805
    index_layers = [op.layer for op in plan.ops if op.name == "index_logits"]
    assert index_layers == FULL["text_config"]["index_source_layer_ids"]
    merge = next(op for op in plan.ops if op.name == "attend_merge")
    assert merge.weights == {"attn_sink": (64,)} and plan.derived["routed_scaling_factor"][0] == 1.5


def _producers(plan: GraphPlan) -> dict[tuple[int, str], Any]:
    """(consumer op index, input name) -> the op whose output of that name is the latest before it."""
    latest, found = {}, {}
    for op in plan.ops:
        for key in op.inputs:
            found[(op.index, key)] = latest.get("out" if key == "candidates" else key)
        latest |= dict.fromkeys(op.outputs, op)
    return found


def test_every_front_end_producer_feeds_its_consumers_on_the_source_layers() -> None:
    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    src = _producers(plan)
    layers = {name: [op.layer for op in plan.ops if op.name == name] for name in FRONT_GLUE | FRONT_LINEAR}
    kv, index = list(SHAPE.kv_source_layer_ids), list(SHAPE.index_source_layer_ids)
    assert layers["kv_compress_proj"] == layers["kv_compress"] == layers["index_k_proj"] == layers["index_k_store"] == kv
    assert layers["index_q_proj"] == layers["index_weights_proj"] == layers["index_q_prep"] == index
    assert layers["swa_kv_store"] == layers["kv_gather"] == list(range(40))

    def came_from(op: Any, key: str) -> tuple[str, int]:
        producer = src[(op.index, key)]
        return producer.name, producer.layer

    for op in plan.ops:
        if op.layer is None or op.layer >= 40:
            continue
        layer = op.layer
        if op.name == "attend_split":
            assert came_from(op, "rows") == ("kv_gather", layer) and came_from(op, "q") == ("q_b_proj", layer)
        elif op.name == "kv_gather":
            assert came_from(op, "swa_cache") == ("swa_kv_store", layer)
            if SHAPE.is_sparse(layer):  # the nearest sources' compressed rows and top-k
                assert came_from(op, "kv_cache_c") == ("kv_compress", SHAPE.kv_layer(layer)), layer
                assert came_from(op, "out") == ("index_topk", SHAPE.index_layer(layer)), layer
            else:
                assert set(op.inputs) == {"swa_cache"}, layer
        elif op.name == "index_logits":
            assert came_from(op, "q") == came_from(op, "weights") == ("index_q_prep", layer)
            assert came_from(op, "k") == came_from(op, "k_scale") == ("index_k_store", SHAPE.index_k_layer(layer))
        elif op.name == "index_topk":
            assert came_from(op, "candidates") == ("index_logits", layer)
        elif op.name == "index_q_prep":
            assert came_from(op, "index_q_bf16") == ("index_q_proj", layer)
            assert came_from(op, "index_w_bf16") == ("index_weights_proj", layer)
        elif op.name == "index_q_proj":
            assert came_from(op, "q_a_norm") == ("q_a_norm", layer)
        elif op.name in ("index_weights_proj", "kv_compress_proj"):
            assert came_from(op, "x_norm") == ("attn_norm", layer)
        elif op.name == "index_k_store":
            assert came_from(op, "index_k_proj") == ("index_k_proj", layer)
        elif op.name == "index_k_proj":
            assert came_from(op, "kv_c") == ("kv_compress", layer)
        elif op.name == "kv_compress":
            assert came_from(op, "kv_proj") == ("kv_compress_proj", layer)
        elif op.name == "swa_kv_store":
            assert came_from(op, "q_a_kv") == ("q_a_kv_proj", layer)


# plan weight key of a front-end op -> the checkpoint tensors (names.py:51-57) it fuses, in order
FRONT_WEIGHTS = {
    "compressor.wgate|compressor.wkv": ("attn.compressor.wgate.weight", "attn.compressor.wkv.weight"),
    "compressor.wkv": ("attn.compressor.wkv.weight",),
    "compressor.norm.weight": ("attn.compressor.norm.weight",),
    "indexer.wk": ("attn.indexer.wk.weight",),
    "indexer.k_norm.weight": ("attn.indexer.k_norm.weight",),
    "indexer.wq_b": ("attn.indexer.wq_b.weight",),
    "indexer.weights_proj": ("attn.indexer.weights_proj.weight",),
    "kv_norm.weight": ("attn.kv_norm.weight",),
}


def test_every_front_end_weight_key_maps_to_its_checkpoint_tensors_on_the_right_layers_only() -> None:
    """Over the synthetic release-width checkpoint's tensor list (no file written): each key the front end reads
    binds the names.py tensors of its own layer, with the plan's shape, and nowhere else."""
    config = synthetic_config(FULL["text_config"]["num_hidden_layers"], 8)
    t = config["text_config"]
    listed = {n: info for _, shard in weights._synthetic_tensors(t) for n, info in shard.items()}
    index = weights.CheckpointIndex(root=ROOT, config=config, shards=[], tensors={
        n: weights.TensorInfo("synthetic", dtype, shape, (0, 0)) for n, (dtype, shape) in listed.items()})
    plan = build_v41_graph(config, seq_len=2048, max_new=256)
    pmap = weights.map_parameters(index, plan)
    assert pmap.unmapped_ops == [], pmap.reasons
    bound = {}  # (layer, key) -> checkpoint tensors
    for name, (op_index, key) in pmap.entries.items():
        if key in FRONT_WEIGHTS:
            bound.setdefault((plan.ops[op_index].layer, key), []).append(name)
    ratios = t["compress_ratios"]
    expected = {}
    for layer in range(t["num_hidden_layers"]):
        keys = ["kv_norm.weight"]
        if SHAPE.is_kv_source(layer):
            keys += ["compressor.wgate|compressor.wkv" if ratios[layer] > 1 else "compressor.wkv",
                     "compressor.norm.weight", "indexer.wk", "indexer.k_norm.weight"]
        if SHAPE.is_index_source(layer):
            keys += ["indexer.wq_b", "indexer.weights_proj"]
        expected |= {(layer, k): [f"layers.{layer}.{n}" for n in FRONT_WEIGHTS[k]] for k in keys}
    assert {k: sorted(v) for k, v in bound.items()} == {k: sorted(v) for k, v in expected.items()}
    for op in plan.ops:
        for key, shape in op.weights.items():
            if key in FRONT_WEIGHTS:
                parts = [listed[f"layers.{op.layer}.{n}"][1] for n in FRONT_WEIGHTS[key]]
                assert (sum(p[0] for p in parts), *parts[0][1:]) == shape, (op.name, op.layer, key, parts)
    # nothing the front end should read is left unused
    assert not [n for n in pmap.unused_tensors if ".compressor." in n or ".indexer." in n or ".kv_norm." in n]

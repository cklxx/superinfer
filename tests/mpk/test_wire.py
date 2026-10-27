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
    _packed_rows,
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
# The front-end glue kinds glue6-fe gave SM90 tasks (GLUE_KERNELS), and the ones still without (UNWIRED_GLUE)
FRONT_WIRED = {"swa_kv_store", "kv_gather", "index_q_prep", "index_k_store", "kv_compress"}
FRONT_UNWIRED = set(FRONT_GLUE) - FRONT_WIRED
PATCHES = sorted((ROOT / "scripts/mirage-native-patches").glob("*.patch"))
SHAPE = V41AttentionShape.from_config(FULL)


def plans() -> Iterator[tuple[str, GraphPlan]]:
    yield "full", build_v41_graph(FULL, seq_len=2048, max_new=256)
    yield "synthetic-4", build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8)
    yield "synthetic-4-dense", build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8,
                                               attention_impl=dense_attention)


def test_every_op_maps_to_a_callable_or_is_a_front_end_glue_kind_with_a_written_reason() -> None:
    assert {t.register_name for t in SM90_TASKS.values()} <= set(REGISTRARS)
    assert set(UNWIRED_GLUE) == FRONT_UNWIRED and not set(UNWIRED_GLUE) & set(GLUE_KERNELS)
    assert set(GLUE_KERNELS) >= FRONT_WIRED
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
            if op.name in FRONT_WIRED:
                assert op.kernel is None and kernel == GLUE_KERNELS[op.name], (label, op.name)
                front[op.name] += 1
            if op.name in FRONT_LINEAR:
                assert kernel == SM90_TASKS["linear_layer"].register_name, (label, op.name)
                front[op.name] += 1
        if label == "full":
            assert len(plan.ops) == 901 and dict(glue) == GLUE6, glue
            assert dict(front) == FRONT_GLUE | FRONT_LINEAR, front
            assert unwired_kinds(plan) == sorted(FRONT_UNWIRED)
        if label.endswith("dense"):
            assert not front, front


# the host-resident Engram module's own tasks (patch 0008); its projection runs on the linear tasks
ENGRAM_TASKS = {"engram_hash", "engram_gather", "engram_gate"}


@pytest.mark.parametrize("op_name", sorted(set(GLUE6) | FRONT_WIRED | ENGRAM_TASKS))
def test_each_glue6_kernel_has_a_header_a_tasktype_a_native_branch_and_a_layer_method(op_name: str) -> None:
    """Covered means compilable: a REGISTRARS entry alone would fail at register_task on the node."""
    kernel = GLUE_KERNELS[op_name]
    stem = kernel.removesuffix("_sm90")  # v41_router_topk
    task_type = f"TASK_{stem.upper()}_SM90"
    # GLUE6's six in 0001, the front end in 0002, the view-output linear in 0003, the packed operand tasks in 0004,
    # their expert range in 0005, the tensor-parallel argmax slots in 0006, the host-resident Engram tasks in 0008;
    # applied in name order
    assert [p.name for p in PATCHES] == ["0001-v41-sm90-glue-tasks.patch", "0002-v41-sm90-front-end-tasks.patch",
                                         "0003-linear-swapab-view-output.patch",
                                         "0004-v41-sm90-packed-operand-tasks.patch",
                                         "0005-v41-moe-packed-expert-range.patch",
                                         "0006-v41-argmax-slots-task.patch",
                                         "0007-linear-swapab-allocation-base.patch",
                                         "0008-v41-engram-host-tasks.patch"]
    patch = "".join(p.read_text() for p in PATCHES)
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


def test_the_full_plan_resolves_and_a_bad_kernel_is_refused_in_one_line() -> None:
    for label, plan in plans():
        if label.endswith("dense"):  # the dense path's paged attention reads a fused qkv no op writes (not V4.1's)
            gaps = plan_gaps(plan)
            assert {(op.name, why) for op, why in gaps} == {("attention", "input qkv has no producer earlier in the "
                                                                          "plan")}, gaps
            continue
        assert plan_gaps(plan) == [], label  # every input has a producer
        steps = resolve(plan)  # every op has a registration function: nothing left to refuse
        assert [op for op, _, _ in steps] == plan.ops, label
        assert all(fn is REGISTRARS[kernel] and kernel == kernel_of(op) for op, kernel, fn in steps), label

    named = head_only(build_v41_graph(synthetic_config(4, 8), seq_len=64, max_new=8))
    named.ops[2] = replace(named.ops[2], kernel="no_such_kernel")
    with pytest.raises(WiringError) as refused:
        resolve(named)
    message = str(refused.value)
    assert "\n" not in message
    assert f"op {named.ops[2].name}#2" in message and "kernel no_such_kernel" in message
    # a glue op the plan emits with kernel=None and no GLUE_KERNELS entry is refused by name, in one line
    named.ops[2] = replace(named.ops[2], name="no_such_glue", kernel=None)
    with pytest.raises(WiringError) as refused:
        resolve(named)
    assert str(refused.value).startswith("MPK wiring: op no_such_glue#2 (layer -) kernel None has no registration")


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
    assert Counter(op.name for op in unwired) == {k: n for k, n in FRONT_GLUE.items() if k in FRONT_UNWIRED}
    assert all(op.kernel is None and UNWIRED_GLUE[op.name] for op in unwired)
    assert len(plan.ops) - len(unwired) == 901 - sum(FRONT_GLUE[k] for k in FRONT_UNWIRED)
    assert plan.derived["rms_norm_eps"][0] == FULL["text_config"]["rms_norm_eps"]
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


# -- the front-end registrars, driven on CPU through a recording PersistentKernel -------------------------------------

class _Tensor:
    def __init__(self, name: str, dims: tuple[int, ...], dtype: str) -> None:
        self.name, self.dims, self.dtype = name, tuple(dims), dtype

    @property
    def num_dims(self) -> int:
        return len(self.dims)

    def dim(self, i: int) -> int:
        return self.dims[i]


class _Recorder:
    """Stands where PersistentKernel stands: new_tensor/attach_input make named tensors, layer calls are recorded."""

    page_size = 64

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def new_tensor(self, *, dims: tuple[int, ...], dtype: str, name: str, io_category: str) -> _Tensor:
        return _Tensor(name, dims, dtype)

    def attach_input(self, *, torch_tensor: Any, name: str) -> _Tensor:
        return _Tensor(name, torch_tensor.shape, str(torch_tensor.dtype))

    def __getattr__(self, method: str) -> Any:
        if not method.startswith("v41_"):
            raise AttributeError(method)
        return lambda **kw: self.calls.append((method, kw))


class _Shaped:
    def __init__(self, *shape: int, dtype: str = "bf16") -> None:
        self.shape, self.dtype = shape, dtype


def _register_front_end(plan: GraphPlan, names: set[str]):
    """Every plan op through its registrar, tensors standing in for the device; the recorded calls of `names`."""
    from superinfer.mpk.adapters.mirage import wire

    rope = plan.derived["qk_rope_head_dim"][0]
    weights = {(op.index, key): _Shaped(*shape) for op in plan.ops for key, shape in op.weights.items()}
    weights |= {(op.index, t): _Shaped(4096, rope // 2, dtype="fp32") for op in plan.ops for t in ("cos", "sin")}
    pk = _Recorder()
    pkm = type("pkm", (), {d: d for d in ("bfloat16", "float32", "int32", "int64", "uint8")})
    tensors = type("tensors", (), {
        **{d: d for d in ("bfloat16", "float32", "int32", "int64", "uint8")},
        "zeros": staticmethod(lambda shape, *, dtype, device: _Shaped(*shape, dtype=dtype)),
    })
    w = wire._Wiring(pk, pkm, tensors, plan, weights, {"tokens": type("tokens", (), {"device": "meta"})()})
    seen = []
    for op in plan.ops:
        if op.name not in names:  # the producers the front end reads: every output named as the plan names it
            for key, shape in op.outputs.items():
                w.env[key] = _Tensor(f"op{op.index}_{key}", shape, "int32" if op.name == "index_topk" else "bf16")
            continue
        before = len(pk.calls)
        REGISTRARS[kernel_of(op)](w, op)
        assert len(pk.calls) == before + 1, op.name
        seen.append((op, *pk.calls[-1]))
    return seen


def test_the_window_store_and_row_gather_registrars_pass_the_plan_shapes_to_their_layer_methods() -> None:
    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    t = FULL["text_config"]
    hd, window, topk = t["head_dim"], t["sliding_window"], t["index_topk"]
    calls = _register_front_end(plan, {"swa_kv_store", "kv_gather"})
    stores = [c for c in calls if c[0].name == "swa_kv_store"]
    gathers = [c for c in calls if c[0].name == "kv_gather"]
    assert len(stores) == len(gathers) == 40
    for op, method, kw in stores:
        assert method == "v41_swa_kv_store_layer" and kw["grid_dim"] == (1, 1, 1)
        assert kw["input"].dims == (1, t["q_lora_rank"] + hd) and kw["kv_offset"] == t["q_lora_rank"]
        assert kw["weight"].dims == (hd,) and kw["output"].dims == (1, window, hd + hd // 32)
        assert kw["output"].dtype == "uint8" and kw["output"].name == f"op{op.index}_swa_kv_store_swa_cache"
        assert (kw["head_dim"], kw["rotary_dim"], kw["eps"], kw["interleaved"]) == (hd, 64, t["rms_norm_eps"], True)
    for op, method, kw in gathers:
        store = next(c for c in stores if c[0].layer == op.layer)
        assert method == "v41_kv_gather_layer" and kw["swa"] is store[2]["output"]  # this layer's own ring
        assert kw["output"].dims == (1, window + (topk if SHAPE.is_sparse(op.layer) else 0), hd)
        assert kw["window_rows"] == window and kw["head_dim"] == hd
        if SHAPE.is_sparse(op.layer):  # the nearest sources' top-k and compressed cache
            ratio = t["compress_ratios"][op.layer]
            source_topk = next(o for o in plan.ops if o.name == "index_topk" and o.layer == SHAPE.index_layer(op.layer))
            source_kv = next(o for o in plan.ops if o.name == "kv_compress" and o.layer == SHAPE.kv_layer(op.layer))
            assert kw["topk"].name == f"op{source_topk.index}_out" and kw["topk"].dims == (1, topk)
            assert kw["cache_c"].name == f"op{source_kv.index}_kv_cache_c"
            assert kw["cache_c"].dims == (-(-2304 // ratio // 64), 64, hd + hd // 32)
        else:
            assert kw["topk"] is None and kw["cache_c"] is None


def test_the_index_query_and_index_key_registrars_pass_the_plan_shapes_to_their_layer_methods() -> None:
    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    t = FULL["text_config"]
    ih, idim = t["index_n_heads"], t["index_head_dim"]
    calls = _register_front_end(plan, {"index_q_prep", "index_k_store"})
    preps = [c for c in calls if c[0].name == "index_q_prep"]
    stores = [c for c in calls if c[0].name == "index_k_store"]
    assert [op.layer for op, _, _ in preps] == list(SHAPE.index_source_layer_ids)
    assert [op.layer for op, _, _ in stores] == list(SHAPE.kv_source_layer_ids)
    for op, method, kw in preps:
        q_proj = next(o for o in plan.ops if o.name == "index_q_proj" and o.layer == op.layer)
        w_proj = next(o for o in plan.ops if o.name == "index_weights_proj" and o.layer == op.layer)
        q_in, w_in = kw["input"]
        assert method == "v41_index_q_prep_layer" and kw["grid_dim"] == (1, 1, 1)
        assert q_in.name == f"op{q_proj.index}_index_q_bf16" and q_in.dims == (1, ih * idim)
        assert w_in.name == f"op{w_proj.index}_index_w_bf16" and w_in.dims == (1, ih)
        q_out, w_out = kw["output"]
        assert (q_out.dims, q_out.dtype, w_out.dims, w_out.dtype) == ((1, ih, idim), "uint8", (1, ih), "float32")
        assert (kw["head_dim"], kw["rotary_dim"], kw["interleaved"]) == (idim, 64, True)
    for op, method, kw in stores:
        k_proj = next(o for o in plan.ops if o.name == "index_k_proj" and o.layer == op.layer)
        ratio = t["compress_ratios"][op.layer]
        pages = -(-2304 // ratio // 64)
        assert method == "v41_index_k_store_layer" and kw["grid_dim"] == (1, 1, 1)
        assert kw["input"].name == f"op{k_proj.index}_index_k_proj" and kw["weight"].dims == (idim,)
        k, k_scale = kw["output"]
        assert (k.dims, k.dtype, k_scale.dims, k_scale.dtype) == ((pages, 64, idim), "uint8", (pages, 64), "float32")
        assert (kw["ratio"], kw["eps"], kw["rotary_dim"]) == (ratio, t["rms_norm_eps"], 64)


def test_the_compressor_registrar_passes_the_plan_shapes_and_a_c2_state_to_its_layer_method() -> None:
    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    t = FULL["text_config"]
    hd = t["head_dim"]
    calls = _register_front_end(plan, {"kv_compress"})
    assert [op.layer for op, _, _ in calls] == list(SHAPE.kv_source_layer_ids)
    for op, method, kw in calls:
        ratio = t["compress_ratios"][op.layer]
        proj = next(o for o in plan.ops if o.name == "kv_compress_proj" and o.layer == op.layer)
        cache_c, kv_c = kw["output"]
        assert method == "v41_kv_compress_layer" and kw["grid_dim"] == (1, 1, 1)
        assert kw["input"].name == f"op{proj.index}_kv_proj" and kw["input"].dims == (1, (2 if ratio > 1 else 1) * hd)
        assert kw["weight"].dims == (hd,) and (kw["ratio"], kw["eps"]) == (ratio, t["rms_norm_eps"])
        assert cache_c.dims == (-(-2304 // ratio // 64), 64, hd + hd // 32) and cache_c.dtype == "uint8"
        assert kv_c.dims == (1, hd) and kv_c.name == f"op{op.index}_kv_compress_kv_c"
        if ratio > 1:  # C2 keeps [score | latent] of the open block
            assert kw["state"].dims == (ratio, 2 * hd) and kw["state"].dtype == "float32"
        else:
            assert kw["state"] is None


# -- the two shapes full-plan registration stopped at: q_b_proj's grid, and the RoPE tables ------------------------

def test_linear_grid_covers_q_b_proj_and_index_weights_proj_and_keeps_every_shape_the_rule_already_had() -> None:
    from superinfer.mpk.adapters.mirage.wire import _linear_tasks

    widths = Counter(op.outputs[next(iter(op.outputs))][-1] // op.repeat for op in build_v41_graph(
        FULL, seq_len=2048, max_new=256).ops if op.kernel and op.kernel.startswith("linear_swapAB"))
    assert widths[32768] == 40 and widths[32] == 8  # q_b_proj on every layer, index_weights_proj on 8
    # 256 columns a task; 4 tasks of 8 columns: a task's bf16 output slice is a TMA base, 16-byte aligned, so at
    # least TMA_COLS = 8 columns a task (wire.py _linear_tasks, docs/reports/h200-run-2026-10-26.md)
    assert _linear_tasks(32768) == 128 and _linear_tasks(32) == 4
    # models/utils.py grid_for_rmsnorm_linear_layer's answers stand: past 38400 columns /256, else 96 or 64
    for width, tasks in ((129280 * 2, 1010), (129280, 505), (4096, 64), (6144, 96), (1024, 64), (512, 64)):
        assert _linear_tasks(width) == tasks
    for width in widths:  # every linear width in the plan has a grid that tiles it exactly
        tasks = _linear_tasks(width)
        assert width % tasks == 0 and (width // tasks <= 400 or width // tasks == 256)
        assert (width // tasks) % 8 == 0, (width, tasks)  # every slice a 16-byte aligned TMA base
    with pytest.raises(WiringError, match="no linear task count divides 100 output columns"):
        _linear_tasks(100)


def _rope_wiring(plan: GraphPlan, length: int) -> Any:
    import torch

    from superinfer.mpk.adapters.mirage import wire

    pk = type("Shapes", (_Recorder,), {"max_seq_length": length})()
    pkm = type("pkm", (), {d: d for d in ("bfloat16", "float32", "int32", "int64", "uint8")})
    return wire._Wiring(pk, pkm, torch, plan, {}, {"tokens": torch.zeros((1, length), dtype=torch.int64)})


def test_rope_tables_are_deepinfers_window_base_and_compressed_yarn_per_layer() -> None:
    import math

    import numpy as np

    from superinfer.mpk.adapters.mirage.wire import V41_ROPE_OPS, v41_rope_kind

    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    t = FULL["text_config"]
    length, dim = 4096, t["qk_rope_head_dim"]
    w = _rope_wiring(plan, length)
    compressed = {op.layer for op in plan.ops if op.name == "kv_compress"}
    readers = [op for op in plan.ops if op.name in V41_ROPE_OPS]
    assert Counter(op.name for op in readers) == {"swa_kv_store": 40, "attn_inverse_rope": 40, "index_q_prep": 8,
                                                  "kv_compress": 4, "index_k_store": 4}
    for op in readers:
        assert v41_rope_kind(plan, op) == (None, "compressed" if op.layer in compressed else "window")
        cos = w.weight(op, "cos")
        assert cos.dims == (length, dim // 2) and cos.dtype == "torch.float32"
    assert set(w.rope) == {"window", "compressed"}  # one table pair per kind, attached under each op's name

    p = np.arange(length, dtype=np.float64)[:, None]
    # window layers: base RoPE at rope_theta (DeepInfer's gpt-level rope_variant "base")
    inv = t["rope_theta"] ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)
    window = w.rope["window"]
    np.testing.assert_allclose(window["cos"].numpy(), np.cos(p * inv), atol=2e-3)
    np.testing.assert_allclose(window["sin"].numpy(), np.sin(p * inv), atol=2e-3)
    # compressed layers: YaRN at compress_rope_theta; pairs below the beta_fast correction keep their frequency,
    # pairs past beta_slow's are divided by the factor, a linear ramp between
    scaling, base = t["rope_scaling"], t["compress_rope_theta"]
    inv = base ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)

    def correction(rotations: float) -> float:
        return dim * math.log(scaling["original_max_position_embeddings"] / (rotations * 2 * math.pi)) / (
            2 * math.log(base))

    low = max(math.floor(correction(scaling["beta_fast"])), 0)
    high = min(math.ceil(correction(scaling["beta_slow"])), dim - 1)
    ramp = np.clip((np.arange(dim // 2) - low) / (high - low), 0, 1)
    yarn = inv / scaling["factor"] * ramp + inv * (1 - ramp)
    assert 0 < low < high < dim // 2 and not np.allclose(yarn, inv)  # the ramp really bites at this config
    tables = w.rope["compressed"]
    np.testing.assert_allclose(tables["cos"].numpy(), np.cos(p * yarn), atol=2e-3)
    np.testing.assert_allclose(tables["sin"].numpy(), np.sin(p * yarn), atol=2e-3)
    assert (tables["cos"][0] == 1).all() and (tables["sin"][0] == 0).all()


def test_a_rope_reader_without_its_theta_is_refused_by_name() -> None:
    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    plan = replace(plan, derived={k: v for k, v in plan.derived.items() if k != "compress_rope_theta"})
    w = _rope_wiring(plan, 64)
    store = next(op for op in plan.ops if op.name == "swa_kv_store" and op.layer == 0)
    w.weight(store, "cos")  # layer 0 is window-only: rope_theta
    compress = next(op for op in plan.ops if op.name == "kv_compress")
    with pytest.raises(WiringError, match=rf"^MPK wiring: op kv_compress#{compress.index} \(layer {compress.layer}\) "
                                          rf"kernel v41_kv_compress_sm90 weight sin: the plan carries no "
                                          rf"compress_rope_theta for layer {compress.layer}'s RoPE table"):
        w.weight(compress, "sin")


def test_the_cpu_runtime_rotates_at_the_device_tables_frequencies_on_both_layer_classes() -> None:
    import numpy as np
    import torch

    from superinfer.mpk.adapters.cpu.runtime import layer_inv_freq
    from superinfer.mpk.adapters.mirage.wire import v41_rope_kind, v41_rope_tables

    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    stores = {v41_rope_kind(plan, op)[1]: op for op in plan.ops if op.name == "swa_kv_store"}
    assert set(stores) == {"window", "compressed"}
    for kind, op in stores.items():
        cos, sin = v41_rope_tables(torch, plan, kind, 2)  # row 1: cos and sin of each pair's frequency
        np.testing.assert_allclose(np.arctan2(sin[1].numpy(), cos[1].numpy()), layer_inv_freq(plan, op.layer).numpy(),
                                   rtol=1e-6)


# -- the packed operand path (8card-design task 1) ---------------------------------------------------------------------

PACKED_TASKS = {"v41_linear_packed_sm90": ("v41_linear_packed", "TASK_V41_LINEAR_PACKED_SM90"),
                "v41_moe_packed_sm90": ("v41_moe_packed", "TASK_V41_MOE_PACKED_SM90")}


@pytest.mark.parametrize("kernel", sorted(PACKED_TASKS))
def test_each_packed_task_has_a_header_a_tasktype_a_native_branch_and_a_layer_method(kernel: str) -> None:
    stem, task_type = PACKED_TASKS[kernel]
    patch = (ROOT / "scripts/mirage-native-patches/0004-v41-sm90-packed-operand-tasks.patch").read_text()
    assert f'+  }} else if (name == "{kernel}") {{' in patch
    assert f"+int TaskRegister::register_{kernel}_task(" in patch
    assert f"+  task_type_to_name[{task_type}] = \"{task_type}\";" in patch
    assert f"kernel::{stem}_hopper_impl<" in patch and f"+  {task_type} = " in patch
    assert f"  {task_type} = " in (RUNTIME / "include/mirage/persistent_kernel/runtime_header.h").read_text()
    assert '#include "tasks/hopper/v41_packed_linear_hopper.cuh"' in (RUNTIME / "tasks/hopper/task_header.cuh").read_text()
    assert f"{stem}_hopper_impl(" in (RUNTIME / "tasks/hopper/v41_packed_linear_hopper.cuh").read_text()
    assert f'self._v41_task("{kernel}",' in (RUNTIME / "persistent_kernel.py").read_text()
    if kernel == "v41_moe_packed_sm90":  # the runtime gives the task bid.x as its first active expert
        assert "+                task_type == TASK_V41_MOE_PACKED_SM90 ||" in patch


class _PackedRecorder(_Recorder):
    """_Recorder plus the views and the gate/up shuffle the packed registrars build."""

    def split(self, t: _Tensor, parts: int, dim: int) -> list[_Tensor]:
        dims = list(t.dims)
        dims[dim] //= parts
        return [_Tensor(f"{t.name}_{i}", tuple(dims), t.dtype) for i in range(parts)]

    def shuffle_tensors(self, inputs: list[_Tensor], dim: int, groups: int, name: str) -> _Tensor:
        self.calls.append(("shuffle_tensors", {"inputs": inputs, "groups": groups, "name": name}))
        return _Tensor(name, (sum(t.dims[0] for t in inputs), *inputs[0].dims[1:]), inputs[0].dtype)


def test_every_weight_the_release_keeps_packed_registers_through_a_packed_task() -> None:
    """The release plan mapped against the release's own header table: each op with a packed weight registers its
    packed task once (once per o_group slice for wv_group), at the plan's shapes, never the BF16 task."""
    import torch

    from superinfer.mpk.adapters.mirage import wire

    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    pmap = weights.map_parameters(weights.release_index(), plan)
    held = wire._placeholder_weights(torch, plan, pmap)
    packed_ops = {i for (i, _), v in held.items() if hasattr(v, "row_scales")}
    pk = _PackedRecorder()
    pkm = type("pkm", (), {d: d for d in ("bfloat16", "float32", "int32", "int64", "uint8")})
    w = wire._Wiring(pk, pkm, torch, plan, held, {})
    count = Counter()
    for op in plan.ops:
        if op.index not in packed_ops:
            for key, shape in op.outputs.items():
                w.env[key] = _Tensor(f"op{op.index}_{key}", shape, "bf16")
            continue
        before = len(pk.calls)
        REGISTRARS[kernel_of(op)](w, op)
        calls = [c for c in pk.calls[before:] if c[0] != "shuffle_tensors"]
        (key,) = [k for k in op.weights if (op.index, k) in held and hasattr(held[(op.index, k)], "row_scales")]
        fmt = "fp4" if key.startswith("experts.") else "fp8"
        assert len(calls) == (op.repeat if op.repeat > 1 else 1), (op.name, calls)
        for method, kw in calls:
            count[method] += 1
            k = kw["input"].dims[-1]
            assert kw["fmt"] == fmt and kw["weight"].dtype == kw["scale"].dtype == "torch.uint8", (op.name, kw)
            assert kw["weight"].dims[-1] == (k if fmt == "fp8" else k // 2) and kw["scale"].dims[-1] == k // 32
            if method == "v41_moe_packed_layer":
                experts, n = kw["weight"].dims[:2]
                assert kw["w13"] == (op.name.endswith("w13")) and kw["output"].dims[2] == n
                assert kw["grid_dim"][0] == min(experts, kw["output"].dims[0] * kw["output"].dims[1])
                assert n % kw["grid_dim"][1] == 0 and kw["grid_dim"][2] == 1
            else:
                assert method == "v41_linear_packed_layer", method
                assert kw["weight"].dims[0] == kw["output"].dims[1] and kw["output"].dims[1] % kw["grid_dim"][0] == 0
                assert (kw["residual"] is not None) == ("residual" in op.inputs)
        if key in wire._GATE_UP:  # codes and scales interleaved per silu task, the same groups as the BF16 rows
            shuffles = [c for c in pk.calls[before:] if c[0] == "shuffle_tensors"]
            assert [kw["groups"] for _, kw in shuffles] == [wire._linear_tasks(op.weights[key][0]) // 2] * 2
    assert sum(count.values()) > len(packed_ops) and set(count) == {"v41_linear_packed_layer", "v41_moe_packed_layer"}
    layers = FULL["text_config"]["num_hidden_layers"]  # the default plan has no MTP layer (include_mtp)
    assert count["v41_moe_packed_layer"] == 2 * layers, count  # routed w13 and w2
    # per layer q_a_kv, q_b, o_proj, shared w13 and w2, and one call per o_group slice of wv_group; + the 8 index
    # sources' wq_b
    assert count["v41_linear_packed_layer"] == layers * (5 + FULL["text_config"]["o_groups"]) + 8, count
    assert len(packed_ops) == 8 * layers + 8


def test_packed_task_rows_divide_every_release_width() -> None:
    for n in (1792, 32768, 8192, 5120, 4608, 1024, 512, 64):
        for tasks in (128, 21, 32):
            rows = _packed_rows(n, tasks)
            assert n % rows == 0 and n // rows <= max(tasks, n // 8) and rows >= min(8, n), (n, tasks, rows)


# -- a tensor-parallel rank (8card-design task 6, the count half) -------------------------------------------------

class _RankRecorder(_Recorder):
    """_Recorder for every layer method, with the io_category of each new tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.categories: dict[str, str] = {}

    def new_tensor(self, *, dims: tuple[int, ...], dtype: str, name: str, io_category: str) -> _Tensor:
        self.categories[name] = io_category
        return _Tensor(name, dims, dtype)

    def __getattr__(self, method: str) -> Any:
        if not method.endswith("_layer"):
            raise AttributeError(method)
        return lambda *args, **kw: self.calls.append((method, {"args": args, **kw}))


def test_a_rank_registers_81_allreduces_with_its_world_and_rank(monkeypatch) -> None:
    """Rank 3 of (8, 8, 8) on the release config: every rank op resolves, the 81 allreduce ops register as NVLS tile
    allreduces with params [8, 3] on NVSHMEM tensors, the slotted argmax packs at rank 3's vocab offset, the combine
    adds each rank's shared partial, and argmax_partial bounds by the rank's own 16160 rows."""
    import sys
    import types

    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.builders.tp_shard import tp_shard

    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    shard = tp_shard(plan, 3, 8, config=FULL)
    steps = wire.resolve(shard.plan)
    assert len(steps) == len(shard.plan.ops) == 984
    assert sum(kernel == "nvshmem_tile_allreduce" for _, kernel, _ in steps) == 81
    allreduces: list[tuple[list[int], tuple, str, str]] = []

    class NvshmemTile:  # records what the runtime's strategy (multigpu.py, which needs cuda.bindings) would register
        def register_tasks(self, mpk, tensors, grid_dim, block_dim, params):
            allreduces.append((params, grid_dim, tensors["input"].name, tensors["output"].name))

    monkeypatch.setitem(sys.modules, "superinfer.mpk.adapters.mirage.runtime.multigpu",
                        types.SimpleNamespace(AllReduceStrategy_NvshmemTile=NvshmemTile))
    pk = _RankRecorder()
    pkm = type("pkm", (), {d: d for d in ("bfloat16", "float32", "int32", "int64", "uint8")})
    w = wire._Wiring(pk, pkm, None, shard.plan, {}, {}, shard=shard)
    wired = {"allreduce", "argmax_allreduce", "argmax_pack", "argmax_unpack", "moe_combine", "argmax_partial"}
    for op in shard.plan.ops:
        if op.name in wired:
            REGISTRARS[kernel_of(op)](w, op)
        else:  # every other op's outputs, as the plan names them (o_proj's x_partial among them)
            for key, shape in op.outputs.items():
                w.env[key] = _Tensor(f"op{op.index}_{key}", shape, "int64" if key == "partial_index" else "bf16")
    assert w.allreduce_tasks == 81 and len(allreduces) == 81
    assert {tuple(params) for params, *_ in allreduces} == {(8, 3)}
    assert {grid for _, grid, *_ in allreduces} == {(40, 1, 1), (1, 1, 1)}  # 5120 / 128 columns; the 128 slot lanes
    outputs = [out for *_, out in allreduces]
    assert all(pk.categories[name] == "nvshmem_tensor" for name in outputs)
    calls = {method: [kw for m, kw in pk.calls if m == method] for method, _ in pk.calls}
    combine = calls["moe_mul_sum_add_layer"]
    assert len(combine) == 40 and not any(kw["add_residual_once"] for kw in combine)
    assert all(pk.categories[kw["output"].name] == "nvshmem_tensor" for kw in combine)  # the allreduce reads it
    pack, unpack = calls["v41_argmax_slots_layer"]
    assert pack["pack"] and not unpack["pack"]
    assert (pack["world"], pack["rank"], pack["vocab_lo"]) == (8, 3, 3 * 16160)
    assert pk.categories[pack["args"][2].name] == "nvshmem_tensor"
    (partial,) = calls["argmax_partial_layer"]
    assert partial["vocab_size"] == 16160


def test_the_world_1_plan_has_no_collective_and_a_collective_needs_its_shard() -> None:
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.builders.tp_shard import tp_shard

    plan = build_v41_graph(FULL, seq_len=2048, max_new=256)
    assert not any(kernel == "nvshmem_tile_allreduce" for _, kernel, _ in wire.resolve(plan))
    rank = tp_shard(plan, 0, 8, config=FULL).plan
    op = next(op for op in rank.ops if op.name == "allreduce")
    w = wire._Wiring(_RankRecorder(), None, None, rank, {}, {})
    with pytest.raises(wire.WiringError, match="is a collective; it needs the rank's shard"):
        REGISTRARS[kernel_of(op)](w, op)


def test_the_argmax_slot_task_has_a_header_a_tasktype_a_native_branch_and_a_layer_method() -> None:
    patch = (ROOT / "scripts/mirage-native-patches/0006-v41-argmax-slots-task.patch").read_text()
    task_type = "TASK_V41_ARGMAX_SLOTS_SM90"
    assert '+  } else if (name == "v41_argmax_slots_sm90") {' in patch
    assert "+int TaskRegister::register_v41_argmax_slots_sm90_task(" in patch
    assert f'+  task_type_to_name[{task_type}] = "{task_type}";' in patch and f"+  {task_type} = 178," in patch
    assert "kernel::v41_argmax_slot_pack_hopper_impl<" in patch and "kernel::v41_argmax_slot_unpack_hopper_impl<" in patch
    assert f"  {task_type} = 178," in (RUNTIME / "include/mirage/persistent_kernel/runtime_header.h").read_text()
    assert '#include "tasks/hopper/v41_argmax_slots_hopper.cuh"' in (RUNTIME / "tasks/hopper/task_header.cuh").read_text()
    header = (RUNTIME / "tasks/hopper/v41_argmax_slots_hopper.cuh").read_text()
    assert "v41_argmax_slot_pack_hopper_impl(" in header and "v41_argmax_slot_unpack_hopper_impl(" in header
    assert 'self._v41_task("v41_argmax_slots_sm90",' in (RUNTIME / "persistent_kernel.py").read_text()

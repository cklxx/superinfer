"""CPU checks of the V4.1 schedule and its buffer/kernel contracts.

These checks validate the plan description; they do not compile or execute CUDA.
Checkpoint dimensions and routing choices are always read from its config.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from third_party.mirage_mpk.builders import v41_moe
from third_party.mirage_mpk.builders.v41_moe import MoEPlan, build_moe_block

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"


@pytest.fixture
def checkpoint() -> dict[str, Any]:
    return json.loads(CONFIG.read_text())


@pytest.fixture
def small_config(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """A different valid model catches accidental checkpoint constants."""
    config = copy.deepcopy(checkpoint["text_config"])
    config.update(
        hidden_size=128,
        num_hidden_layers=3,
        n_dense_layers=1,
        n_routed_experts=16,
        num_experts_per_tok=3,
        moe_intermediate_size=64,
        n_shared_experts=2,
    )
    return config


def _tensors(plan: MoEPlan) -> dict[str, v41_moe.Tensor]:
    tensors = {tensor.name: tensor for tensor in plan.tensors}
    assert len(tensors) == len(plan.tensors), "tensor names must be unique"
    return tensors


def _assert_dag(plan: MoEPlan) -> None:
    """Every consumer waits for its producer, and views share existing storage."""
    tensors = _tensors(plan)
    ops = {op.name: op for op in plan.ops}
    assert len(ops) == len(plan.ops), "operation names must be unique"
    producer = {}
    for op in plan.ops:
        assert op.inputs and op.outputs
        for output in op.outputs:
            assert output not in producer, "each buffer has exactly one producer"
            producer[output] = op.name
    completed = set()
    for op in plan.ops:
        assert all(name in tensors for name in (*op.inputs, *op.outputs))
        dependencies = {producer[name] for name in op.inputs if name in producer}
        assert set(op.depends_on) == dependencies
        assert dependencies <= completed, "the operation list must be topological"
        assert all(ops[name].layer == op.layer for name in dependencies)
        assert all(ops[name].token_start == op.token_start for name in dependencies)
        assert len(op.block) == len(op.grid) == 3
        assert all(dimension > 0 for dimension in op.block)
        if op.execution == "view":
            assert op.grid == (0, 0, 0)
            for output in op.outputs:
                assert tensors[output].alias_of in op.inputs
        else:
            assert op.execution == "task"
            assert all(dimension > 0 for dimension in op.grid)
        completed.add(op.name)
    for tensor in tensors.values():
        assert all(size > 0 for size in tensor.shape)
        if tensor.alias_of:
            source = tensors[tensor.alias_of]
            assert tensor.shape == source.shape
            assert tensor.dtype == source.dtype
            assert tensor.nbytes == 0
        if tensor.role == "weight":
            assert tensor.name not in producer


def _assert_chunk_shapes(plan: MoEPlan, layer: int, start: int, config: dict[str, Any]) -> None:
    """Check the mathematical routing/MLP interfaces independently of names."""
    tensors = _tensors(plan)
    chunk = {op.kind: op for op in plan.ops if op.layer == layer and op.token_start == start}
    h = config["hidden_size"]
    e = config["n_routed_experts"]
    k = config["num_experts_per_tok"]
    width = config["moe_intermediate_size"]
    rows = chunk["router_gemm"].tokens

    def shapes(names: tuple[str, ...]) -> list[tuple[int, ...]]:
        return [tensors[name].shape for name in names]

    router = chunk["router_gemm"]
    assert shapes(router.inputs) == [(rows, h), (e, h)]
    assert shapes(router.outputs) == [(rows, e)]
    assert not router.depends_on
    gate = chunk["gate"]
    assert gate.inputs == router.outputs
    assert shapes(gate.outputs) == [(rows, e)]
    assert tensors[gate.outputs[0]].dtype == "float32"
    assert gate.parameters["scoring_func"] == config["scoring_func"]
    topk = chunk["topk"]
    assert topk.inputs[0] == gate.outputs[0]
    assert shapes(topk.outputs) == [(rows, k), (rows, k)]
    assert [tensors[name].dtype for name in topk.outputs] == ["int32", "float32"]
    assert topk.parameters["k"] == k
    assert topk.parameters["normalize"] == config["norm_topk_prob"]
    assert topk.parameters["scale"] == config.get("routed_scaling_factor", 1.0)
    has_bias = config.get("topk_method", "greedy") == "noaux_tc"
    assert topk.parameters["correction_bias"] == has_bias
    if has_bias:
        assert shapes(topk.inputs[1:]) == [(e,)]
        assert tensors[topk.inputs[1]].dtype == "float32"
    else:
        assert len(topk.inputs) == 1

    permute = chunk["permute"]
    assert permute.inputs == topk.outputs[:1]
    # The grouped kernel uses an expert-major one-based slot map, plus a
    # compact active-expert list whose last element is the active count.
    assert shapes(permute.outputs) == [(e, rows), (e + 1,), (e,)]
    assert all(tensors[name].dtype == "int32" for name in permute.outputs)
    up = chunk["grouped_gate_up_gemm"]
    assert up.inputs[0] == router.inputs[0]
    assert shapes(up.inputs[:2]) == [(rows, h), (e, 2 * width, h)]
    assert up.inputs[2:] == permute.outputs[:2]
    assert shapes(up.outputs) == [(rows, k, 2 * width)]
    activation = chunk["expert_swiglu"]
    assert activation.inputs == up.outputs
    assert shapes(activation.outputs) == [(rows, k, width)]
    assert activation.parameters["limit"] == (config.get("swiglu_limit") or 0.0)
    down = chunk["grouped_down_gemm"]
    assert down.inputs[0] == activation.outputs[0]
    assert shapes(down.inputs[:2]) == [(rows, k, width), (e, h, width)]
    assert down.inputs[2:] == permute.outputs[:2]
    assert shapes(down.outputs) == [(rows, k, h)]
    unpermute = chunk["unpermute"]
    assert unpermute.inputs == down.outputs
    assert shapes(unpermute.outputs) == [(rows, k, h)]
    assert tensors[unpermute.outputs[0]].alias_of == down.outputs[0]
    combine = chunk["weighted_combine"]
    assert combine.inputs[:2] == (unpermute.outputs[0], topk.outputs[1])
    assert shapes(combine.outputs) == [(rows, h)]
    assert combine.parameters["NUM_TOPK"] == k

    shared_width = config["n_shared_experts"] * width
    shared_ops = {kind for kind in chunk if kind.startswith("shared_")}
    if shared_width:
        assert shared_ops == {"shared_gate_up_gemm", "shared_swiglu", "shared_down_gemm"}
        shared_up = chunk["shared_gate_up_gemm"]
        assert shared_up.inputs[0] == router.inputs[0]
        assert shapes(shared_up.inputs) == [(rows, h), (2 * shared_width, h)]
        assert not shared_up.depends_on
        assert shapes(shared_up.outputs) == [(rows, 2 * shared_width)]
        shared_act = chunk["shared_swiglu"]
        assert shared_act.inputs == shared_up.outputs
        assert shapes(shared_act.outputs) == [(rows, shared_width)]
        shared_down = chunk["shared_down_gemm"]
        assert shared_down.inputs[0] == shared_act.outputs[0]
        assert shapes(shared_down.inputs) == [(rows, shared_width), (h, shared_width)]
        assert shapes(shared_down.outputs) == [(rows, h)]
        assert combine.inputs[2:] == shared_down.outputs
        assert shared_down.name in combine.depends_on
    else:
        assert not shared_ops
        # The native task ABI always binds a residual-shaped third input.
        # With task_params[0] == 0 codegen passes nullptr instead of reading it.
        assert combine.inputs[2:] == router.inputs[:1]
    assert combine.parameters["shared_add"] == bool(shared_width)
    assert combine.parameters["task_params"] == [int(bool(shared_width))]


@pytest.mark.parametrize("tokens", [1, 8, 32, 128])
def test_checkpoint_builds_config_driven_complete_layer_dags(checkpoint: dict[str, Any], tokens: int) -> None:
    original = copy.deepcopy(checkpoint)
    config = checkpoint["text_config"]
    plan = build_moe_block(checkpoint, tokens=tokens, dtype=checkpoint["dtype"])
    assert isinstance(plan, MoEPlan) and dataclasses.is_dataclass(plan)
    assert checkpoint == original
    for field in (
        "hidden_size",
        "num_hidden_layers",
        "n_routed_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "n_shared_experts",
        "scoring_func",
        "norm_topk_prob",
    ):
        assert getattr(plan.config, field) == config[field]
    dense_layers = config.get("n_dense_layers", 0)
    assert plan.config.n_dense_layers == dense_layers
    layers = set(range(dense_layers, config["num_hidden_layers"]))
    assert {op.layer for op in plan.ops} == layers
    assert set(plan.rows_per_expert) == layers
    assert plan.tokens == tokens
    _assert_dag(plan)
    for layer in layers:
        starts = sorted(op.token_start for op in plan.ops if op.layer == layer and op.kind == "router_gemm")
        assert starts == list(range(0, tokens, 16))
        for start in starts:
            _assert_chunk_shapes(plan, layer, start, config)


@pytest.mark.parametrize("tokens", [1, 15, 16, 17, 31, 33, 127, 129])
def test_chunks_cover_every_token_once_and_respect_vendored_batch_limit(small_config: dict[str, Any], tokens: int) -> None:
    plan = build_moe_block(small_config, tokens=tokens, dtype="bf16")
    assert plan.dtype == "bfloat16"
    for layer in plan.rows_per_expert:
        routers = [op for op in plan.ops if op.layer == layer and op.kind == "router_gemm"]
        coverage = []
        for router in routers:
            assert 1 <= router.tokens <= 16
            coverage.extend(range(router.token_start, router.token_start + router.tokens))
            _assert_chunk_shapes(plan, layer, router.token_start, small_config)
        assert coverage == list(range(tokens))
    _assert_dag(plan)


@pytest.mark.parametrize("dense", [0, 1, 3])
@pytest.mark.parametrize("shared", [0, 1, 3])
def test_dense_prefix_and_shared_expert_width_are_configuration_choices(small_config: dict[str, Any], dense: int, shared: int) -> None:
    small_config.update(n_dense_layers=dense, n_shared_experts=shared)
    plan = build_moe_block(small_config, tokens=17, dtype="bf16")
    assert set(plan.rows_per_expert) == set(range(dense, small_config["num_hidden_layers"]))
    assert {op.layer for op in plan.ops} == set(plan.rows_per_expert)
    for layer in plan.rows_per_expert:
        _assert_chunk_shapes(plan, layer, 0, small_config)
        _assert_chunk_shapes(plan, layer, 16, small_config)
    if dense == small_config["num_hidden_layers"]:
        assert plan.ops == plan.tensors == ()
        assert plan.weight_bytes == plan.activation_bytes == 0


@pytest.mark.parametrize("scoring", ["sigmoid", "softmax", "sqrtsoftplus"])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("method", ["greedy", "noaux_tc"])
def test_gate_and_selection_options_reach_task_parameters(small_config: dict[str, Any], scoring: str, normalize: bool, method: str) -> None:
    small_config.update(scoring_func=scoring, norm_topk_prob=normalize, topk_method=method)
    plan = build_moe_block(small_config, tokens=8, dtype="bf16")
    _assert_chunk_shapes(plan, small_config["n_dense_layers"], 0, small_config)


def test_flat_nested_and_validated_configs_build_the_same_plan(small_config: dict[str, Any]) -> None:
    flat = build_moe_block(small_config, tokens=17, dtype="bfloat16")
    nested = build_moe_block({"text_config": small_config}, tokens=17, dtype="bf16")
    validated = build_moe_block(flat.config, tokens=17, dtype="bf16")
    assert flat == nested == validated
    encoded = json.loads(json.dumps(flat.to_dict()))
    assert encoded["weight_bytes"] == flat.weight_bytes
    assert len(encoded["ops"]) == len(flat.ops)


def test_absent_dense_prefix_means_all_backbone_layers(small_config: dict[str, Any]) -> None:
    small_config.pop("n_dense_layers")
    plan = build_moe_block(small_config, tokens=1, dtype="bf16")
    assert set(plan.rows_per_expert) == set(range(small_config["num_hidden_layers"]))


@pytest.mark.parametrize("tokens", [1, 17, 128])
def test_histograms_describe_runtime_counts_and_point_to_permutation_producers(small_config: dict[str, Any], tokens: int) -> None:
    plan = build_moe_block(small_config, tokens=tokens, dtype="bf16")
    tensors = _tensors(plan)
    for layer, histogram in plan.rows_per_expert.items():
        assert histogram.counts is None, "routing counts are unknowable without token values and weights"
        assert histogram.experts == small_config["n_routed_experts"]
        assert histogram.total_rows == tokens * small_config["num_experts_per_tok"]
        assert histogram.max_rows_per_expert == tokens
        producers = [op for op in plan.ops if op.layer == layer and op.kind == "permute"]
        assert len(histogram.chunk_histograms) == len(producers)
        for name, op in zip(histogram.chunk_histograms, producers, strict=True):
            assert name in op.outputs
            assert tensors[name].shape == (histogram.experts,)
            assert tensors[name].dtype == "int32"


@pytest.mark.parametrize("shared", [0, 2])
@pytest.mark.parametrize("method", ["greedy", "noaux_tc"])
@pytest.mark.parametrize("tokens", [1, 16, 17, 128])
def test_byte_accounting_counts_resident_weights_buffers_and_views(
    small_config: dict[str, Any], shared: int, method: str, tokens: int
) -> None:
    small_config.update(n_shared_experts=shared, topk_method=method)
    plan = build_moe_block(small_config, tokens=tokens, dtype="bf16")
    h, e, k, width = (small_config[key] for key in ("hidden_size", "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size"))
    layers = small_config["num_hidden_layers"] - small_config["n_dense_layers"]
    # One router, gate/up/down for each expert, widened shared MLP, and the
    # unquantized FP32 selection correction bias when noaux_tc is requested.
    weights_per_layer = 2 * (e * h + 3 * (e + shared) * h * width)
    weights_per_layer += 4 * e if method == "noaux_tc" else 0
    assert plan.weight_bytes == layers * weights_per_layer
    # BF16 token/input/output and MLP buffers; FP32 gate/weights; int32
    # selections and expert-major routes; one histogram and active list/chunk.
    token_bf16_elements = h * (k + 2 + bool(shared)) + e + 3 * width * (k + shared)
    token_32bit_elements = 2 * (e + k)
    chunk_32bit_elements = 2 * e + 1
    expected_activations = layers * (
        tokens * (2 * token_bf16_elements + 4 * token_32bit_elements) + math.ceil(tokens / 16) * 4 * chunk_32bit_elements
    )
    assert plan.activation_bytes == expected_activations
    totals = {"weight": 0, "activation": 0}
    for tensor in plan.tensors:
        physical_size = (
            0
            if tensor.alias_of
            else math.prod(tensor.shape)
            * {
                "bfloat16": 2,
                "float32": 4,
                "int32": 4,
            }[tensor.dtype]
        )
        assert tensor.nbytes == physical_size
        totals[tensor.role] += physical_size
    assert totals == {"weight": plan.weight_bytes, "activation": plan.activation_bytes}


def test_every_task_kernel_has_a_real_source_and_linear_choices_are_cited(small_config: dict[str, Any]) -> None:
    plan = build_moe_block(small_config, tokens=17, dtype="bf16")
    for kernel in {op.kernel for op in plan.ops}:
        path, separator, line = kernel.source.rpartition(":")
        path = path if separator else kernel.source
        source = (ROOT / path).read_text()
        assert kernel.symbol in source
        if separator:
            assert line.isdecimal()
            # Declarations may put the function name on the next line.
            declaration = "\n".join(source.splitlines()[int(line) - 1 : int(line) + 2])
            assert kernel.symbol in declaration
    expected = {
        "router_gemm": ("linear_swapAB_hopper.cuh", "linear_swapAB_kernel_hopper"),
        "shared_gate_up_gemm": ("linear_swapAB_hopper.cuh", "linear_swapAB_kernel_hopper"),
        "shared_down_gemm": ("linear_swapAB_hopper.cuh", "linear_swapAB_kernel_hopper"),
        "grouped_gate_up_gemm": ("moe_linear_swapAB_hopper.cuh", "moe_linear_sm90_task_impl"),
        "grouped_down_gemm": ("moe_linear_swapAB_hopper.cuh", "moe_linear_sm90_task_impl"),
    }
    for op in plan.ops:
        if op.kind in expected:
            filename, symbol = expected[op.kind]
            assert Path(op.kernel.source.rsplit(":", 1)[0]).name == filename
            assert op.kernel.symbol == symbol
            citation = op.kernel.source.removeprefix("third_party/mirage_mpk/")
            assert citation in v41_moe.__doc__


@pytest.fixture(scope="module")
def native_registrations() -> dict[str, Callable[..., None]]:
    """Run only binding methods, with no Mirage extension or CUDA imports.

    Recording the actual vendored methods makes their operand order, maps,
    loop dimensions and registered task names an independent plan ABI oracle.
    """
    path = ROOT / "third_party/mirage_mpk/python/mirage/mpk/persistent_kernel.py"
    names = {"linear_layer", "moe_w13_linear_layer", "moe_w2_linear_layer", "moe_mul_sum_add_layer"}
    module = ast.parse(path.read_text())
    methods = [node for node in ast.walk(module) if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {method.name for method in methods} == names

    class RecordedGraph:
        def __init__(self, launch: tuple[tuple[int, int, int], tuple[int, int, int], int, int]) -> None:
            self.launch = launch
            self.bindings = []

        def new_input(self, tensor: SimpleNamespace, input_map: tuple[int, int, int], forloop_dim: int, store_in_dmem: bool) -> None:
            self.bindings.append(v41_moe.ThreadblockBinding(tensor.name, input_map, forloop_dim, store_in_dmem))

    namespace = {"TBGraph": RecordedGraph, "CyTBGraph": lambda *args: args}
    extracted = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods], type_ignores=[]
    )
    exec(compile(ast.fix_missing_locations(extracted), str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


@pytest.mark.parametrize("shared", [0, 2])
@pytest.mark.parametrize("tokens", [1, 17, 128])
def test_native_task_bindings_match_vendored_registration(
    small_config: dict[str, Any], native_registrations: dict[str, Callable[..., None]], shared: int, tokens: int
) -> None:
    small_config["n_shared_experts"] = shared
    plan = build_moe_block(small_config, tokens=tokens, dtype="bf16")
    tensors = _tensors(plan)
    methods = {
        "linear_swapAB_hopper": "linear_layer",
        "moe_w13_linear_sm90": "moe_w13_linear_layer",
        "moe_w2_linear_sm90": "moe_w2_linear_layer",
        "moe_mul_sum_add_sm100": "moe_mul_sum_add_layer",
    }
    for op in plan.ops:
        if op.execution == "view" or op.kernel.task not in methods:
            continue
        recorded = {}

        def customized(operands: list[SimpleNamespace], graph: object) -> None:
            recorded.update(operands=tuple(tensor.name for tensor in operands), graph=graph)

        def register_task(graph: object, task: str, params: Sequence[int] = ()) -> None:
            assert graph is recorded["graph"]
            recorded.update(task=task, params=list(params))

        # The native helper's non-root-rank mode exercises its existing
        # nullable-residual switch; this does not imply a distributed plan.
        target = SimpleNamespace(
            target_cc=90,
            world_size=1 if shared else 2,
            mpi_rank=0 if shared else 1,
            kn_graph=SimpleNamespace(customized=customized, register_task=register_task),
        )
        operands = [
            SimpleNamespace(name=name, num_dims=len(tensors[name].shape), dim=tensors[name].shape.__getitem__)
            for name in (*op.inputs, *op.outputs)
        ]
        native_registrations[methods[op.kernel.task]](target, *operands, op.grid, op.block)
        assert recorded["operands"] == op.inputs + op.outputs
        assert recorded["graph"].launch == (op.grid, op.block, 1, 64)
        assert tuple(recorded["graph"].bindings) == op.bindings
        assert recorded["task"] == op.kernel.task
        assert recorded["params"] == op.parameters.get("task_params", [])


@pytest.mark.parametrize("tokens", [1, 8, 32, 128])
@pytest.mark.parametrize("experts", [8, 24, 72, 96, 384])
def test_threadblock_partitions_cover_legal_kernel_shapes(small_config: dict[str, Any], tokens: int, experts: int) -> None:
    small_config["n_routed_experts"] = experts
    plan = build_moe_block(small_config, tokens=tokens, dtype="bf16")
    tensors = _tensors(plan)
    for op in plan.ops:
        if op.execution == "view":
            assert not op.bindings
            continue
        assert tuple(binding.tensor for binding in op.bindings) == op.inputs + op.outputs
        partitions = []
        for binding in op.bindings:
            shape = list(tensors[binding.tensor].shape)
            assert binding.store_in_dmem
            assert -1 <= binding.forloop_dim < len(shape)
            mapped = [dimension for dimension in binding.input_map if dimension != -1]
            assert len(set(mapped)) == len(mapped)
            for grid_axis, tensor_axis in enumerate(binding.input_map):
                if tensor_axis != -1:
                    assert 0 <= tensor_axis < len(shape)
                    assert shape[tensor_axis] % op.grid[grid_axis] == 0
                    shape[tensor_axis] //= op.grid[grid_axis]
            partitions.append(tuple(shape))
        if op.kind in ("router_gemm", "shared_gate_up_gemm", "shared_down_gemm"):
            x, weight, output = partitions
            assert x[0] == output[0] == op.tokens <= 16
            assert x[1] == weight[1] == op.parameters["reduction_size"]
            assert weight[0] == output[1] == op.parameters["output_size"]
            assert weight[0] % 8 == 0  # 16-byte BF16 TMA alignment.
            # One output atom avoids reusing shared TMA-store source buffers
            # inside swapAB, independent of codegen's pipeline-stage count.
            assert weight[0] in (8, 16, 32, 64)
            assert op.grid[0] * weight[0] == tensors[op.outputs[0]].shape[-1]
            assert op.block == (256, 1, 1)
        elif op.kind in ("grouped_gate_up_gemm", "grouped_down_gemm"):
            x, weight, routes, mask, output = partitions
            assert x[0] == output[0] == op.parameters["BATCH_SIZE"] <= 16
            assert x[-1] == weight[-1] == op.parameters["reduction_size"]
            assert weight[1] == output[-1] == op.parameters["OUTPUT_SIZE"] == 64
            assert routes == (experts, op.tokens) and mask == (experts + 1,)
            assert output[1] == op.parameters["NUM_TOPK"]
            assert op.parameters["OUTPUT_STRIDE"] == tensors[op.outputs[0]].shape[-1]
            assert op.grid[0] == op.grid[2] == 1
            assert op.block == (256, 1, 1)
        elif op.kind in ("gate", "topk"):
            assert op.grid == (op.tokens, 1, 1)
            assert partitions[0] == (1, experts)
            assert all(shape[0] == 1 for shape in partitions[-len(op.outputs) :])
        else:
            # Chunk-wide helper pointers must not be redundantly dispatched.
            assert op.grid == (1, 1, 1)


@pytest.mark.parametrize("tokens", [0, -1, True, 1.5, "8", None])
def test_rejects_invalid_token_counts(small_config: dict[str, Any], tokens: object) -> None:
    with pytest.raises(ValueError, match="tokens"):
        build_moe_block(small_config, tokens=tokens, dtype="bf16")


@pytest.mark.parametrize("dtype", ["float16", "float32", "fp8", "int8", "", None])
def test_rejects_storage_types_unsupported_by_vendored_swapab(small_config: dict[str, Any], dtype: str | None) -> None:
    with pytest.raises(ValueError, match="bfloat16"):
        build_moe_block(small_config, tokens=1, dtype=dtype)


@pytest.mark.parametrize(
    "field",
    [
        "hidden_size",
        "num_hidden_layers",
        "n_routed_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "n_shared_experts",
        "scoring_func",
        "norm_topk_prob",
    ],
)
def test_missing_required_configuration_is_not_filled_with_checkpoint_constants(small_config: dict[str, Any], field: str) -> None:
    small_config.pop(field)
    with pytest.raises(ValueError, match=field):
        build_moe_block(small_config, tokens=1, dtype="bf16")


@pytest.mark.parametrize(
    "overrides",
    [
        {"hidden_size": 0},
        {"hidden_size": 65},
        {"moe_intermediate_size": 63},
        {"num_hidden_layers": False},
        {"n_dense_layers": -1},
        {"n_dense_layers": 4},
        {"n_routed_experts": 7},
        {"n_routed_experts": 0},
        {"num_experts_per_tok": 17},
        {"num_experts_per_tok": 0},
        {"n_shared_experts": -1},
        {"n_shared_experts": 0.5},
        {"scoring_func": "relu"},
        {"norm_topk_prob": 1},
        {"topk_method": "group_limited_greedy"},
        {"n_group": 2},
        {"topk_group": 2},
        {"hidden_act": "gelu"},
        {"routed_scaling_factor": float("nan")},
        {"routed_scaling_factor": float("inf")},
        {"routed_scaling_factor": 0},
        {"routed_scaling_factor": True},
        {"swiglu_limit": -1},
        {"swiglu_limit": float("inf")},
    ],
)
def test_rejects_invalid_or_unsupported_model_contracts(small_config: dict[str, Any], overrides: dict[str, Any]) -> None:
    small_config.update(overrides)
    with pytest.raises(ValueError):
        build_moe_block(small_config, tokens=1, dtype="bf16")


@pytest.mark.parametrize("config", [None, [], {"text_config": []}, {"text_config": None}])
def test_rejects_non_mapping_configs(config: object) -> None:
    with pytest.raises(ValueError, match="mapping"):
        build_moe_block(config, tokens=1, dtype="bf16")


@pytest.mark.parametrize("config", [None, [], {"text_config": []}, {"dtype": "bfloat16", "text_config": None}])
def test_cli_reports_invalid_config_before_inferring_dtype(
    config: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr("sys.argv", ["v41_moe", "--config", str(path), "--tokens", "1", "--print-plan"])
    with pytest.raises(SystemExit) as error:
        v41_moe.main()
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err and "mapping" in captured.err

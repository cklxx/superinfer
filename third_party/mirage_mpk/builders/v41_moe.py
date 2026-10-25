"""CPU-buildable V4.1 MoE task DAG, independent of the model builder.

Kernel choices (paths relative to third_party/mirage_mpk):
* include/mirage/persistent_kernel/tasks/hopper/linear_swapAB_hopper.cuh:45,
  linear_swapAB_kernel_hopper; the Qwen3 linear_layer binding is in
  python/mirage/mpk/persistent_kernel.py:2445. Its batch limit is 16 (:72),
  and its MMA/epilogue are BF16 (:301, :351), regardless of template T.
* include/mirage/persistent_kernel/tasks/hopper/moe_linear_swapAB_hopper.cuh:97,
  moe_linear_sm90_task_impl; w13/w2 bindings are in
  python/mirage/mpk/persistent_kernel.py:2077/:2326. It gathers using an
  expert-major slot map (:418) and scatters to token/slot order (:562).
* include/mirage/persistent_kernel/tasks/blackwell/mul_sum_add_sm100.cuh:26,
  mul_sum_add_sm100_task_impl is ordinary CUDA scalar arithmetic, despite its
  name; it accepts FP32 weights and a nullable shared-output pointer.

The DAG names tensors, dependencies, launches, operand partitions and device
tasks. ``bindings`` follow TBGraph.new_input(tensor, input_map, forloop_dim,
store_in_dmem), including outputs, with CyTBGraph's forloop_range=1. Local
helpers receive pointers to those partitions and the named scalar parameters;
top-k receives nullptr for bias when correction_bias is false. Existing task
names use the vendored bindings. The consuming builder registers custom helper
tasks and supplies tensor/TMA storage; the native Mirage extension and codegen
are not included in this vendor snapshot. No GPU validation is claimed. The
NumPy reference uses float64 and does not emulate BF16 MMA.
In particular the existing swapAB router writes BF16, whereas DeepInfer's V4.1
router requests FP32 output; this plan does not establish precision parity.
The requested final weighted combine also applies routing weights after W2;
native V4.1 weights activations before its BF16/FP8 cast and W2
(deepinfer/model_executor/models/v4_modules/mlp.py:439-459), so these paths
need not agree under finite-precision arithmetic.

Weights are the unquantized BF16 resident tensors required by these kernels,
not the checkpoint's compressed FP4/FP8 storage. Activation bytes count all
named buffers without reuse, including independent layer inputs and routing
scratch, excluding views and kernel shared memory. Rows per expert cannot be
known from config alone: each histogram records its runtime producers and
capacity, never a fabricated balanced distribution.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

_TASKS = "third_party/mirage_mpk/include/mirage/persistent_kernel/tasks/"
_HELPERS = "third_party/mirage_mpk/builders/v41_moe_tasks.cuh"


@dataclass(frozen=True)
class Kernel:
    symbol: str
    source: str
    task: str


LINEAR = Kernel("linear_swapAB_kernel_hopper", _TASKS + "hopper/linear_swapAB_hopper.cuh:45", "linear_swapAB_hopper")
GROUPED = Kernel("moe_linear_sm90_task_impl", _TASKS + "hopper/moe_linear_swapAB_hopper.cuh:97", "moe_w13_linear_sm90")
GROUPED_DOWN = Kernel(GROUPED.symbol, GROUPED.source, "moe_w2_linear_sm90")
COMBINE = Kernel("mul_sum_add_sm100_task_impl", _TASKS + "blackwell/mul_sum_add_sm100.cuh:26", "moe_mul_sum_add_sm100")


@dataclass(frozen=True)
class MoEConfig:
    hidden_size: int
    num_hidden_layers: int
    n_dense_layers: int
    n_routed_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    n_shared_experts: int
    scoring_func: str
    norm_topk_prob: bool
    routed_scaling_factor: float
    topk_method: str
    swiglu_limit: float | None


def _integer(name: str, value: Any, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _config(cfg: Mapping[str, Any] | MoEConfig) -> MoEConfig:
    if isinstance(cfg, MoEConfig):
        cfg = asdict(cfg)
    if not isinstance(cfg, Mapping):
        raise ValueError("cfg must be a mapping or MoEConfig")
    text = cfg.get("text_config", cfg)
    if not isinstance(text, Mapping):
        raise ValueError("text_config must be a mapping")
    values = {}
    for name in ("hidden_size", "num_hidden_layers", "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size"):
        if name not in text:
            raise ValueError(f"missing config field: {name}")
        values[name] = _integer(name, text[name])
    # The checked-in V4.1 config has no dense prefix. The native builder creates
    # MoeDecoderBlockHC for every layer (v4_modules/builder.py:63, :106).
    values["n_dense_layers"] = _integer("n_dense_layers", text.get("n_dense_layers", 0), 0)
    if "n_shared_experts" not in text:
        raise ValueError("missing config field: n_shared_experts")
    values["n_shared_experts"] = _integer("n_shared_experts", text["n_shared_experts"], 0)
    if values["n_dense_layers"] > values["num_hidden_layers"]:
        raise ValueError("n_dense_layers exceeds num_hidden_layers")
    if values["num_experts_per_tok"] > values["n_routed_experts"]:
        raise ValueError("num_experts_per_tok exceeds n_routed_experts")
    scoring = text.get("scoring_func")
    if scoring not in ("sigmoid", "softmax", "sqrtsoftplus"):
        raise ValueError(f"unsupported scoring_func: {scoring!r}")
    normalize = text.get("norm_topk_prob")
    if not isinstance(normalize, bool):
        raise ValueError("norm_topk_prob must be a boolean")
    method = text.get("topk_method", "greedy")
    if method not in ("greedy", "noaux_tc"):
        raise ValueError(f"unsupported topk_method: {method!r}")
    # Group-limited routing needs another selection stage; never ignore it.
    if text.get("n_group", 1) != 1 or text.get("topk_group", 1) != 1:
        raise ValueError("group-limited routing is not supported")
    scale = text.get("routed_scaling_factor", 1.0)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("routed_scaling_factor must be finite and positive")
    limit = text.get("swiglu_limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0):
        raise ValueError("swiglu_limit must be finite and positive or None")
    if text.get("hidden_act", "silu") != "silu":
        raise ValueError("only silu gated experts are supported")
    return MoEConfig(
        **values, scoring_func=scoring, norm_topk_prob=normalize, routed_scaling_factor=float(scale), topk_method=method, swiglu_limit=limit
    )


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: str
    role: str
    alias_of: str | None = None

    @property
    def nbytes(self) -> int:
        return 0 if self.alias_of else math.prod(self.shape) * {"bfloat16": 2, "float32": 4, "int32": 4}[self.dtype]


@dataclass(frozen=True)
class ThreadblockBinding:
    """An operand's partition for Mirage TBGraph.new_input, in call order."""

    tensor: str
    input_map: tuple[int, int, int]
    forloop_dim: int = -1
    store_in_dmem: bool = True


@dataclass(frozen=True)
class MoEOp:
    name: str
    kind: str
    layer: int
    token_start: int
    tokens: int
    kernel: Kernel
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    depends_on: tuple[str, ...]
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    parameters: dict[str, Any]
    bindings: tuple[ThreadblockBinding, ...]
    execution: str = "task"


@dataclass(frozen=True)
class ExpertHistogram:
    experts: int
    total_rows: int
    max_rows_per_expert: int
    chunk_histograms: tuple[str, ...]
    counts: tuple[int, ...] | None = None


@dataclass(frozen=True)
class MoEPlan:
    config: MoEConfig
    tokens: int
    dtype: str
    ops: tuple[MoEOp, ...]
    tensors: tuple[Tensor, ...]
    rows_per_expert: dict[int, ExpertHistogram]
    weight_bytes: int
    activation_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def register_moe_plan(
    plan: MoEPlan,
    tensors: Mapping[str, Any],
    *,
    kn_graph: Any,
    new_threadblock_graph: Callable[[tuple[int, int, int], tuple[int, int, int]], Any],
    register_helper: Callable[[Any, MoEOp], None],
) -> tuple[Any, ...]:
    """Register this DAG using builder-owned Mirage tensors and graph factories.

    ``tensors`` supplies every non-view buffer, including externally populated
    inputs and weights. Views reuse the same DTensor so native dependency
    tracking sees the grouped-down producer through the unpermute alias.
    ``new_threadblock_graph(grid, block)`` must return
    ``TBGraph(CyTBGraph(grid, block, 1, 64))``. For custom helpers, the required
    ``register_helper(tb_graph, op)`` callback installs the helper device call
    using ``op.kernel`` and ``op.parameters`` in the consuming code generator.
    This snapshot does not contain Mirage's native extension/code generator;
    the callback must supply that integration, including nullptr top-k bias
    for greedy routing. Merely registering an unknown task name is insufficient.

    Validate bindings before mutating the graph, then return the real task
    graphs in dependency order. Zero-copy views do not create device tasks.
    """
    if not callable(new_threadblock_graph) or not callable(register_helper):
        raise ValueError("new_threadblock_graph and register_helper must be callable")
    missing = [tensor.name for tensor in plan.tensors if not tensor.alias_of and tensor.name not in tensors]
    if missing:
        raise ValueError(f"missing plan tensors: {', '.join(missing)}")
    bound = dict(tensors)
    for tensor in plan.tensors:
        if tensor.alias_of:
            source = bound[tensor.alias_of]
            if tensor.name in bound and bound[tensor.name] is not source:
                raise ValueError(f"view {tensor.name} must share DTensor {tensor.alias_of}")
            bound[tensor.name] = source

    graphs = []
    for op in plan.ops:
        if op.execution == "view":
            continue
        tb_graph = new_threadblock_graph(op.grid, op.block)
        operands = []
        for binding in op.bindings:
            operand = bound[binding.tensor]
            tb_graph.new_input(operand, binding.input_map, binding.forloop_dim, binding.store_in_dmem)
            operands.append(operand)
        kn_graph.customized(operands, tb_graph)
        if op.kernel.source == _HELPERS:
            register_helper(tb_graph, op)
        else:
            kn_graph.register_task(tb_graph, op.kernel.task, op.parameters.get("task_params", []))
        graphs.append(tb_graph)
    return tuple(graphs)


def build_moe_block(cfg: Mapping[str, Any] | MoEConfig, *, tokens: int, dtype: str) -> MoEPlan:
    """Describe every non-dense backbone MoE layer; layer inputs are independent.

    Each task chunk uses at most 16 rows. ``permute`` constructs the vendored
    grouped kernel's expert-major routing metadata; gather/scatter are fused
    inside that kernel, so ``unpermute`` is an explicit zero-copy view. W13 is
    gate/up concatenation, followed by V4.1 SwiGLU and grouped W2. The shared
    MLP widens its intermediate dimension by n_shared_experts and is added
    once, without routing weights. Attention, residuals and DFlash are outside
    this block. Only the current text routing correction bias is resident.
    """
    conf = _config(cfg)
    tokens = _integer("tokens", tokens)
    if dtype not in ("bfloat16", "bf16"):
        raise ValueError("vendored swapAB requires bfloat16 (bf16)")
    dtype = "bfloat16"
    h, e, k, width = conf.hidden_size, conf.n_routed_experts, conf.num_experts_per_tok, conf.moe_intermediate_size
    if h % 64 or width % 64:
        raise ValueError("hidden_size and moe_intermediate_size must be multiples of 64 for grouped Hopper K tiles")
    if e % 8:
        raise ValueError("n_routed_experts must be a multiple of 8 for the BF16 router TMA output")
    tensors: list[Tensor] = []
    ops: list[MoEOp] = []
    producers: dict[str, str] = {}
    histograms = {}

    def tensor(name: str, shape: tuple[int, ...], storage: str = dtype, role: str = "activation", alias: str | None = None) -> str:
        tensors.append(Tensor(name, shape, storage, role, alias))
        return name

    for layer in range(conf.n_dense_layers, conf.num_hidden_layers):
        prefix = f"layer{layer}"
        router = tensor(f"{prefix}.router_weight", (e, h), role="weight")
        bias = tensor(f"{prefix}.correction_bias", (e,), "float32", "weight") if conf.topk_method == "noaux_tc" else None
        w13 = tensor(f"{prefix}.expert_gate_up_weight", (e, 2 * width, h), role="weight")
        w2 = tensor(f"{prefix}.expert_down_weight", (e, h, width), role="weight")
        shared_width = width * conf.n_shared_experts
        if shared_width:
            sw13 = tensor(f"{prefix}.shared_gate_up_weight", (2 * shared_width, h), role="weight")
            sw2 = tensor(f"{prefix}.shared_down_weight", (h, shared_width), role="weight")
        chunk_histograms = []
        for start in range(0, tokens, 16):
            rows = min(16, tokens - start)
            chunk = f"{prefix}.tokens{start}_{start + rows}"

            def buf(suffix: str, shape: tuple[int, ...], storage: str = dtype, alias: str | None = None) -> str:
                return tensor(f"{chunk}.{suffix}", shape, storage, alias=alias)

            def emit(
                kind: str,
                kernel: Kernel,
                inputs: tuple[str, ...],
                outputs: tuple[str, ...],
                grid: tuple[int, int, int],
                *,
                parameters: dict[str, Any] | None = None,
                execution: str = "task",
            ) -> None:
                name = f"{chunk}.{kind}"
                deps = tuple(dict.fromkeys(producers[x] for x in inputs if x in producers))
                replicated = (-1, -1, -1)
                row = (0, -1, -1)
                operands = inputs + outputs
                maps = [replicated] * len(operands)
                loops = [-1] * len(operands)
                if execution == "view":
                    operands = ()
                    maps = []
                    loops = []
                elif kernel == LINEAR:
                    maps = [replicated, (0, -1, -1), (1, -1, -1)]
                    loops = [1, 1, -1]
                elif kernel in (GROUPED, GROUPED_DOWN):
                    maps = [replicated, (-1, 1, -1), replicated, replicated, (-1, 2, -1)]
                    loops = [1 if kernel == GROUPED else 2, 2, -1, -1, -1]
                elif kind == "gate":
                    maps = [row, row]
                elif kind == "topk":
                    maps = [row] + ([replicated] if bias else []) + [row, row]
                elif kernel == COMBINE:
                    maps = [(0, 2, -1), row, (0, 1, -1), (0, 1, -1)]
                bindings = tuple(
                    ThreadblockBinding(operand, mapping, loop) for operand, mapping, loop in zip(operands, maps, loops, strict=True)
                )
                ops.append(
                    MoEOp(
                        name,
                        kind,
                        layer,
                        start,
                        rows,
                        kernel,
                        inputs,
                        outputs,
                        deps,
                        grid,
                        (256, 1, 1) if kernel in (LINEAR, GROUPED, GROUPED_DOWN) else (128, 1, 1),
                        parameters or {},
                        bindings,
                        execution,
                    )
                )
                producers.update({out: name for out in outputs})

            def helper(symbol: str) -> Kernel:
                return Kernel(symbol, _HELPERS, symbol)

            x = buf("input", (rows, h))
            logits = buf("logits", (rows, e))
            # Keep each partition within one swapAB output atom: its output
            # ring has no per-atom TMA-store wait before reusing shared memory.
            # A power-of-two divisor also preserves 16-byte BF16 alignment
            # without padding arbitrary expert counts (e.g. 24 or 384).
            router_columns = math.gcd(e, 64)
            emit(
                "router_gemm",
                LINEAR,
                (x, router),
                (logits,),
                (e // router_columns, 1, 1),
                parameters={"output_size": router_columns, "reduction_size": h},
            )
            scores = buf("scores", (rows, e), "float32")
            emit(
                "gate",
                helper("v41_gate"),
                (logits,),
                (scores,),
                (rows, 1, 1),
                parameters={
                    "experts": e,
                    "scoring_func": conf.scoring_func,
                    "scoring": ("sigmoid", "softmax", "sqrtsoftplus").index(conf.scoring_func),
                },
            )
            indices = buf("topk_indices", (rows, k), "int32")
            weights = buf("topk_weights", (rows, k), "float32")
            emit(
                "topk",
                helper("v41_topk"),
                (scores,) + ((bias,) if bias else ()),
                (indices, weights),
                (rows, 1, 1),
                parameters={
                    "experts": e,
                    "k": k,
                    "normalize": conf.norm_topk_prob,
                    "scale": conf.routed_scaling_factor,
                    "correction_bias": bias is not None,
                    "tie_break": "lowest_expert_id",
                },
            )
            routing = buf("routing_indices", (e, rows), "int32")
            mask = buf("expert_mask", (e + 1,), "int32")
            histogram = buf("rows_per_expert", (e,), "int32")
            chunk_histograms.append(histogram)
            emit(
                "permute",
                helper("v41_permute"),
                (indices,),
                (routing, mask, histogram),
                (1, 1, 1),
                parameters={
                    "tokens": rows,
                    "experts": e,
                    "k": k,
                    "layout": "expert_major_one_based_slot",
                    "gather": "fused_in_grouped_gemm",
                },
            )
            gate_up = buf("expert_gate_up", (rows, k, 2 * width))
            emit(
                "grouped_gate_up_gemm",
                GROUPED,
                (x, w13, routing, mask),
                (gate_up,),
                (1, 2 * width // 64, 1),
                parameters={
                    "W13_LINEAR": True,
                    "MMA_M": 64,
                    "MMA_N": 16,
                    "reduction_size": h,
                    "BATCH_SIZE": rows,
                    "OUTPUT_SIZE": 64,
                    "OUTPUT_STRIDE": 2 * width,
                    "NUM_EXPERTS": e,
                    "NUM_TOPK": k,
                    "EXPERT_STRIDE": 1,
                    "NOBIAS": True,
                },
            )
            activated = buf("expert_activation", (rows, k, width))
            emit(
                "expert_swiglu",
                helper("v41_swiglu"),
                (gate_up,),
                (activated,),
                (1, 1, 1),
                parameters={"rows": rows * k, "intermediate": width, "limit": conf.swiglu_limit or 0.0},
            )
            expert_out = buf("expert_output", (rows, k, h))
            emit(
                "grouped_down_gemm",
                GROUPED_DOWN,
                (activated, w2, routing, mask),
                (expert_out,),
                (1, h // 64, 1),
                parameters={
                    "W13_LINEAR": False,
                    "MMA_M": 64,
                    "MMA_N": 16,
                    "reduction_size": width,
                    "BATCH_SIZE": rows,
                    "OUTPUT_SIZE": 64,
                    "OUTPUT_STRIDE": h,
                    "NUM_EXPERTS": e,
                    "NUM_TOPK": k,
                    "EXPERT_STRIDE": 1,
                    "NOBIAS": True,
                },
            )
            ordered = buf("unpermuted", (rows, k, h), alias=expert_out)
            emit(
                "unpermute",
                GROUPED_DOWN,
                (expert_out,),
                (ordered,),
                (0, 0, 0),
                execution="view",
                parameters={"scatter": "fused_in_grouped_down_gemm"},
            )
            shared = None
            if shared_width:
                shared_up = buf("shared_gate_up", (rows, 2 * shared_width))
                emit(
                    "shared_gate_up_gemm",
                    LINEAR,
                    (x, sw13),
                    (shared_up,),
                    (2 * shared_width // 64, 1, 1),
                    parameters={"output_size": 64, "reduction_size": h},
                )
                shared_act = buf("shared_activation", (rows, shared_width))
                emit(
                    "shared_swiglu",
                    helper("v41_swiglu"),
                    (shared_up,),
                    (shared_act,),
                    (1, 1, 1),
                    parameters={"rows": rows, "intermediate": shared_width, "limit": conf.swiglu_limit or 0.0},
                )
                shared = buf("shared_output", (rows, h))
                emit(
                    "shared_down_gemm",
                    LINEAR,
                    (shared_act, sw2),
                    (shared,),
                    (h // 64, 1, 1),
                    parameters={"output_size": 64, "reduction_size": shared_width},
                )
            output = buf("output", (rows, h))
            # The native registration requires a residual operand even when
            # task_params[0]=0 makes codegen pass nullptr to the device call.
            emit(
                "weighted_combine",
                COMBINE,
                (ordered, weights, shared or x),
                (output,),
                (1, 1, 1),
                parameters={
                    "BATCH_SIZE": rows,
                    "NUM_TOPK": k,
                    "OUTPUT_SIZE": h,
                    "OUTPUT_STRIDE": h,
                    "shared_add": shared is not None,
                    "task_params": [int(shared is not None)],
                },
            )
        histograms[layer] = ExpertHistogram(e, tokens * k, tokens, tuple(chunk_histograms))
    return MoEPlan(
        conf,
        tokens,
        dtype,
        tuple(ops),
        tuple(tensors),
        histograms,
        sum(t.nbytes for t in tensors if t.role == "weight"),
        sum(t.nbytes for t in tensors if t.role != "weight"),
    )


@dataclass(frozen=True)
class RoutingResult:
    indices: np.ndarray
    weights: np.ndarray
    scores: np.ndarray
    rows_per_expert: np.ndarray
    routing_indices: np.ndarray
    expert_mask: np.ndarray


def _array(value: Any, name: str, ndim: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
    return array


def route_tokens(
    x: np.ndarray, router_weight: np.ndarray, cfg: Mapping[str, Any] | MoEConfig, *, correction_bias: np.ndarray | None = None
) -> RoutingResult:
    """Float64 CPU routing oracle; weights use unbiased scores, ties use low IDs.

    Router weights have native linear layout [experts, hidden]. noaux_tc
    requires an explicit text correction bias (zeros are allowed for tests),
    while greedy routing has no correction-bias operand.
    Unlike the BF16 device plan this reference supports small arbitrary shapes.
    """
    conf = _config(cfg)
    x = _array(x, "x", 2)
    router_weight = _array(router_weight, "router_weight", 2)
    e, k = conf.n_routed_experts, conf.num_experts_per_tok
    if x.shape[0] == 0 or x.shape[1] != conf.hidden_size or router_weight.shape != (e, conf.hidden_size):
        raise ValueError("x/router_weight shape does not match config")
    if correction_bias is None and conf.topk_method == "noaux_tc":
        raise ValueError("noaux_tc requires correction_bias")
    if correction_bias is not None and conf.topk_method != "noaux_tc":
        raise ValueError("correction_bias requires topk_method='noaux_tc'")
    bias = np.zeros(e) if correction_bias is None else _array(correction_bias, "correction_bias", 1)
    if bias.shape != (e,):
        raise ValueError("correction_bias shape does not match experts")
    with np.errstate(over="ignore", invalid="ignore"):
        logits = x @ router_weight.T
    if not np.isfinite(logits).all():
        raise ValueError("router GEMM produced non-finite logits")
    if conf.scoring_func == "sigmoid":
        scores = np.exp(-np.logaddexp(0.0, -logits))
    elif conf.scoring_func == "softmax":
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores /= scores.sum(axis=1, keepdims=True)
    else:
        scores = np.sqrt(np.logaddexp(0.0, logits))
    indices = np.argsort(-(scores + bias), axis=1, kind="stable")[:, :k].astype(np.int32)
    weights = np.take_along_axis(scores, indices, axis=1)
    if conf.norm_topk_prob:
        sums = weights.sum(axis=1, keepdims=True)
        # Complete underflow has no defined normalized distribution. Return
        # zero weights, as the device helper does, rather than NaN or uniform.
        weights = np.divide(weights, sums, out=np.zeros_like(weights), where=sums != 0)
    weights *= conf.routed_scaling_factor
    counts = np.bincount(indices.ravel(), minlength=e).astype(np.int32)
    routing = np.zeros((e, x.shape[0]), dtype=np.int32)
    routing[indices, np.arange(x.shape[0])[:, None]] = np.arange(1, k + 1, dtype=np.int32)
    active = np.flatnonzero(counts)
    mask = np.zeros(e + 1, dtype=np.int32)
    mask[: len(active)] = active
    mask[-1] = len(active)
    return RoutingResult(indices, weights, scores, counts, routing, mask)


def combine_experts(expert_outputs: np.ndarray, weights: np.ndarray, *, shared_output: np.ndarray | None = None) -> np.ndarray:
    """Combine [tokens, k, hidden] outputs and add the shared MLP exactly once."""
    outputs = _array(expert_outputs, "expert_outputs", 3)
    weights = _array(weights, "weights", 2)
    if outputs.shape[:2] != weights.shape or any(size == 0 for size in outputs.shape):
        raise ValueError("expert_outputs/weights shape mismatch or empty dimension")
    combined = np.einsum("tkh,tk->th", outputs, weights)
    if shared_output is not None:
        shared = _array(shared_output, "shared_output", 2)
        if shared.shape != combined.shape:
            raise ValueError("shared_output shape mismatch")
        combined += shared
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--print-plan", action="store_true")
    args = parser.parse_args()
    try:
        cfg = json.loads(args.config.read_text())
        conf = _config(cfg)
        dtype = args.dtype or cfg.get("dtype", cfg.get("text_config", {}).get("dtype", "bfloat16"))
        plan = build_moe_block(conf, tokens=args.tokens, dtype=dtype)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    if args.print_plan:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        print(
            f"{len(plan.rows_per_expert)} MoE layers, {len(plan.ops)} ops, "
            f"weights={plan.weight_bytes} bytes, activations={plan.activation_bytes} bytes"
        )


if __name__ == "__main__":
    main()

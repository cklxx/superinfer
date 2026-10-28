"""Persistent-kernel graph plan for DeepSeek-V4.1-Flash decode on SM90 (H200).

Pure Python, torch-free, no CUDA call: `build_v41_graph` walks one decode step and records, per op, the
device task the owned runtime would register for `target_cc == 90`, the tensor shapes, and the bytes.
An op the owned SM90 runtime has no task for is still emitted, with `kernel=None` and the reason in
`blockers`, so the plan shows exactly what is missing before an H200 is rented.

Every dimension comes from the checkpoint `config.json` (`text_config` when nested). V4.1 is not
DeepSeek-V3 MLA: it is MQA with one shared KV head of `head_dim` (K and V are the same vector), a
`q_lora_rank` query path and a grouped low-rank output (`o_groups` x `o_lora_rank`). The V3 names the
MPK demos use are derived, and `GraphPlan.derived` carries the expression behind each one
(`deepinfer/model_executor/models/v4_modules/attn.py` `V4AttentionBase.__init__`, `superinfer/bench/shapes.py`).

Kernel facts are from the owned runtime's pinned upstream tree (63af900, see the device adapter under
`superinfer/mpk/adapters/`): its `persistent_kernel.py` picks the register name per `target_cc`, upstream
`src/kernel/graph.cc` maps it to a `TaskType` (the runtime's `persistent_kernel/runtime_header.h`) and
`src/kernel/task_register.cc` emits the `kernel::` function named in `TaskRef.impl`. The register strings below are
data: the port carries them to whichever adapter binds the plan.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from superinfer.mpk.builders.engram_subset import (
    EngramTable, dropped_table_lines, parse_layers, require_drop_records, select_layers, subset_line, tables_from_config,
)

_PACKAGE = "superinfer.mpk.builders"
TARGET_CC = 90
H200_HBM_BYTES = 141 * 10**9
DTYPE_BYTES = {"bf16": 2}

# The dtype policy (gate G2, docs/checklist-w4a8-mpk.md), in one place.
#
# Activations: the plan `dtype`, BF16, for every task input and output; the GEMMs accumulate in FP32.
# Weights: the plan `weights`, one of WEIGHT_FORMATS:
#   "bf16"  every weight at the activation dtype: what a BF16 checkpoint holds, or the release widened (1.1 TB).
#   "w4a8"  the release's own storage, kept on the device and dequantised by the packed SM90 tasks as they load
#           (v41_packed_linear_hopper.cuh): routed experts FP4 (E2M1 + one UE8M0 scale per row and 32 values,
#           0.5 + 1/32 bytes per value), the dense projections in W4A8_STORAGE FP8 (E4M3 + 32x32 UE8M0 blocks,
#           expanded on the device to one byte per row and 32 values: 1 + 1/32 bytes per value), the rest BF16.
# Why: a decode step at batch 1 reads every active weight once and does a few FLOPs per byte, so its time is weight
# bytes over bandwidth. FP4 experts are a quarter of their BF16 bytes and FP8 projections half, which is what puts
# the model in 285.51 GiB of HBM instead of 1.1 TB (docs/reports/g0-storage-map.md). The "4" and "8" are weight
# bits: activations stay BF16, because activations are kilobytes per step (FP8 activations would save no
# bandwidth), and because the packed tasks are accepted as equal to dequantise + BF16 GEMM, which FP8 activations
# would break (docs/reports/task1-packed-operand.md).
# The default is "w4a8" when config.json declares the release quantization (`releases_packed`), else "bf16";
# weights.map_parameters keeps narrow tensors packed exactly when the plan is "w4a8".
WEIGHT_FORMATS = ("bf16", "w4a8")
W4A8_STORAGE = {  # plan weight key -> (format, stored bytes per value on the device)
    "experts.w13": ("fp4_row32", 0.5 + 1 / 32),
    "experts.w2": ("fp4_row32", 0.5 + 1 / 32),
    "Wq.A|Wkv.A": ("fp8_block32", 1 + 1 / 32),
    "Wkv.A": ("fp8_block32", 1 + 1 / 32),
    "Wq.B": ("fp8_block32", 1 + 1 / 32),
    "Wv.group": ("fp8_block32", 1 + 1 / 32),
    "out_proj": ("fp8_block32", 1 + 1 / 32),
    "shared_experts.w13": ("fp8_block32", 1 + 1 / 32),
    "shared_experts.w2": ("fp8_block32", 1 + 1 / 32),
    "indexer.wq_b": ("fp8_block32", 1 + 1 / 32),
    "dspark.main_proj": ("fp8_block32", 1 + 1 / 32),
}


def releases_packed(config: Mapping[str, Any]) -> bool:
    """True when config.json declares the release's packed storage: `quantization_config` fp8 with UE8M0 scales on
    32x32 blocks (FP4 or FP8 experts). Those are the formats `packed.classify` keeps and the SM90 operand tasks
    read; any other quantization is not recognised and stays refused."""
    quant = config.get("quantization_config")
    return (isinstance(quant, Mapping) and quant.get("quant_method") == "fp8" and quant.get("scale_fmt") == "ue8m0"
            and list(quant.get("weight_block_size") or ()) == [32, 32]
            and quant.get("expert_dtype", "fp4") in ("fp4", "fp8"))


@dataclass(frozen=True, slots=True)
class TaskRef:
    """One SM90 task of the owned device runtime, by its register name, TaskType, impl and header."""

    register_name: str  # the string persistent_kernel.py passes to kn_graph.register_task at target_cc 90
    task_type: str  # runtime_header.h TaskType enumerator graph.cc maps the name to
    impl: str  # kernel:: function task_register.cc emits for it
    header: str  # header defining `impl`, relative to the runtime's persistent_kernel/tasks/ include dir
    layer_method: str  # PersistentKernel method that registers it
    max_batch: int | None = None  # task_register.cc batch assert, None when it has none


# persistent_kernel.py line of the target_cc == 90 branch / task_register.cc assert, at 63af900.
SM90_TASKS: dict[str, TaskRef] = {t.layer_method: t for t in (
    # embed_layer:868 registers "embedding" on every target; graph.cc:529 -> TASK_EMBEDDING
    TaskRef("embedding", "TASK_EMBEDDING", "embedding_kernel", "ampere/embedding.cuh", "embed_layer"),
    # rmsnorm_layer:886; task_register.cc:1551 asserts batch_size == 1
    TaskRef("rmsnorm_hopper", "TASK_RMS_NORM_HOPPER", "rms_norm_hopper_impl", "hopper/rmsnorm_hopper.cuh",
               "rmsnorm_layer", max_batch=1),
    # linear_layer:2445; task_register.cc:1588 asserts batch_size <= 16
    TaskRef("linear_swapAB_hopper", "TASK_LINEAR_SWAPAB_HOPPER", "linear_swapAB_kernel_hopper",
               "hopper/linear_swapAB_hopper.cuh", "linear_layer", max_batch=16),
    # linear_with_residual_layer:2485
    TaskRef("linear_swapAB_with_residual_hopper", "TASK_LINEAR_SWAPAB_WITH_RESIDUAL_HOPPER",
               "linear_swapAB_kernel_hopper", "hopper/linear_swapAB_hopper.cuh", "linear_with_residual_layer",
               max_batch=16),
    # paged_attention_layer:1433; task_register.cc:1320 rejects sliding window and sinks on Hopper
    TaskRef("paged_attention_hopper", "TASK_PAGED_ATTENTION_HOPPER", "multitoken_paged_attention_hopper_impl",
               "hopper/multitoken_paged_attention_hopper.cuh", "paged_attention_layer"),
    # moe_w13_linear_layer:2077 / moe_w2_linear_layer:2326; task_register.cc:3611
    TaskRef("moe_w13_linear_sm90", "TASK_MOE_W13_LINEAR_SM90", "moe_linear_sm90_task_impl",
               "hopper/moe_linear_swapAB_hopper.cuh", "moe_w13_linear_layer"),
    TaskRef("moe_w2_linear_sm90", "TASK_MOE_W2_LINEAR_SM90", "moe_linear_sm90_task_impl",
               "hopper/moe_linear_swapAB_hopper.cuh", "moe_w2_linear_layer"),
    # silu_mul_layer:2532 / moe_silu_mul_layer:2256; graph.cc maps both to TASK_SILU_MUL
    TaskRef("silu_mul", "TASK_SILU_MUL", "silu_mul_task_impl", "ampere/silu_mul.cuh", "silu_mul_layer"),
    TaskRef("moe_silu_mul", "TASK_SILU_MUL", "silu_mul_task_impl", "ampere/silu_mul.cuh", "moe_silu_mul_layer"),
    # argmax_partial_layer:2633 uses the sm100 task on target 90 too; argmax_reduce_layer:2661 the generic one
    TaskRef("argmax_partial_sm100", "TASK_ARGMAX_PARTIAL_SM100", "argmax_partial_sm100_kernel",
               "blackwell/argmax_sm100.cuh", "argmax_partial_layer"),
    TaskRef("argmax_reduce", "TASK_ARGMAX_REDUCE", "argmax_reduce_kernel", "ampere/argmax.cuh",
               "argmax_reduce_layer"),
)}

# Ops of the V4.1 decode path with no entry in this plan's task table. The runtime adapter supplies a task for
# each by op name (GLUE6, docs/glue6-summary.md); the blocker says what the op computes.
SM90_ABSENT: dict[str, str] = {
    "moe_router_topk": "not in the plan's task table: the runtime adapter supplies the sqrtsoftplus + noaux_tc "
                       "router (fp32 weights, routing map, active-expert list)",
    "moe_combine": "not in the plan's task table: the runtime adapter supplies the weighted expert sum plus the "
                   "shared-expert stream",
    "inverse_rope": "not in the plan's task table: the runtime adapter supplies the conjugate RoPE of the "
                    "attention output's last qk_rope_head_dim lanes (attn.py _wv_and_o_proj)",
    # the KV and indexer front end of the sparse path
    "swa_kv_store": "not in the plan's task table: the runtime adapter supplies kv_norm RMSNorm, RoPE on the last "
                    "qk_rope_head_dim lanes, E4M3 with one UE8M0 scale per 32 lanes, stored at the position's "
                    "sliding-window slot (attn.py _prepare_swa_kv)",
    "kv_compress": "not in the plan's task table: the runtime adapter supplies C2 softmax-gated pooling of the "
                   "Gate|A projection over the compressor state (C1 passes A through), compressor.norm RMSNorm, then "
                   "RoPE + E4M3/UE8M0-32 store of the "
                   "compressed row (compress.py Compressor.forward_store_kv_cache); kv_c is the post-norm, "
                   "pre-RoPE row",
    "index_k_store": "not in the plan's task table: the runtime adapter supplies indexer.k_norm RMSNorm, RoPE on the "
                     "last rope lanes, FP4 per 32 with E8M0 scales (the release reference's fp4_act_quant), stored "
                     "in the index-K cache, k_scale unused (model.py Indexer.forward)",
    "index_q_prep": "not in the plan's task table: the runtime adapter supplies RoPE on the index query's last rope "
                    "lanes, FP4 per 32 with E8M0 scales, and the head weights times softmax_scale * heads^-0.5 "
                    "(model.py Indexer.forward)",
    "hc": "not in the plan's task table: the runtime adapter supplies the hyper-connection mixes (an fp32 prenorm "
          "GEMV of (2+hc_mult)*hc_mult columns, sigmoid pre/post mixes, Sinkhorn) and their applies to the hc_mult "
          "trunk (SIMT tasks, v41_hc_hopper.cuh)",
    "kv_gather": "not in the plan's task table: the runtime adapter supplies the sliding-window records, then on a "
                 "sparse layer the top-k compressed records, dequantized into the rows the split attends over "
                 "(attn.py forward, v41_attention.attend_topk)",
}


@dataclass
class PlanOp:
    """One op of the decode graph. `kernel` is None when the SM90 runtime has no task for it."""

    name: str
    stage: str  # embed | attn | moe | mlp | head | mtp | engram
    kernel: str | None
    inputs: dict[str, tuple[int, ...]]
    outputs: dict[str, tuple[int, ...]]
    weights: dict[str, tuple[int, ...]] = field(default_factory=dict)
    buffers: dict[str, tuple[int, ...]] = field(default_factory=dict)  # KV cache, RoPE tables: neither counted
    dtype: str = "bf16"
    weight_format: str = "bf16"  # WEIGHT_FORMATS: how the weights are stored on the device, for param_bytes
    repeat: int = 1  # identical tasks registered back to back (the o_groups Wv slices)
    task: TaskRef | None = None
    blockers: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    layer: int | None = None  # None: outside the decoder stack; set by the builder
    index: int = -1  # position in GraphPlan.ops; set by the builder
    param_bytes: int = 0  # set by the builder
    activation_bytes: int = 0  # inputs + outputs (not weights, not buffers), set by the builder
    attrs: dict[str, Any] = field(default_factory=dict)  # op-specific addressing/scalars, never tensor storage


@dataclass(frozen=True, slots=True)
class AttentionSpec:
    """What an `attention_impl` gets for one layer. It returns the ops that turn `q` + `kv` into `attn_out`."""

    layer: int
    batch: int
    context: int  # tokens attended at the last decode step: seq_len + max_new
    num_heads: int
    num_kv_heads: int
    head_dim: int
    qk_rope_head_dim: int
    dtype: str
    q: tuple[int, ...]  # [batch, num_heads * head_dim]
    kv: tuple[int, ...]  # [batch, num_kv_heads * head_dim], K and V are the same vector
    attn_out: tuple[int, ...]  # [batch, num_heads * head_dim]
    kv_cache: tuple[int, ...]  # [context, num_kv_heads, head_dim], one per K and V in the runtime's paged layout
    cfg: Mapping[str, Any]
    rows: int = 1  # tokens of one request in the pass (`batch` counts them all); rings grow by R_MAX when > 1


AttentionImpl = Callable[[AttentionSpec], list[PlanOp]]


@dataclass
class GraphPlan:
    model_type: str
    batch: int
    seq_len: int
    max_new: int
    dtype: str
    device: str
    target_cc: int
    attention_impl: str
    include_mtp: bool
    ops: list[PlanOp]
    derived: dict[str, tuple[int | float, str]]  # name -> (value, config expression)
    unmodeled: dict[str, str]  # config key -> what the plan leaves out
    kv_cache_bytes: int
    weights: str = "bf16"  # the weight format (WEIGHT_FORMATS); `dtype` is the activations'
    engram_layer_ids: tuple[int, ...] = ()  # explicitly wired module layers, independent of omission descriptions
    dropped_engram_layers: tuple[int, ...] = ()  # explicit operator choice; also named in unmodeled
    dropped_engram_tables: tuple[EngramTable, ...] = ()  # BF16 capacity removed, independent of wired-op weights
    rows: int = 1  # R: tokens per request in one pass (docs/reports/dspark-multirow.md); `batch` counts requests

    @property
    def kernels(self) -> list[str]:
        """Register names of every resolved task, in first-use order."""
        return list(dict.fromkeys(op.kernel for op in self.ops if op.kernel))

    @property
    def tasks(self) -> list[TaskRef]:
        return list({op.task.register_name: op.task for op in self.ops if op.task}.values())

    @property
    def missing(self) -> list[PlanOp]:
        return [op for op in self.ops if op.kernel is None]

    @property
    def blocked(self) -> list[PlanOp]:
        return [op for op in self.ops if op.blockers]

    @property
    def param_bytes(self) -> int:
        return sum(op.param_bytes for op in self.ops)

    @property
    def peak_activation_bytes(self) -> int:
        return max((op.activation_bytes for op in self.ops), default=0)

    def as_json(self) -> dict[str, Any]:
        require_drop_records(self)
        out = asdict(self)
        out.update(kernels=self.kernels, missing=[op.name for op in self.missing], param_bytes=self.param_bytes,
                   peak_activation_bytes=self.peak_activation_bytes)
        return out


def _text_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("text_config", cfg))


def _get(cfg: Mapping[str, Any], key: str) -> int:
    if cfg.get(key) is None:
        raise KeyError(f"config.json lacks {key!r}; the V4.1 builder reads every dimension from the config")
    return int(cfg[key])


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def derive_dims(cfg: Mapping[str, Any]) -> dict[str, tuple[int | float, str]]:
    """Every dimension the plan uses (and the router scale), with the config expression behind it."""
    t = _text_config(cfg)
    heads, head_dim, rope = _get(t, "num_attention_heads"), _get(t, "head_dim"), _get(t, "qk_rope_head_dim")
    groups = _get(t, "o_groups")
    if heads % groups:
        raise ValueError(f"num_attention_heads={heads} is not divisible by o_groups={groups}")
    n_layers = _get(t, "num_hidden_layers")
    # V4.1 states no dense prefix; the key name is DeepSeek-V3's, honoured if a config carries it.
    dense = int(t.get("first_k_dense_replace") or 0)
    if not 0 <= dense <= n_layers:
        raise ValueError(f"first_k_dense_replace={dense} outside [0, num_hidden_layers={n_layers}]")
    d = {
        "hidden_size": (_get(t, "hidden_size"), "hidden_size"),
        "vocab_size": (_get(t, "vocab_size"), "vocab_size"),
        "num_hidden_layers": (n_layers, "num_hidden_layers"),
        "num_attention_heads": (heads, "num_attention_heads"),
        "num_key_value_heads": (_get(t, "num_key_value_heads"), "num_key_value_heads"),
        "head_dim": (head_dim, "head_dim"),
        "qk_rope_head_dim": (rope, "qk_rope_head_dim"),
        "qk_nope_head_dim": (head_dim - rope, "head_dim-qk_rope_head_dim"),
        "v_head_dim": (head_dim, "head_dim (V is the shared KV vector)"),
        "kv_lora_rank": (head_dim, "head_dim (Wkv projects hidden_size straight to one head_dim KV head)"),
        "q_lora_rank": (_get(t, "q_lora_rank"), "q_lora_rank"),
        "o_groups": (groups, "o_groups"),
        "o_lora_rank": (_get(t, "o_lora_rank"), "o_lora_rank"),
        "wv_group_dim": (heads // groups * head_dim, "num_attention_heads/o_groups*head_dim"),
        "n_routed_experts": (_get(t, "n_routed_experts"), "n_routed_experts"),
        "n_shared_experts": (_get(t, "n_shared_experts"), "n_shared_experts"),
        "num_experts_per_tok": (_get(t, "num_experts_per_tok"), "num_experts_per_tok"),
        "moe_intermediate_size": (_get(t, "moe_intermediate_size"), "moe_intermediate_size"),
        "first_k_dense_replace": (dense, "first_k_dense_replace" if "first_k_dense_replace" in t
                                  else "first_k_dense_replace absent -> 0 (every layer MoE)"),
        "num_nextn_predict_layers": (_get(t, "num_nextn_predict_layers"), "num_nextn_predict_layers"),
    }
    if dense:
        d["intermediate_size"] = (_get(t, "intermediate_size"), "intermediate_size")
    for key in ("dspark_n_routed_experts", "dspark_num_experts_per_tok"):
        if key in t:
            d[key] = (_get(t, key), key)
    if "routed_scaling_factor" in t:  # not a dimension: the router multiplies its normalised weights by it
        d["routed_scaling_factor"] = (float(t["routed_scaling_factor"]), "routed_scaling_factor")
    if t.get("swiglu_limit"):  # not a dimension: Expert.forward clamps up to [-l, l] and gate to <= l (both FFNs)
        d["swiglu_limit"] = (float(t["swiglu_limit"]), "swiglu_limit")
    if "rms_norm_eps" in t:  # not a dimension: the KV front end's RMSNorms (kv_norm, compressor, index k) read it
        d["rms_norm_eps"] = (float(t["rms_norm_eps"]), "rms_norm_eps")
    # not dimensions: the RoPE tables the KV front end and the inverse RoPE read (DeepInfer hugging_face/config.py:
    # a window layer rotates at rope_theta, plain; a compressed layer and its indexer at compress_rope_theta, YaRN
    # when rope_scaling says so)
    for key in ("rope_theta", "compress_rope_theta"):
        if key in t:
            d[key] = (float(t[key]), key)
    if "compress_ratios" in t:  # per layer, main layers then MTP: which layers rotate at compress_rope_theta
        d["compress_ratios"] = (tuple(int(r) for r in t["compress_ratios"]), "compress_ratios")
    scaling = t.get("rope_scaling") or {}
    if scaling.get("rope_type", scaling.get("type")) == "yarn":
        for key in ("factor", "original_max_position_embeddings", "beta_fast", "beta_slow"):
            d[f"rope_yarn_{key}"] = (float(scaling[key]), f"rope_scaling.{key}")
    return d


# Config features present in V4.1 that this plan does not emit ops for, and why.
_UNMODELED = {
    "hc_mult": "hyper-connections: the residual stream is hc_mult copies mixed by Sinkhorn; the plan keeps one. "
               "Stops at glue kind hc_mix, no SM90 task: per sub-layer an fp32 (2+hc_mult)*hc_mult x hc_mult*hidden "
               "prenorm GEMM, sigmoid pre/post mixes, hc_sinkhorn_iters Sinkhorn over hc_mult x hc_mult, then post "
               "and pre apply (deepinfer/model_executor/models/v4_modules/hc.py:272, :331, :360; head hc.py:389); "
               "linear_swapAB_hopper is BF16 and cannot take (2+hc_mult)*hc_mult output columns (24 at hc_mult 4). "
               "The applies fit moe_mul_sum_add_sm100 (pre: NUM_TOPK=hc_mult over [batch, hc_mult, hidden]; post: "
               "hc_mult tasks of NUM_TOPK=hc_mult+1 over [x | trunk]), but its fp32 [batch, k] weights are not "
               "weight constants: pre, post and comb are computed per token from the trunk (sigmoid(mix*scale+base), "
               "then Sinkhorn; tile_kernels mhc/pre_split_mixes_cuda.py:56-64, mhc/sinkhorn_cuda.py:34-52), no wired "
               "task computes sigmoid or Sinkhorn, so the applies would read weights with no producer",
    "engram_layer_ids": "Engram n-gram embedding lookups on these layers are not emitted. The n-gram hash can run on "
                        "the host (engram_metadata.py NgramHashMapping), but embed_layer is refused twice: it gathers "
                        "from one device's table, and a layer's table is engram_num_embeddings x engram_head_dim bf16, "
                        "sharded over the engram group and fetched through DeepEP EngramBuffer (engram.py:221); and the "
                        "lookup's one consumer, glue kind engram_gate (tile_kernels engram_gate_fwd, engram.py:150-152), "
                        "has no SM90 task and gates the hc_mult trunk, which no decoder op hands it. The wired "
                        "embedding task does take an id tensor (upstream task_register.cc:81-85 reads int64 row ids from "
                        "input_ptrs[0]), so the (engram_max_ngram_size-1)*engram_n_heads hash ids per token fit as its "
                        "batch, but the hash has no producer: the runtime's one host-fed id tensor is input_tokens "
                        "(wire.py _META_INPUTS) and no wired task hashes n-grams on the device",
    "compress_ratios": "compressed-KV attention is not emitted; the dense path attends over the full context",
    "sliding_window": "the SWA branch is not emitted; paged_attention_hopper rejects window_size != 0",
    "kv_source_layer_ids": "cross-layer KV sharing is not modelled: every layer owns its KV cache",
    "index_topk": "the DSA indexer is V41INDEX's (attention_impl); the default dense path has none",
    "quantization_config": "with weights='bf16' the FP8/FP4 checkpoint weights are counted widened to BF16; "
    "with 'w4a8' (the default for this config) they stay packed on the device (v41_linear_packed_sm90, "
    "v41_moe_packed_sm90) and are counted as stored",
}

# The sparse path plans compressed KV, the indexer and the window rows, and reads KV and index sources across
# layers; it scores every token (V41INDEX "Open").
_UNMODELED_SPARSE = {k: why for k, why in _UNMODELED.items()
                     if k not in ("compress_ratios", "sliding_window", "index_topk", "kv_source_layer_ids")} | {
    "candidate_topk_blocks": "the indexer scores every valid token; candidate-block restriction is not modelled. "
                             "Exact while the source's candidate blocks cover every valid block (index_logits notes "
                             "it); past that build_v41_graph refuses, naming candidate_block_size: the block mask "
                             "needs candidate_block_max and a top-k over blocks (index_attn.py:292-314). The block max "
                             "fits argmax_partial_sm100 with one task per candidate_block_size chunk (it lacks the +inf "
                             "on the last valid block, candidate_blocks.py:69-72) and the top-k fits v41_index_topk_sm90 "
                             "(TOPK is a template), but no wired task applies the block list to a later indexer: "
                             "v41_index_logits_sm90 scores every slot of every page, v41_index_topk_sm90 ranks them all, "
                             "and v41_kv_gather_sm90 moves FP8 KV records, not logits, so the two ops would have no "
                             "consumer",
}


def weight_bytes_per_value(op: PlanOp, key: str, nbytes: int) -> float:
    """Device bytes per value of weight `key` of `op` under its weight format (the policy above)."""
    if op.weight_format == "w4a8" and key in W4A8_STORAGE:
        return W4A8_STORAGE[key][1]
    if key.startswith("hc_"):  # the hyper-connection fn, scale and base are read in fp32
        return 4
    return nbytes


def _op_bytes(op: PlanOp, nbytes: int) -> PlanOp:
    op.param_bytes = round(sum(_numel(s) * weight_bytes_per_value(op, k, nbytes) for k, s in op.weights.items())
                           * op.repeat)
    op.activation_bytes = (sum(_numel(s) for s in op.inputs.values())
                           + sum(_numel(s) for s in op.outputs.values())) * nbytes
    return op


def _task_op(method: str, name: str, stage: str, batch: int, **kw: Any) -> PlanOp:
    task = SM90_TASKS[method]
    blockers = tuple(kw.pop("blockers", ()))
    if task.max_batch is not None and batch > task.max_batch:
        blockers += (f"{task.register_name} asserts batch <= {task.max_batch} (task_register.cc), plan batch {batch}",)
    return PlanOp(name, stage, task.register_name, task=task, blockers=blockers, **kw)


def _rope_tables(context: int, rope: int) -> dict[str, tuple[int, int]]:
    """The cos/sin tables an SM90 RoPE task reads, [position, rope / 2]: plan weights no checkpoint stores
    (`weights.COMPUTED_WEIGHTS`), built from config.json when the weights are fused."""
    return {"cos": (context, rope // 2), "sin": (context, rope // 2)}


def _absent_op(key: str, name: str, stage: str, **kw: Any) -> PlanOp:
    return PlanOp(name, stage, None, blockers=(SM90_ABSENT[key], *kw.pop("blockers", ())), **kw)


def dense_attention(spec: AttentionSpec) -> list[PlanOp]:
    """Default attention_impl: the runtime's paged MQA decode over the whole context, no indexer."""
    b, hd = spec.batch, spec.head_dim
    qkv = (b, (spec.num_heads + 2 * spec.num_kv_heads) * hd)
    blockers = []
    if spec.cfg.get("sliding_window"):
        blockers.append("V4.1 layers mix a sliding_window branch; task_register.cc:1320 asserts window_size == 0 "
                        "on Hopper")
    blockers.append("V4.1 attention has per-head sinks (attn.py runtime_attn_sink); task_register.cc:1320 asserts "
                    "has_sink == 0 on Hopper")
    return [
        _task_op("paged_attention_layer", "attention", "attn", b,
                 inputs={"qkv": qkv}, outputs={"attn_out": spec.attn_out},
                 weights={"q_norm.weight": (hd,), "kv_norm.weight": (hd,)},
                 buffers={"k_cache": spec.kv_cache, "v_cache": spec.kv_cache,
                          "cos": (spec.context, spec.qk_rope_head_dim), "sin": (spec.context, spec.qk_rope_head_dim)},
                 blockers=blockers,
                 notes=("qkv is [q | k | v] contiguous; V4.1 K and V are one vector, so the KV row is written twice",
                        "the runtime rotates the first rotary_dim lanes, V4.1 the last qk_rope_head_dim: permute the "
                        "head_dim lanes of Wq.B/Wkv at load and undo it on the Wv input",
                        f"context {spec.context} = seq_len + max_new, dense: no top-k selection")),
    ]


# Compressed-KV page size of the sparse path: DeepInfer's SM90 decode_index page (lab/configs/s3_serve.yaml
# call_facts.decode_index.page_size), the page the V41INDEX tile schedule is tested at.
SPARSE_PAGE_SIZE = 64
# The most rows one pass carries: the bench's largest DSpark k + 1, rounded up (docs/reports/dspark-multirow.md).
R_MAX = 8


def sparse_attention(spec: AttentionSpec) -> list[PlanOp]:
    """attention_impl over V41INDEX's `sparse_mla_decode.plan`, with the KV and indexer front end that feeds it.

    Per layer: the sliding-window store, then on a KV source layer the compressor and the index-key projection, on
    an index source layer the index query and head weights, then the indexer, the row gather, the split-KV attend
    and the merge. A sparse layer that is not a source reads its nearest source's caches and top-k: each op reads
    the latest tensor of its input name. The glue ops are not in the plan's task table, so each carries a blocker;
    the merge carries the per-head attention sinks as its one weight. `_BEFORE_Q_B` names the ops the layer runs
    ahead of q_b_proj, since the index query and the attention query share the name `q`.
    """
    v41 = importlib.import_module(f"{_PACKAGE}.v41_attention")
    shape = v41.V41AttentionShape.from_config(dict(spec.cfg))
    layer, b, hd = spec.layer, spec.batch, spec.head_dim
    h, ql = _get(spec.cfg, "hidden_size"), _get(spec.cfg, "q_lora_rank")
    requests = b // spec.rows
    extra = R_MAX if spec.rows > 1 else 0  # ring slots a rejected row may overwrite (dspark-multirow.md, rollback)
    rows = v41.sparse_mla_decode.plan(shape, layer=layer, batch=b, context_len=spec.context,
                                      page_size=SPARSE_PAGE_SIZE)
    record = shape.kv_record_bytes  # head_dim E4M3 codes + one UE8M0 byte per 32 lanes
    ratio = shape.compress_ratios[layer]
    rope = _rope_tables(spec.context, spec.qk_rope_head_dim)
    ring = (requests, shape.window + extra, record)
    ops = [_absent_op("swa_kv_store", "swa_kv_store", "attn", inputs={"q_a_kv": (b, ql + spec.num_kv_heads * hd)},
                      outputs={"swa_cache": ring}, weights={"kv_norm.weight": (hd,), **rope},
                      notes=("the last head_dim columns of q_a_kv (Wkv.A); one ring of sliding_window records per "
                             "request",) + ((f"{spec.rows} rows per pass: the ring holds sliding_window + R_MAX = "
                                            f"{shape.window + extra} slots, so a rejected row never overwrites a "
                                            "record a committed row still reads",) if extra else ()))]
    pages = width = None
    if ratio:
        pages = -(-(spec.context // ratio) // SPARSE_PAGE_SIZE)
    if shape.is_kv_source(layer):
        proj = ("compressor.wgate|compressor.wkv", 2 * hd) if ratio > 1 else ("compressor.wkv", hd)
        idim = shape.index_head_dim
        ops += [
            _task_op("linear_layer", "kv_compress_proj", "attn", b, inputs={"x_norm": (b, h)},
                     outputs={"kv_proj": (b, proj[1])}, weights={proj[0]: (proj[1], h)},
                     blockers=(("the C2 projection is fp32-output in attn.py make_projection "
                                "(use_fp32_output=not is_c1); linear_swapAB_hopper writes BF16",) if ratio > 1 else ()),
                     notes=(f"compress ratio {ratio}: " + ("[Gate | A], the gate logits then the values"
                                                          if ratio > 1 else "A only (mla_attn.py:86-94)"),)),
            _absent_op("kv_compress", "kv_compress", "attn", inputs={"kv_proj": (b, proj[1])},
                       outputs={"kv_cache_c": (pages, SPARSE_PAGE_SIZE, record), "kv_c": (b, hd)},
                       weights={"compressor.norm.weight": (hd,), **rope},
                       buffers=({"kv_state": (requests, ratio + extra, proj[1])} if ratio > 1 else {}),
                       notes=(f"one compressed row per {ratio} tokens; kv_state holds the C2 window",)),
            _task_op("linear_layer", "index_k_proj", "attn", b, inputs={"kv_c": (b, hd)},
                     outputs={"index_k_proj": (b, idim)}, weights={"indexer.wk": (idim, hd)},
                     notes=("KProject on the compressor's post-norm, pre-RoPE row (index_attn.py store_index_kv)",)),
            _absent_op("index_k_store", "index_k_store", "attn", inputs={"index_k_proj": (b, idim)},
                       outputs={"k": (pages, SPARSE_PAGE_SIZE, idim), "k_scale": (pages, SPARSE_PAGE_SIZE)},
                       weights={"indexer.k_norm.weight": (idim,), **rope}),
        ]
    if shape.is_index_source(layer):
        ih, idim = shape.index_n_heads, shape.index_head_dim
        narrow = (f"{ih} output columns: the SM90 linear grid needs a multiple of 64 or 96 "
                  "(models/utils.py grid_for_rmsnorm_linear_layer)",) if ih % 64 and ih % 96 else ()
        ops += [
            _task_op("linear_layer", "index_q_proj", "attn", b, inputs={"q_a_norm": (b, ql)},
                     outputs={"index_q_bf16": (b, ih * idim)}, weights={"indexer.wq_b": (ih * idim, ql)},
                     notes=("attn.py fuses this into q_b_proj on index source layers; the plan keeps it apart so "
                            "the index query is complete before q_b_proj writes q",)),
            _task_op("linear_layer", "index_weights_proj", "attn", b, inputs={"x_norm": (b, h)},
                     outputs={"index_w_bf16": (b, ih)}, weights={"indexer.weights_proj": (ih, h)}, blockers=narrow,
                     notes=("attn.py fuses this with the compressor projection (current_hidden_proj)",)),
            _absent_op("index_q_prep", "index_q_prep", "attn",
                       inputs={"index_q_bf16": (b, ih * idim), "index_w_bf16": (b, ih)},
                       outputs={"q": (b, ih, idim), "weights": (b, ih)}, weights=rope),
        ]
    why = "{kernel} is planned by v41_attention.py and not in the plan's task table; the runtime adapter supplies it"
    for row in rows:
        shapes = row["shapes"]
        if row["op"] == "attend_split":
            width = shapes["rows"][1]
            window, topk = min(shape.window, spec.context), min(shape.index_topk, spec.context // ratio) if ratio else 0
            gather = {"swa_cache": ring}
            if ratio:
                gather |= {"out": (b, topk), "kv_cache_c": (pages, SPARSE_PAGE_SIZE, record)}
            # v41_attention pads the rows to equal split shares: the padding is window rows past the model's window
            padded = {"sliding_window": window} if width > window + topk else {}
            ops.append(_absent_op("kv_gather", "kv_gather", "attn", inputs=gather, outputs={"rows": shapes["rows"]},
                                  attrs=padded,
                                  notes=((f"window rows then the top-k rows of layer {shape.kv_layer(layer)}'s "
                                          f"compressed cache, at layer {shape.index_layer(layer)}'s top-k",)
                                         if ratio else ("window rows only: this layer has no compressed KV",))))
        outs = {"out"} | ({"partial"} if row["op"] == "attend_split" else set())
        ops.append(PlanOp(row["op"], "attn", None,
                          inputs={k: s for k, s in shapes.items() if k not in outs},
                          outputs={k: s for k, s in shapes.items() if k in outs},
                          blockers=(why.format(kernel=row["kernel"]),),
                          notes=(f"planned task {row['kernel']} grid={row['grid']} {row['dtype']}, "
                                 f"reads {row['read_bytes']} bytes",)))
    ops[-1].outputs = {"attn_out": spec.attn_out}
    ops[-1].weights = {"attn_sink": (spec.num_heads,)}  # per-head sink logits, joined in the merge's denominator
    candidates = candidate_blocks(spec.cfg, shape, layer, spec.context)
    if candidates is not None:
        logits = next(op for op in ops if op.name == "index_logits")
        logits.notes += (f"candidate restriction: layer {candidates['source']}'s {candidates['topk_blocks']} candidate "
                         f"blocks of {candidates['block_size']} cover all {candidates['valid_blocks']} valid blocks "
                         f"({candidates['tokens']} compressed tokens), so the per-token block mask selects every valid "
                         "token and scoring them all is the restricted top-k",)
    return ops


def candidate_blocks(cfg: Mapping[str, Any], shape: Any, layer: int, context: int) -> dict[str, int] | None:
    """The candidate-block restriction this layer's indexer reads, or None when it reads none.

    DeepInfer maps every layer from `candidate_source_layer_id` to the last decoder layer onto that source
    (deepinfer/hugging_face/config.py:76-77); an index source after it scores only the tokens of the source's
    `candidate_topk_blocks` best blocks of `candidate_block_size` (index_attn.py:185-188, :322-331). The block mask is
    built by candidate_block_max and a top-k over blocks (index_attn.py:292-314), which have no SM90 task, so the plan
    covers the case where that top-k keeps every valid block and refuses, naming the block size, past it.
    """
    source = cfg.get("candidate_source_layer_id")
    if source is None or not source < layer < _get(cfg, "num_hidden_layers") or not shape.is_index_source(layer):
        return None
    topk_blocks, size = _get(cfg, "candidate_topk_blocks"), _get(cfg, "candidate_block_size")
    ratio = shape.compress_ratios[layer]
    block = size * shape.compress_ratios[source] // ratio  # cross_layer.py:234-235, in this layer's compressed tokens
    tokens = context // ratio
    valid = -(-tokens // block)
    if valid > topk_blocks:
        raise ValueError(
            f"candidate_topk_blocks: layer {layer}'s indexer reads layer {source}'s {topk_blocks} candidate blocks of "
            f"candidate_block_size {block} ({topk_blocks * block} compressed tokens), but context {context} has "
            f"{tokens} compressed tokens in {valid} blocks; the per-token block mask (candidate_block_max over blocks "
            f"of {block}, then a top-{topk_blocks} over blocks, deepinfer/model_executor/models/v4_modules/"
            f"index_attn.py:292-314) has no SM90 task, so the plan cannot build it")
    return {"source": source, "topk_blocks": topk_blocks, "block_size": block, "valid_blocks": valid, "tokens": tokens}


# Ops of the sparse path the layer runs before q_b_proj: the compressor and indexer front end (attn.py projects
# the current hidden and scores the index before the attention query exists) and the indexer itself.
_BEFORE_Q_B = frozenset({"kv_compress_proj", "kv_compress", "index_k_proj", "index_k_store", "index_q_proj",
                         "index_weights_proj", "index_q_prep", "index_logits", "index_topk"})


def _resolve_attention_impl(attention_impl: AttentionImpl | None) -> AttentionImpl:
    if attention_impl is not None:
        return attention_impl
    # V41INDEX's sparse path, once it lands; an import error inside it is raised, not hidden behind dense.
    if importlib.util.find_spec(f"{_PACKAGE}.v41_attention") is None:
        return dense_attention
    return sparse_attention


# Hyper-connections (V4.1 `hc_mult`, `hc_shifted`): the residual is hc_mult bf16 streams, the trunk [b, hc, h].
# Around each sub-layer (site attn, then ffn) DeepInfer's HCLayerMixin._hc_pre (v4_modules/hc.py:360-386) runs, with
# the shifted half-layer offset: the sub-layer's input is the trunk mixed by the PREVIOUS site's pre mix (the first
# site's is one-hot on stream 0, hc.py:46-50), and this site's mixes are computed from the trunk it reads: an fp32
# prenorm GEMM (mixes = trunk @ fn.T * rsqrt(mean(trunk^2) + rms_norm_eps); fn has the norm weight folded in),
# sigmoid pre/post mixes and the comb logits (tile_kernels mhc/pre_split_mixes_cuda.py:54-64), Sinkhorn over the
# hc x hc comb (mhc/sinkhorn_cuda.py:33-52). After the sub-layer, post (mhc/post_cuda.py:53-58) writes it back:
# trunk[o] = post[o] * out + sum_i comb[i, o] * trunk[i]. The sub-layer adds no residual of its own. The last pre
# mix folds the trunk to one stream before final_norm (deepseek.py:229-233; V4.1 stores no hc_head).
HC_SITE_OPS = ("hc_pre_apply", "hc_prenorm", "hc_split_mixes", "hc_sinkhorn")
HC_OPS = frozenset({"hc_expand", "hc_post", *HC_SITE_OPS})


def hc_attrs(t: Mapping[str, Any]) -> dict[str, Any]:
    """The hc scalars of one config: DeepInfer hugging_face/config.py (hc_post_mult_value 2.0 by default) and
    v4_modules/hc_blocks.py:87-90, 45-47 (pre and Sinkhorn eps are hc_eps, the prenorm eps rms_norm_eps)."""
    return {"hc_mult": int(t["hc_mult"]), "iters": int(t["hc_sinkhorn_iters"]), "pre_eps": float(t["hc_eps"]),
            "sinkhorn_eps": float(t["hc_eps"]), "norm_eps": float(t["rms_norm_eps"]),
            "post_mult": float(t.get("hc_post_mult_value", 2.0))}


def _hc_site(site: str, stage: str, b: int, h: int, attrs: Mapping[str, Any]) -> list[PlanOp]:
    """The four ops ahead of sub-layer `site` (attn | ffn): apply the previous pre mix, then this site's mixes."""
    hc = attrs["hc_mult"]
    mixes = (2 + hc) * hc
    kw = {"attrs": dict(attrs, site=site)}
    return [
        _absent_op("hc", "hc_pre_apply", stage, inputs={"hc_trunk": (b, hc, h), "hc_pre_mix": (b, hc)},
                   outputs={"x": (b, h)}, **kw),
        _absent_op("hc", "hc_prenorm", stage, inputs={"hc_trunk": (b, hc, h)}, outputs={"hc_mixes": (b, mixes)},
                   weights={f"hc_{site}_fn": (mixes, hc * h)}, **kw),
        _absent_op("hc", "hc_split_mixes", stage, inputs={"hc_mixes": (b, mixes)},
                   outputs={"hc_pre_mix": (b, hc), "hc_post_mix": (b, hc), "hc_comb": (b, hc, hc)},
                   weights={f"hc_{site}_scale": (3,), f"hc_{site}_base": (mixes,)}, **kw),
        _absent_op("hc", "hc_sinkhorn", stage, inputs={"hc_comb": (b, hc, hc)}, outputs={"hc_comb": (b, hc, hc)}, **kw),
    ]


def _hc_post(site: str, stage: str, b: int, h: int, attrs: Mapping[str, Any]) -> PlanOp:
    hc = attrs["hc_mult"]
    return _absent_op("hc", "hc_post", stage, inputs={"x": (b, h), "hc_trunk": (b, hc, h), "hc_post_mix": (b, hc),
                                                      "hc_comb": (b, hc, hc)},
                      outputs={"hc_trunk": (b, hc, h)}, attrs=dict(attrs, site=site))


def _decoder_layer(layer: int, *, b: int, d: Mapping[str, tuple[int, str]], cfg: Mapping[str, Any],
                   context: int, dtype: str, attn: AttentionImpl, stage_moe: str = "moe",
                   n_routed: int | None = None, topk: int | None = None,
                   hc: Mapping[str, Any] | None = None, rows: int = 1) -> list[PlanOp]:
    """One decoder layer. `hc` (hc_attrs): the sub-layers add no residual; each is wrapped by its hc site ops."""
    v = {k: val for k, (val, _) in d.items()}
    h, heads, kvh, hd = v["hidden_size"], v["num_attention_heads"], v["num_key_value_heads"], v["head_dim"]
    ql, groups, ol = v["q_lora_rank"], v["o_groups"], v["o_lora_rank"]
    n_routed = n_routed or v["n_routed_experts"]
    topk = topk or v["num_experts_per_tok"]
    inter = v["moe_intermediate_size"]
    shared = v["n_shared_experts"]
    act_blocker = ((f"swiglu_limit={cfg['swiglu_limit']} clamp is not applied by silu_mul_task_impl (BF16 "
                    "weights); packed weights fuse it into the w13 epilogue",)
                   if cfg.get("swiglu_limit") else ())
    residual = {} if hc else {"residual": (b, h)}
    residual_layer = "linear_layer" if hc else "linear_with_residual_layer"
    tail = [_hc_post("ffn", stage_moe, b, h, hc)] if hc else []

    ops = [
        _task_op("rmsnorm_layer", "attn_norm", "attn", b, inputs={"x": (b, h)}, outputs={"x_norm": (b, h)},
                 weights={"attn_norm.weight": (h,)}),
        _task_op("linear_layer", "q_a_kv_proj", "attn", b, inputs={"x_norm": (b, h)},
                 outputs={"q_a_kv": (b, ql + kvh * hd)}, weights={"Wq.A|Wkv.A": (ql + kvh * hd, h)},
                 notes=("Wq.A and Wkv.A fused as attn.py q_a_kv_swa_proj",)),
        _task_op("rmsnorm_layer", "q_a_norm", "attn", b, inputs={"q_a": (b, ql)}, outputs={"q_a_norm": (b, ql)},
                 weights={"Wq.norm.weight": (ql,)}),
        _task_op("linear_layer", "q_b_proj", "attn", b, inputs={"q_a_norm": (b, ql)},
                 outputs={"q": (b, heads * hd)}, weights={"Wq.B": (heads * hd, ql)},
                 notes=("attn.py fuses the indexer q_B here on index source layers; the sparse path plans it as "
                        "index_q_proj, the dense path has no indexer",)),
    ]
    spec = AttentionSpec(layer=layer, batch=b, context=context, num_heads=heads, num_kv_heads=kvh, head_dim=hd,
                         qk_rope_head_dim=v["qk_rope_head_dim"], dtype=dtype, q=(b, heads * hd), kv=(b, kvh * hd),
                         attn_out=(b, heads * hd), kv_cache=(context, kvh, hd), cfg=cfg, rows=rows)
    attn_ops = attn(spec)
    ops[3:3] = [op for op in attn_ops if op.name in _BEFORE_Q_B]
    ops += [op for op in attn_ops if op.name not in _BEFORE_Q_B]
    if hc:
        ops[0:0] = _hc_site("attn", "attn", b, h, hc)
    ops += [
        _absent_op("inverse_rope", "attn_inverse_rope", "attn", inputs={"attn_out": (b, heads * hd)},
                   outputs={"attn_out": (b, heads * hd)}, weights=_rope_tables(context, v["qk_rope_head_dim"])),
        _task_op("linear_layer", "wv_group", "attn", b, inputs={"attn_out": (b, heads * hd)},
                 outputs={"wv": (b, groups * ol)}, weights={"Wv.group": (ol, v["wv_group_dim"])}, repeat=groups,
                 notes=(f"{groups} linear tasks, one per o_group slice of attn_out",)),
        _task_op(residual_layer, "o_proj", "attn", b, inputs={"wv": (b, groups * ol)} | residual,
                 outputs={"x": (b, h)}, weights={"out_proj": (h, groups * ol)}),
        *([_hc_post("attn", "attn", b, h, hc), *_hc_site("ffn", stage_moe, b, h, hc)] if hc else []),
        _task_op("rmsnorm_layer", "ffn_norm", stage_moe, b, inputs={"x": (b, h)}, outputs={"x_norm": (b, h)},
                 weights={"ffn_norm.weight": (h,)}),
    ]
    if stage_moe == "mlp":  # a dense layer (first_k_dense_replace)
        di = v["intermediate_size"]
        return ops + [
            _task_op("linear_layer", "mlp_w13", "mlp", b, inputs={"x_norm": (b, h)}, outputs={"gate_up": (b, 2 * di)},
                     weights={"mlp.w13": (2 * di, h)}),
            _task_op("silu_mul_layer", "mlp_act", "mlp", b, inputs={"gate_up": (b, 2 * di)},
                     outputs={"act": (b, di)}, blockers=act_blocker),
            _task_op(residual_layer, "mlp_w2", "mlp", b, inputs={"act": (b, di)} | residual,
                     outputs={"x": (b, h)}, weights={"mlp.w2": (h, di)}),
        ] + tail
    return ops + [
        _task_op("linear_layer", "router_gate", stage_moe, b, inputs={"x_norm": (b, h)},
                 outputs={"router_logits": (b, n_routed)}, weights={"gate.weight": (n_routed, h)}),
        _absent_op("moe_router_topk", "router_topk", stage_moe, inputs={"router_logits": (b, n_routed)},
                   outputs={"topk_weight": (b, topk), "routing_indices": (n_routed, b), "moe_mask": (n_routed + 1,)},
                   weights={"gate.bias": (n_routed,)}),
        _task_op("linear_layer", "shared_w13", stage_moe, b, inputs={"x_norm": (b, h)},
                 outputs={"shared_gate_up": (b, 2 * shared * inter)},
                 weights={"shared_experts.w13": (2 * shared * inter, h)}),
        _task_op("silu_mul_layer", "shared_act", stage_moe, b, inputs={"shared_gate_up": (b, 2 * shared * inter)},
                 outputs={"shared_act": (b, shared * inter)}, blockers=act_blocker),
        _task_op(residual_layer, "shared_w2", stage_moe, b,
                 inputs={"shared_act": (b, shared * inter)} | residual, outputs={"x_shared": (b, h)},
                 weights={"shared_experts.w2": (h, shared * inter)}),
        _task_op("moe_w13_linear_layer", "experts_w13", stage_moe, b,
                 inputs={"x_norm": (b, h), "routing_indices": (n_routed, b), "moe_mask": (n_routed + 1,)},
                 outputs={"expert_gate_up": (b, topk, 2 * inter)}, weights={"experts.w13": (n_routed, 2 * inter, h)}),
        _task_op("moe_silu_mul_layer", "experts_act", stage_moe, b, inputs={"expert_gate_up": (b, topk, 2 * inter)},
                 outputs={"expert_act": (b, topk, inter)}, blockers=act_blocker),
        _task_op("moe_w2_linear_layer", "experts_w2", stage_moe, b,
                 inputs={"expert_act": (b, topk, inter), "routing_indices": (n_routed, b),
                         "moe_mask": (n_routed + 1,)},
                 outputs={"expert_out": (b, topk, h)}, weights={"experts.w2": (n_routed, h, inter)}),
        _absent_op("moe_combine", "moe_combine", stage_moe,
                   inputs={"expert_out": (b, topk, h), "topk_weight": (b, topk), "x_shared": (b, h)},
                   outputs={"x": (b, h)}),
    ] + tail


def build_v41_graph(cfg: dict, *, batch: int = 1, seq_len: int, max_new: int, dtype: str = "bf16",
                    device: str = "cpu", include_mtp: bool = False,
                    attention_impl: AttentionImpl | None = None, argmax_tasks: int = 1,
                    weights: str | None = None, drop_engram_layers: bool | tuple[int, ...] = False,
                    hc: bool | None = None, rows: int = 1) -> GraphPlan:
    """The decode-step plan of DeepSeek-V4.1 for the owned SM90 device runtime. No CUDA call.

    `dtype` is the activation dtype and `weights` the weight format (WEIGHT_FORMATS; default "w4a8" when the config
    declares the release quantization, else "bf16"): the dtype policy above DTYPE_BYTES.

    `argmax_tasks` is the argmax_partial width; upstream builders use `mpk.num_workers`, which only the
    device knows (132 SMs on H200 give the worker count `utils.get_configurations_from_gpu` returns).

    `drop_engram_layers` explicitly opts into the incomplete decoder. The omitted lookups remain in `unmodeled`.

    `hc` carries the hyper-connection trunk (HC_OPS) when the config has `hc_mult` > 1, the default; False leaves
    the single residual stream, and `hc_mult` stays in `unmodeled`.

    `rows` (R, 1..R_MAX) is the tokens of one request in the pass: the DSpark verify (k + 1) or draft (k) block.
    Every per-token tensor has R rows (docs/reports/dspark-multirow.md, the frozen shape table) and the SWA and
    compressor rings gain R_MAX slots. R = 1 is the decode plan, op for op.

    With the trunk, every configured Engram layer below num_hidden_layers that is not dropped runs Engram: one
    engram_ngram after the embedding produces the step's window, and the layer starts with hash, host-resident
    gather, projection and the gate on the trunk (builders/engram.py build_decoder_engram_ops). Without the trunk
    the gate has nothing to gate, and `engram_layer_ids` stays in `unmodeled` (the refusal).
    """
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"dtype={dtype!r}: the owned SM90 linear and MoE tasks are {sorted(DTYPE_BYTES)} only")
    weights = weights or ("w4a8" if releases_packed(cfg) else "bf16")
    if weights not in WEIGHT_FORMATS:
        raise ValueError(f"weights={weights!r}: the weight formats are {WEIGHT_FORMATS}")
    if batch < 1 or seq_len < 1 or max_new < 1:
        raise ValueError(f"batch={batch}, seq_len={seq_len}, max_new={max_new} must all be >= 1")
    if not 1 <= rows <= R_MAX or (rows > 1 and batch != 1):
        raise ValueError(f"rows={rows}: 1..{R_MAX} rows of one request (batch={batch})")
    t = _text_config(cfg)
    d = derive_dims(t)
    v = {k: val for k, (val, _) in d.items()}
    nbytes = DTYPE_BYTES[dtype]
    context = seq_len + max_new
    if context > _get(t, "max_position_embeddings"):
        raise ValueError(f"seq_len + max_new = {context} exceeds max_position_embeddings")
    attn = _resolve_attention_impl(attention_impl)
    h, vocab, b = v["hidden_size"], v["vocab_size"], batch * rows
    if hc is None:
        hc = int(t.get("hc_mult") or 1) > 1
    if hc and t.get("hc_shifted", True) is not True:
        raise ValueError("hc_shifted false needs the hc_head tensors (DeepInfer HCHead); this plan models the shifted "
                         "form V4.1 ships")
    hca = hc_attrs(t) if hc else None

    ops: list[PlanOp] = [
        _task_op("embed_layer", "embedding", "embed", b, inputs={"tokens": (b, 1)}, outputs={"x": (b, h)},
                 weights={"embed_tokens": (vocab, h)}),
    ]
    if hca:  # hc.py expand_to_mhc and _make_identity_pre_mix: every stream the embedding, pre mix one-hot on 0
        ops.append(_absent_op("hc", "hc_expand", "hc", inputs={"x": (b, h)},
                              outputs={"hc_trunk": (b, hca["hc_mult"], h), "hc_pre_mix": (b, hca["hc_mult"])},
                              attrs=dict(hca)))
    layer_ops: list[tuple[int | None, list[PlanOp]]] = [(None, ops)]
    for layer in range(v["num_hidden_layers"]):
        stage = "mlp" if layer < v["first_k_dense_replace"] else "moe"
        layer_ops.append((layer, _decoder_layer(layer, b=b, d=d, cfg=t, context=context, dtype=dtype, attn=attn,
                                                stage_moe=stage, hc=hca, rows=rows)))
    head = [_absent_op("hc", "hc_pre_apply", "hc", inputs={"hc_trunk": (b, hca["hc_mult"], h),
                                                           "hc_pre_mix": (b, hca["hc_mult"])},
                       outputs={"x": (b, h)}, attrs=dict(hca, site="head"))] if hca else []
    head += [
        _task_op("rmsnorm_layer", "final_norm", "head", b, inputs={"x": (b, h)}, outputs={"x_norm": (b, h)},
                 weights={"norm.weight": (h,)}),
        _task_op("linear_layer", "lm_head", "head", b, inputs={"x_norm": (b, h)}, outputs={"logits": (b, vocab)},
                 weights={"lm_head": (vocab, h)}),
        _task_op("argmax_partial_layer", "argmax_partial", "head", b, inputs={"logits": (b, vocab)},
                 outputs={"partial_value": (b, argmax_tasks), "partial_index": (b, argmax_tasks)}),
        _task_op("argmax_reduce_layer", "argmax_reduce", "head", b,
                 inputs={"partial_value": (b, argmax_tasks), "partial_index": (b, argmax_tasks)},
                 outputs={"token": (b, 1)}),
    ]
    layer_ops.append((None, head))
    dropped = select_layers(cfg, drop_engram_layers)
    engram_layers = tuple(int(layer) for layer in t.get("engram_layer_ids", ())
                          if int(layer) < v["num_hidden_layers"] and int(layer) not in dropped) if hca else ()
    if engram_layers:
        from superinfer.mpk.builders.engram import build_decoder_engram_ops, build_ngram_op

        ops.append(build_ngram_op(cfg, batch=b))  # ops is the embed group: after hc_expand, before layer 0
        for layer, group in layer_ops:
            if layer in engram_layers:
                group[0:0] = build_decoder_engram_ops(cfg, layer=layer, batch=b, weights=weights)
    if include_mtp:
        n_main = v["num_hidden_layers"]
        for k in range(v["num_nextn_predict_layers"]):
            layer = n_main + k
            mtp = [
                _task_op("rmsnorm_layer", "mtp_enorm", "mtp", b, inputs={"emb": (b, h)}, outputs={"emb_norm": (b, h)},
                         weights={"enorm.weight": (h,)}),
                _task_op("rmsnorm_layer", "mtp_hnorm", "mtp", b, inputs={"x": (b, h)}, outputs={"x_norm": (b, h)},
                         weights={"hnorm.weight": (h,)}),
                _task_op("linear_layer", "mtp_eh_proj", "mtp", b, inputs={"emb_x": (b, 2 * h)}, outputs={"x": (b, h)},
                         weights={"eh_proj": (h, 2 * h)},
                         notes=("DSpark draft semantics (dspark_block_size, dspark_markov_rank) are not modelled",)),
            ]
            mtp += _decoder_layer(layer, b=b, d=d, cfg=t, context=context, dtype=dtype, attn=attn, stage_moe="mtp",
                                  n_routed=v.get("dspark_n_routed_experts"), topk=v.get("dspark_num_experts_per_tok"),
                                  rows=rows)
            mtp += [
                _task_op("rmsnorm_layer", "mtp_norm", "mtp", b, inputs={"x": (b, h)}, outputs={"x_norm": (b, h)},
                         weights={"mtp_norm.weight": (h,)}),
                _task_op("linear_layer", "mtp_head", "mtp", b, inputs={"x_norm": (b, h)},
                         outputs={"logits": (b, vocab)}, notes=("shares lm_head; no weight counted",)),
            ]
            layer_ops.append((layer, mtp))

    flat: list[PlanOp] = []
    for layer, group in layer_ops:
        for op in group:
            op = replace(op, layer=layer, index=len(flat), dtype=dtype, weight_format=weights)
            flat.append(_op_bytes(op, nbytes))

    n_kv_layers = v["num_hidden_layers"] + (v["num_nextn_predict_layers"] if include_mtp else 0)
    # The runtime pages K and V separately; V4.1's single KV vector therefore costs two caches.
    kv_cache_bytes = n_kv_layers * 2 * batch * context * v["num_key_value_heads"] * v["head_dim"] * nbytes
    unmodeled = _unmodeled(t, cfg, _UNMODELED_SPARSE if attn is sparse_attention else _UNMODELED)
    if hca:
        unmodeled.pop("hc_mult", None)
    if engram_layers:
        unmodeled.pop("engram_layer_ids", None)
    if dropped:
        retained = set(t.get("engram_layer_ids", ())) - set(dropped) - set(engram_layers)
        unmodeled["engram_layer_ids"] = subset_line(dropped) + (
            f"; retained Engram layers {','.join(map(str, sorted(retained)))} remain unsupported" if retained else "")
    return GraphPlan(
        model_type=str(t.get("model_type", cfg.get("model_type", ""))), batch=batch, seq_len=seq_len, max_new=max_new,
        dtype=dtype, device=device, target_cc=TARGET_CC, attention_impl=_qualname(attn),
        include_mtp=include_mtp, ops=flat, derived=d,
        unmodeled=unmodeled, dropped_engram_layers=dropped, engram_layer_ids=engram_layers,
        dropped_engram_tables=tuple(table for table in tables_from_config(cfg) if table.layer in dropped) if dropped else (),
        kv_cache_bytes=kv_cache_bytes, weights=weights, rows=rows,
    )


def _unmodeled(t: Mapping[str, Any], cfg: Mapping[str, Any], table: Mapping[str, str]) -> dict[str, str]:
    """The config keys of `table` present in the config, the Engram reason with this config's largest table size."""
    out = {k: why for k, why in table.items() if k in t or k in cfg}
    if not t.get("engram_layer_ids", cfg.get("engram_layer_ids")):
        out.pop("engram_layer_ids", None)
    if "engram_layer_ids" in out and t.get("engram_num_embeddings") and t.get("engram_head_dim"):
        rows, dim = max(int(n) for n in t["engram_num_embeddings"]), int(t["engram_head_dim"])
        size = f" (up to {rows} x {dim} = {_gb(rows * dim * DTYPE_BYTES['bf16'])}; one H200 has {_gb(H200_HBM_BYTES)})"
        out["engram_layer_ids"] = out["engram_layer_ids"].replace("engram_head_dim bf16", "engram_head_dim bf16" + size)
    return out


def _qualname(fn: Callable[..., Any]) -> str:
    module = getattr(fn, "__module__", None) or "?"
    if module == "__main__":  # python -m superinfer.mpk.builders.deepseek_v4_1
        module = f"{_PACKAGE}.deepseek_v4_1"
    return f"{module}.{getattr(fn, '__qualname__', repr(fn))}"


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def format_plan(plan: GraphPlan, *, ranks: int = 8) -> str:
    require_drop_records(plan)
    lines = [f"model: {plan.model_type}  target_cc={plan.target_cc}  batch={plan.batch}  seq_len={plan.seq_len}  "
             f"max_new={plan.max_new}  dtype={plan.dtype}  weights={plan.weights}  device={plan.device}  "
             f"mtp={plan.include_mtp}" + (f"  rows={plan.rows}" if plan.rows > 1 else ""),
             f"attention_impl: {plan.attention_impl}", "", "derived:"]
    lines += [f"  {k} = {val}  <- {src}" for k, (val, src) in plan.derived.items()]
    lines += ["", f"ops: {len(plan.ops)}  (layer 0, the head and the first MTP layer shown; the other layers repeat them)"]
    shown = {next((op.layer for op in plan.ops if op.layer is not None), None),
             next((op.layer for op in plan.ops if op.stage == "mtp"), None)}
    for op in plan.ops:
        if op.layer not in shown | {None}:
            continue
        shapes = " ".join(f"{k}{list(s)}" for k, s in op.outputs.items())
        rep = f" x{op.repeat}" if op.repeat > 1 else ""
        flag = " BLOCKED" if op.blockers else ""
        lines.append(f"  [{op.index:4d}] L{'-' if op.layer is None else op.layer:<3} {op.name:<18} "
                     f"{op.kernel or 'MISSING':<36}{rep} -> {shapes}  params {op.param_bytes}{flag}")
    lines += ["", "kernels resolved (register name -> TaskType, impl @ header):"]
    lines += [f"  {t.register_name} -> {t.task_type}, {t.impl} @ tasks/{t.header}" for t in plan.tasks]
    missing = sorted({op.name for op in plan.missing})
    lines += ["", f"missing SM90 tasks: {len(plan.missing)} ops ({len(missing)} kinds)"]
    lines += [f"  {name}: {next(op for op in plan.missing if op.name == name).blockers[0]}" for name in missing]
    other = sorted({(op.name, bl) for op in plan.blocked if op.kernel for bl in op.blockers})
    lines += ["", f"resolved but blocked: {len({op.index for op in plan.blocked if op.kernel})} ops"]
    lines += [f"  {name}: {bl}" for name, bl in other]
    lines += ["", "not modelled (config keys present):"] + [f"  {k}: {why}" for k, why in plan.unmodeled.items()]
    lines += dropped_table_lines(plan, ranks)
    total = plan.param_bytes + plan.kv_cache_bytes + plan.peak_activation_bytes
    lines += ["", f"param bytes: {plan.param_bytes} ({_gb(plan.param_bytes)})",
              f"kv cache bytes: {plan.kv_cache_bytes} ({_gb(plan.kv_cache_bytes)})",
              f"peak activation bytes (largest op inputs+outputs): {plan.peak_activation_bytes}",
              f"one H200 ({_gb(H200_HBM_BYTES)} HBM): {'fits' if total <= H200_HBM_BYTES else 'DOES NOT FIT'} "
              f"({_gb(total)} needed)"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, type=Path, help="checkpoint config.json")
    p.add_argument("--seq-len", required=True, type=int)
    p.add_argument("--max-new", required=True, type=int)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--rows", type=int, default=1, help="tokens of one request per pass (DSpark verify/draft block)")
    p.add_argument("--dtype", default="bf16", help="activation dtype")
    p.add_argument("--weights", choices=WEIGHT_FORMATS, help="weight format (default: w4a8 for the release quantization)")
    p.add_argument("--include-mtp", action="store_true")
    p.add_argument("--drop-engram-layers", nargs="?", const=True, default=False, type=parse_layers,
                   metavar="LAYERS", help="omit the named Engram layers (bare flag: all configured layers)")
    p.add_argument("--print-plan", action="store_true", help="human-readable plan")
    p.add_argument("--ranks", type=int, default=8, help="rank count for dropped Engram table ownership")
    p.add_argument("--json", action="store_true", help="the full plan as JSON")
    a = p.parse_args(argv)
    plan = build_v41_graph(json.loads(a.config.read_text()), batch=a.batch, seq_len=a.seq_len, max_new=a.max_new,
                           dtype=a.dtype, include_mtp=a.include_mtp, weights=a.weights,
                           drop_engram_layers=a.drop_engram_layers, rows=a.rows)
    if a.json:
        print(json.dumps(plan.as_json(), indent=1))
    else:
        print(format_plan(plan, ranks=a.ranks) if a.print_plan else
              f"{len(plan.ops)} ops, {len(plan.kernels)} kernels, {len(plan.missing)} missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Bind a DeepSeek-V4.1 checkpoint on disk to the weights a `GraphPlan` owns (docs/mpk-v41-run.md §10 I-2).

`open_checkpoint` reads `config.json` and the header of every safetensors shard, never a tensor payload.
`map_parameters` resolves each plan weight key (`deepseek_v4_1.py` `PlanOp.weights`) to checkpoint tensor
names. `load_shard` maps one shard and returns zero-copy views, for inspection and tests: the serving loader is
`superinfer.engine._safetensors.load_checkpoint`. `--synthetic DIR` writes a small BF16 checkpoint with the
released names for the no-GPU path. Torch is imported only for a CUDA `load_shard`.

The tensor-name scheme is the released checkpoint's own (`layers.{L}.attn.wq_a.weight`, `ffn.experts.{e}.w1`),
the one `deepinfer/hugging_face/names.py` loads; the DeepSeek-V3 HF names (`kv_a_proj_with_mqa`, `q_b_proj`,
`o_proj`) are accepted as aliases when the native name is absent. `docs/checkpoint-v41.md` lists both.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import struct
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from superinfer.mpk.builders import packed
from superinfer.mpk.builders.deepseek_v4_1 import releases_packed  # noqa: F401  (re-exported: the policy's test)

INDEX = "model.safetensors.index.json"
FIXTURE_CONFIG = Path(__file__).resolve().parents[3] / "tests/server/models/checkpoints/deepseek_v4_1/config.json"
# The release checkpoint's text-model tensors, from its 48 shard headers at the pinned revision (name, dtype, shape,
# and the expert count of an `.experts.{e}.` row); the vision tower is left out. docs/reports/g0-storage-map.md.
RELEASE_TENSORS = FIXTURE_CONFIG.with_name("tensors.tsv")

# safetensors dtype -> numpy storage dtype. numpy has no bf16/fp8: those come back as same-width raw bits,
# and `TensorInfo.dtype` keeps the real type.
_NUMPY = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F64": np.float64, "F8_E4M3": np.uint8,
          "F8_E5M2": np.uint8, "F8_E8M0": np.uint8, "I8": np.int8, "U8": np.uint8, "I16": np.int16,
          "I32": np.int32, "I64": np.int64, "BOOL": np.bool_}
_TORCH = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "F8_E4M3": "float8_e4m3fn",
          "F8_E5M2": "float8_e5m2", "F8_E8M0": "float8_e8m0fnu", "I8": "int8", "U8": "uint8", "I16": "int16",
          "I32": "int32", "I64": "int64", "BOOL": "bool"}
_WIDTH = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "I8": 1, "F8_E8M0": 1, "U8": 1}
# safetensors dtype -> the torch dtype a loader holds its bytes as: packed codes and scales stay uint8, never converted
LOAD_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F8_E4M3": "uint8", "I8": "uint8",
               "U8": "uint8", "F8_E8M0": "uint8"}
# The plan's dtype policy is stated once, in deepseek_v4_1 (above DTYPE_BYTES). Here it is the storage map_parameters
# accepts. Activations: plan dtype -> its safetensors dtype. Weights: plan weight format -> the safetensors dtypes a
# mapped tensor may be stored in. "w4a8" adds the release's packed codes: F8_E4M3 for the dense projections and I8
# (E2M1 pairs) for the experts, each with its F8_E8M0 `.scale` sibling. config.json spelling -> plan dtype.
_ACTIVATION_DTYPE = {"bf16": "BF16"}
_PLAN_DTYPE = {"bf16": {"BF16"}, "w4a8": {"BF16", "F8_E4M3", "I8"}}
_CONFIG_DTYPE = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
# Stored wider than the plan and cast on load: V4.1 keeps gate.bias (and attn_sink, hc_*) in F32.
_WIDER = {"F32"}


class CheckpointError(RuntimeError):
    """A checkpoint that cannot feed the plan. The message is one line and names the missing piece."""


class MissingShardError(CheckpointError):
    pass


class UnmappedOpError(CheckpointError):
    pass


class DtypeMismatchError(CheckpointError):
    pass


class FusionError(CheckpointError):
    """Uploaded checkpoint tensors that do not fuse into a plan weight."""


class PackedRefusalError(CheckpointError):
    """A narrow checkpoint tensor that cannot stay packed (`packed.PackedLayoutError`), named in one line."""


@dataclass(frozen=True, slots=True)
class TensorInfo:
    shard: str
    dtype: str  # safetensors spelling: BF16, F8_E4M3, I8 ...
    shape: tuple[int, ...]
    offsets: tuple[int, int]  # payload byte range after the header

    @property
    def nbytes(self) -> int:
        return self.offsets[1] - self.offsets[0]


@dataclass(frozen=True)
class CheckpointIndex:
    root: Path
    config: dict[str, Any]
    shards: list[str]  # file names, in index order
    tensors: Mapping[str, TensorInfo]

    @property
    def dtype(self) -> str | None:
        """The config's declared dtype (`dtype`, else `torch_dtype`), e.g. "bfloat16"; None if unstated."""
        return self.config.get("dtype") or self.config.get("torch_dtype")

    @property
    def total_bytes(self) -> int:
        """Tensor payload bytes across every shard, summed from the headers."""
        return sum(t.nbytes for t in self.tensors.values())

    def tensor_names(self, prefix: str = "") -> list[str]:
        return sorted(name for name in self.tensors if name.startswith(prefix))

    def resolve(self, name: str) -> str | None:
        """`name` as stored: with or without the optional `model.` namespace."""
        for candidate in (name, f"model.{name}", name.removeprefix("model.")):
            if candidate in self.tensors:
                return candidate
        return None


def release_index(config: Mapping[str, Any] | None = None) -> CheckpointIndex:
    """A header-only CheckpointIndex of the release: every text-model tensor at its release dtype and shape
    (`RELEASE_TENSORS`), payload offsets laid end to end in one notional shard. No payload exists, so it maps and
    sizes plans (`map_parameters`, `ParameterMap.resident_bytes`) but loads nothing. `config` defaults to the
    release config (`FIXTURE_CONFIG`)."""
    tensors: dict[str, TensorInfo] = {}
    offset = 0
    for line in RELEASE_TENSORS.read_text().splitlines():
        name, dtype, dims, *experts = line.split("\t")
        shape = tuple(int(d) for d in dims.split(","))
        nbytes = math.prod(shape) * _WIDTH[dtype]
        for e in range(int(experts[0])) if experts else (None,):
            tensors[name if e is None else name.replace("{e}", str(e))] = TensorInfo(
                "release", dtype, shape, (offset, offset + nbytes))
            offset += nbytes
    return CheckpointIndex(RELEASE_TENSORS.parent, dict(config or json.loads(FIXTURE_CONFIG.read_text())),
                           ["release"], tensors)


def _read_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(length))
    header.pop("__metadata__", None)
    return header


def _missing_shard(root: Path, shard: str, total: int, missing: int) -> MissingShardError:
    return MissingShardError(f"checkpoint shard missing: {root / shard} ({missing} of {total} shards named by "
                             f"{INDEX} are absent)")


def open_checkpoint(path: str | Path) -> CheckpointIndex:
    """Index `config.json` and every shard's header. Raises MissingShardError naming the first absent shard."""
    root = Path(path)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise CheckpointError(f"checkpoint missing: {config_path}")
    config = json.loads(config_path.read_text())
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        tensors = {}
        for shard, header in manifest["headers"].items():
            for name, entry in _read_header(Path(header)).items():
                tensors[name] = TensorInfo(shard, entry["dtype"], tuple(entry["shape"]), tuple(entry["data_offsets"]))
        return CheckpointIndex(root, config, list(manifest["headers"]), tensors)
    index_path = root / INDEX
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
        shards = list(dict.fromkeys(weight_map.values()))
        absent = [s for s in shards if not (root / s).is_file()]
        if absent:
            raise _missing_shard(root, absent[0], len(shards), len(absent))
    else:
        weight_map = {}
        shards = [p.name for p in sorted(root.glob("*.safetensors"))]
        if not shards:
            raise CheckpointError(f"checkpoint missing: {index_path} (and no *.safetensors in {root})")
    tensors: dict[str, TensorInfo] = {}
    for shard in shards:
        for name, entry in _read_header(root / shard).items():
            tensors[name] = TensorInfo(shard, entry["dtype"], tuple(entry["shape"]), tuple(entry["data_offsets"]))
    for name, shard in weight_map.items():
        if name not in tensors or tensors[name].shard != shard:
            raise CheckpointError(f"{INDEX} puts {name} in {shard}, whose header does not hold it")
    return CheckpointIndex(root, config, shards, tensors)


# --- parameter map -----------------------------------------------------------------------------------------------

@dataclass
class ParameterMap:
    """Checkpoint tensor -> the plan weight it feeds. Many tensors may feed one weight (`experts.w13` is every
    expert's w1 then w3): they concatenate along dim 0 in `entries` order; nothing is reshaped at map time."""

    entries: dict[str, tuple[int, str]] = field(default_factory=dict)  # tensor name -> (op_index, weight_key)
    unmapped_ops: list[str] = field(default_factory=list)  # "<op name>#<op index>", one per op missing a tensor
    unused_tensors: list[str] = field(default_factory=list)  # checkpoint tensors no plan op reads
    reasons: dict[str, str] = field(default_factory=dict)  # unmapped op -> the weight key and what is missing
    # packed=True: narrow code tensor -> its record; scale tensor -> the code tensor it scales
    packed: dict[str, packed.PackedTensor] = field(default_factory=dict)
    scale_of: dict[str, str] = field(default_factory=dict)
    nbytes: dict[str, int] = field(default_factory=dict)  # stored bytes of every entry and scale
    config: Mapping[str, Any] = field(default_factory=dict)  # the checkpoint's config.json: what COMPUTED_WEIGHTS read
    shapes: dict[str, tuple[str, tuple[int, ...]]] = field(default_factory=dict)  # entry and scale -> (dtype, shape)

    def resident_bytes(self) -> int:
        """Stored bytes a runtime of this plan keeps: every mapped tensor and scale, at its checkpoint width. For a
        plan shard (one pipeline rank, `builders.shard`) that is the rank's own weights only."""
        return sum(self.nbytes.values())

    def skips(self, name: str) -> bool:
        """True when the loader streams `name` past the runtime: no op of this plan (or plan shard) reads it."""
        return name not in self.entries and name not in self.scale_of and name in self.unused_tensors

    def covers(self, op_index: int) -> bool:
        """True when op `op_index` owns weights and every one of them is mapped."""
        mapped = any(i == op_index for i, _ in self.entries.values())
        return mapped and not any(label.endswith(f"#{op_index}") for label in self.unmapped_ops)

    def require_complete(self) -> None:
        if self.unmapped_ops:
            first = self.unmapped_ops[0]
            raise UnmappedOpError(f"{len(self.unmapped_ops)} plan ops have no checkpoint tensor (first: {first}: "
                                  f"{self.reasons[first]})")


# Plan weight key -> candidate name lists; each list is one concatenation, the first list fully present wins.
# `{p}` is the layer prefix (`layers.{L}` or `mtp.{k}`); `{e}` expands over experts. The first list is the
# released V4.1 name, the rest DeepSeek-V3 HF aliases.
_LAYER_RULES: dict[str, tuple[tuple[str, ...], ...]] = {
    "attn_norm.weight": (("{p}.attn_norm.weight",), ("{p}.input_layernorm.weight",)),
    "Wq.A|Wkv.A": (
        ("{p}.attn.wq_a.weight", "{p}.attn.wkv.weight"),
        ("{p}.self_attn.q_a_proj.weight", "{p}.self_attn.kv_a_proj_with_mqa.weight"),
    ),
    # the KV half alone: the DSpark front's draft-window projection (dspark_draft.window_store_ops)
    "Wkv.A": (("{p}.attn.wkv.weight",), ("{p}.self_attn.kv_a_proj_with_mqa.weight",)),
    "Wq.norm.weight": (("{p}.attn.q_norm.weight",), ("{p}.self_attn.q_a_layernorm.weight",)),
    "Wq.B": (("{p}.attn.wq_b.weight",), ("{p}.self_attn.q_b_proj.weight",)),
    "kv_norm.weight": (("{p}.attn.kv_norm.weight",), ("{p}.self_attn.kv_a_layernorm.weight",)),
    "Wv.group": (("{p}.attn.wo_a.weight",),),
    "out_proj": (("{p}.attn.wo_b.weight",), ("{p}.self_attn.o_proj.weight",)),
    "ffn_norm.weight": (("{p}.ffn_norm.weight",), ("{p}.post_attention_layernorm.weight",)),
    "mlp.w13": (("{p}.ffn.w1.weight", "{p}.ffn.w3.weight"), ("{p}.mlp.gate_proj.weight", "{p}.mlp.up_proj.weight")),
    "mlp.w2": (("{p}.ffn.w2.weight",), ("{p}.mlp.down_proj.weight",)),
    "gate.weight": (("{p}.ffn.gate.weight",), ("{p}.mlp.gate.weight",)),
    "gate.bias": (("{p}.ffn.gate.bias",), ("{p}.mlp.gate.e_score_correction_bias",)),
    "attn_sink": (("{p}.attn.attn_sink",),),
    # the KV and indexer front end (deepinfer/hugging_face/names.py:51-57): the compressor on KV source layers,
    # the index query and head weights on index source layers, the index-key projection on KV source layers
    "compressor.wgate|compressor.wkv": (("{p}.attn.compressor.wgate.weight", "{p}.attn.compressor.wkv.weight"),),
    "compressor.wkv": (("{p}.attn.compressor.wkv.weight",),),
    "compressor.norm.weight": (("{p}.attn.compressor.norm.weight",),),
    "indexer.wq_b": (("{p}.attn.indexer.wq_b.weight",),),
    "indexer.weights_proj": (("{p}.attn.indexer.weights_proj.weight",),),
    "indexer.wk": (("{p}.attn.indexer.wk.weight",),),
    "indexer.k_norm.weight": (("{p}.attn.indexer.k_norm.weight",),),
    "shared_experts.w13": (
        ("{p}.ffn.shared_experts.w1.weight", "{p}.ffn.shared_experts.w3.weight"),
        ("{p}.mlp.shared_experts.gate_proj.weight", "{p}.mlp.shared_experts.up_proj.weight"),
    ),
    "shared_experts.w2": (("{p}.ffn.shared_experts.w2.weight",), ("{p}.mlp.shared_experts.down_proj.weight",)),
    "experts.w13": (
        ("{p}.ffn.experts.{e}.w1.weight", "{p}.ffn.experts.{e}.w3.weight"),
        ("{p}.mlp.experts.{e}.gate_proj.weight", "{p}.mlp.experts.{e}.up_proj.weight"),
    ),
    "experts.w2": (("{p}.ffn.experts.{e}.w2.weight",), ("{p}.mlp.experts.{e}.down_proj.weight",)),
    "mtp_norm.weight": (("{p}.norm.weight",), ("{p}.shared_head.norm.weight",)),
    # the DSpark heads (builders/dspark_heads.py): main_proj/main_norm on mtp.0, the Markov and confidence heads on
    # the last mtp block
    "dspark.main_proj": (("{p}.main_proj.weight",),),
    "dspark.main_norm.weight": (("{p}.main_norm.weight",),),
    "dspark.markov_embed": (("{p}.markov_head.embed.weight",),),
    "dspark.markov_head": (("{p}.markov_head.head.weight",),),
    "dspark.confidence": (("{p}.confidence_head.proj.weight",),),
}
_GLOBAL_RULES: dict[str, tuple[tuple[str, ...], ...]] = {
    "embed_tokens": (("embed.weight",), ("embed_tokens.weight",)),
    "norm.weight": (("norm.weight",),),
    "lm_head": (("head.weight",), ("lm_head.weight",)),
}
# the hyper-connection fn (norm weight folded in), scale and base of each sub-layer, F32 (deepinfer hugging_face)
_LAYER_RULES.update({f"hc_{site}_{part}": ((f"{{p}}.hc_{site}_{part}",),)
                     for site in ("attn", "ffn") for part in ("fn", "scale", "base")})
_LAYER_RULES["engram.embed.weight"] = (("{p}.engram.embed.weight",),)
_LAYER_RULES["engram.wkv"] = (("{p}.engram.wkv.weight",),)
_LAYER_RULES["engram.q_weight"] = (("{p}.engram.q_weight",),)
_LAYER_RULES["engram.k_weight"] = (("{p}.engram.k_weight",),)
# Plan weights V4.1 stores no tensor for, and why (reported as unmapped, not skipped).
_NO_TENSOR = {
    "q_norm.weight": "dense_attention's per-head q norm (head_dim) has no V4.1 tensor; attn.q_norm is the "
                     "q_lora_rank norm, mapped to q_a_norm",
    "enorm.weight": "the V4.1 MTP block has no enorm; mtp.0 carries main_norm/main_proj (DSpark), not modelled",
    "hnorm.weight": "the V4.1 MTP block has no hnorm; mtp.0 carries main_norm/main_proj (DSpark), not modelled",
    "eh_proj": "the V4.1 MTP block has no eh_proj; mtp.0.main_proj is [hidden, 3*hidden] (DSpark), not modelled",
}

# Plan weights no checkpoint stores: `fuse_weights` derives them from `ParameterMap.config` (`rope_tables`).
COMPUTED_WEIGHTS = frozenset({"cos", "sin"})


def _layer_prefix(layer: int | None, n_main: int) -> str | None:
    if layer is None:
        return None
    return f"layers.{layer}" if layer < n_main else f"mtp.{layer - n_main}"


def _expand(names: tuple[str, ...], prefix: str | None, experts: int) -> list[str]:
    out: list[str] = []
    for e in range(experts) if any("{e}" in n for n in names) else (None,):
        out += [n.format(p=prefix, e=e) for n in names]
    return out


def _resolve_weight(index: CheckpointIndex, key: str, shape: tuple[int, ...],
                    prefix: str | None) -> tuple[list[str] | None, str]:
    """The checkpoint tensors of one plan weight, or None and what is missing."""
    rules = _GLOBAL_RULES.get(key) if prefix is None else _LAYER_RULES.get(key)
    if rules is None:
        return None, _NO_TENSOR.get(key, "has no naming rule")
    experts = shape[0] if key.startswith("experts.") else 1
    tried = []
    for names in rules:
        wanted = _expand(names, prefix, experts)
        found = [index.resolve(n) for n in wanted]
        if all(found):
            return found, ""
        tried.append(next(n for n, r in zip(wanted, found) if r is None))
    return None, f"absent from the checkpoint: {' / '.join(tried)}"


def map_parameters(index: CheckpointIndex, plan: Any, *, packed_weights: bool | None = None) -> ParameterMap:
    """Bind every weight of every plan op to checkpoint tensors. Ops missing a tensor land in `unmapped_ops`.

    Raises DtypeMismatchError when config.json's dtype differs from `plan.dtype`. A mapped tensor stored narrower
    than the plan's activations (the released FP8/FP4 tensors) stays packed with its `.scale` sibling
    (`ParameterMap.packed`) when `packed_weights`, which defaults to the plan's weight format being "w4a8" (the
    builder's default for the release quantization); one that cannot (no scale, wrong format, a non-GEMM op, a
    straddling block) raises PackedRefusalError naming it. Otherwise a narrow tensor raises DtypeMismatchError naming
    the first one.
    """
    fmt = getattr(plan, "weights", "bf16")
    if packed_weights is None:
        packed_weights = fmt == "w4a8"
    if plan.dtype not in _ACTIVATION_DTYPE or fmt not in _PLAN_DTYPE:
        raise DtypeMismatchError(f"plan dtype {plan.dtype!r}, weights {fmt!r}: the map knows activations "
                                 f"{sorted(_ACTIVATION_DTYPE)} and weights {sorted(_PLAN_DTYPE)}")
    declared = _CONFIG_DTYPE.get(str(index.dtype), index.dtype)
    if declared is not None and declared != plan.dtype:
        raise DtypeMismatchError(f"checkpoint config.json dtype {index.dtype} does not match plan dtype {plan.dtype}")
    accepted = {_ACTIVATION_DTYPE[plan.dtype]} | _WIDER
    n_main = int(index.config.get("text_config", index.config)["num_hidden_layers"])
    result = ParameterMap(config=index.config)
    narrow: list[str] = []
    for op in plan.ops:
        label = f"{op.name}#{op.index}"
        if "weight_from" in op.attrs:  # reads the weights of the op it names (a DSpark head's later rows)
            continue
        for key, shape in op.weights.items():
            if key in COMPUTED_WEIGHTS:
                continue
            found, why = _resolve_weight(index, key, shape, _layer_prefix(op.layer, n_main))
            if found is None:
                if label not in result.reasons:
                    result.unmapped_ops.append(label)
                    result.reasons[label] = f"{key!r} {why}"
                continue
            result.entries.update((n, (op.index, key)) for n in found)
            result.nbytes.update((n, index.tensors[n].nbytes) for n in found)
            result.shapes.update((n, (index.tensors[n].dtype, index.tensors[n].shape)) for n in found)
            thin = [n for n in found if index.tensors[n].dtype not in accepted]
            if thin and packed_weights:
                try:
                    _keep_packed(index, op, key, found, thin, result)
                except packed.PackedLayoutError as exc:
                    raise PackedRefusalError(str(exc)) from None
            else:
                narrow += thin
    if narrow:
        first = index.tensors[narrow[0]]
        quant = index.config.get("quantization_config")
        raise DtypeMismatchError(
            f"checkpoint tensor {narrow[0]} is {first.dtype}, plan dtype is {plan.dtype}; {len(narrow)} mapped "
            f"tensors are stored narrower than the plan"
            + (f" (quantization_config {quant.get('quant_method')}, experts {quant.get('expert_dtype')})"
               if isinstance(quant, dict) else "")
            + (f"; the plan's weights are {fmt!r}: build it with weights='w4a8' (the default for this quantization) "
               "or map with packed_weights=True" if releases_packed(index.config) else
               "; only the release's fp8 / UE8M0 32x32 quantization stays packed (releases_packed)"))
    result.unused_tensors = sorted(n for n in index.tensors if n not in result.entries and n not in result.scale_of)
    return result


def _keep_packed(index: CheckpointIndex, op: Any, key: str, found: list[str], thin: list[str],
                 result: ParameterMap) -> None:
    where = f"op {op.name}#{op.index} weight {key}"
    glue_fmt = packed.GLUE_OPERANDS.get((op.name, key)) if op.kernel is None else None
    if op.kernel not in packed.OPERAND_KERNELS and glue_fmt is None:
        t = index.tensors[thin[0]]
        raise packed.PackedLayoutError(f"{where}: checkpoint tensor {thin[0]} is {t.dtype}, but {op.name} "
                                       f"({op.kernel or 'glue'}) does not read it as a GEMM operand, so it cannot "
                                       "stay packed")
    records: list[packed.PackedTensor | None] = []
    for name in found:
        if name not in thin:
            records.append(None)
            continue
        t = index.tensors[name]
        sname = index.resolve(packed.scale_name(name))
        sinfo = index.tensors[sname] if sname else None
        record = packed.classify(name, t.dtype, t.shape, (sinfo.dtype, sinfo.shape) if sinfo else None, where)
        if glue_fmt is not None and record.fmt != glue_fmt:
            raise packed.PackedLayoutError(f"{where}: checkpoint tensor {name} is {record.fmt}, needs {glue_fmt}")
        record = packed.PackedTensor(name, sname, record.fmt, record.shape)
        records.append(record)
        result.packed[name] = record
        result.scale_of[sname] = name
        result.nbytes[sname] = sinfo.nbytes
        result.shapes[sname] = (sinfo.dtype, sinfo.shape)
    packed.check_fusable(records, where)



# --- fusion: checkpoint tensors -> plan weights (every adapter) ---------------------------------------------------

# Plan weights a task reads as fp32 (the router's correction bias, the attention sinks): never rounded to bf16.
_FP32_WEIGHTS = {"gate.bias", "attn_sink"} | {f"hc_{site}_{part}" for site in ("attn", "ffn")
                                               for part in ("fn", "scale", "base")}


def fuse_weights(plan: Any, pmap: ParameterMap, tensors: dict[str, Any]) -> dict[tuple[int, str], Any]:
    """(op index, weight key) -> one bf16 (fp32 for `_FP32_WEIGHTS`) torch tensor of the plan's shape, on the device
    the uploaded checkpoint tensors live on. Many tensors feeding one weight concatenate along dim 0 in
    `pmap.entries` order; each source is freed as soon as its weight is built. Every op's COMPUTED_WEIGHTS (the
    RoPE cos/sin tables) are built from `pmap.config` at the shape the op declares, in float32, with the RoPE of the
    op's layer (`rope_layer`). Imports torch."""
    import torch

    groups: dict[tuple[int, str], list[str]] = {}
    for name, (index, key) in pmap.entries.items():
        groups.setdefault((index, key), []).append(name)
    ops = {op.index: op for op in plan.ops}  # a plan shard holds a slice of the ops, each keeps its plan index
    out = {}
    for (index, key), names in groups.items():
        op = ops[index]
        label = f"op {op.name}#{op.index} (layer {'-' if op.layer is None else op.layer})"
        shape = tuple(op.weights[key])
        if op.repeat > 1:
            shape = (op.repeat * shape[0], *shape[1:])
        missing = [n for n in names if n not in tensors]
        missing += [pmap.packed[n].scale for n in names if n in pmap.packed and pmap.packed[n].scale not in tensors]
        if missing:
            raise FusionError(f"MPK wiring: {label} weight {key} misses checkpoint tensor {missing[0]}")
        if any(n in pmap.packed for n in names):
            from superinfer.mpk.builders.packed_weight import PackedWeight

            records = [pmap.packed[n] for n in names]
            out[(index, key)] = PackedWeight.fuse(records, [tensors.pop(n) for n in names],
                                                  [tensors.pop(r.scale) for r in records], shape, label=label)
            continue
        parts = [tensors.pop(n) for n in names]
        # row-major sources with equal trailing dims: flat concatenation is concatenation along dim 0
        fused = parts[0] if len(parts) == 1 else torch.cat([p.reshape(-1) for p in parts])
        numel = 1
        for d in shape:
            numel *= d
        if fused.numel() != numel:
            raise FusionError(f"MPK wiring: {label} weight {key} has {fused.numel()} elements, plan shape {shape}")
        dtype = torch.float32 if key in _FP32_WEIGHTS else torch.bfloat16
        out[(index, key)] = fused.to(dtype).reshape(shape).contiguous()
        del parts, fused
    _add_computed_weights(plan, pmap, out)
    return out


def _add_computed_weights(plan: Any, pmap: ParameterMap, out: dict[tuple[int, str], Any]) -> None:
    """Every op's COMPUTED_WEIGHTS (the RoPE cos/sin tables) into `out`, on the device `out`'s weights live on."""
    first = next(iter(out.values()), None)
    device = "cpu" if first is None else getattr(first, "codes", first).device  # a PackedWeight: its codes' device
    tables: dict[tuple[Any, ...], tuple[Any, Any]] = {}
    for op in plan.ops:
        for key in op.weights.keys() & COMPUTED_WEIGHTS:
            if (op.index, key) in out:
                continue
            label = f"op {op.name}#{op.index} (layer {'-' if op.layer is None else op.layer})"
            shape = tuple(op.weights[key])
            rope = (shape, *rope_layer(pmap.config, op.layer, label=label))
            if rope not in tables:
                tables[rope] = tuple(t.to(device) for t in rope_tables(pmap.config, shape, op.layer, label=label))
            out[(op.index, key)] = tables[rope][key == "sin"].clone()


# --- loading straight into the fused buffers (the device runtimes) ------------------------------------------------

@dataclass(frozen=True)
class FusedSlot:
    """Where one mapped checkpoint tensor (or a packed weight's scale) lands: a byte range of its plan weight's buffer.
    A plan weight has one buffer per part: "plain" (BF16, or F32 for `_FP32_WEIGHTS`), or "codes" and "scale"."""

    group: tuple[int, str]  # (op index, weight key)
    part: str  # "plain" | "codes" | "scale"
    start: int  # byte offset in the part's buffer
    nbytes: int  # bytes written there: the stored bytes, or the converted ones for a plain part
    dtype: str  # checkpoint dtype
    shape: tuple[int, ...]  # checkpoint shape
    target: str  # the buffer's element dtype: "U8" for packed parts, else "BF16" / "F32"


def fused_layout(pmap: ParameterMap) -> tuple[dict[str, FusedSlot], dict[tuple[tuple[int, str], str], int]]:
    """(slot of every mapped tensor and packed scale, byte size of every plan weight's part buffer). Parts follow
    `pmap.entries` order, so a filled buffer holds exactly the bytes `fuse_weights` would concatenate."""
    groups: dict[tuple[int, str], list[str]] = {}
    for name, where in pmap.entries.items():
        groups.setdefault(where, []).append(name)
    slots: dict[str, FusedSlot] = {}
    sizes: dict[tuple[tuple[int, str], str], int] = {}
    for group, names in groups.items():
        kept = [n in pmap.packed for n in names]
        if any(kept) and not all(kept):
            raise FusionError(f"MPK wiring: op #{group[0]} weight {group[1]} mixes packed and BF16 checkpoint tensors")
        for name in names:
            if all(kept):
                scale = pmap.packed[name].scale
                parts = [(name, "codes", *pmap.shapes[name]), (scale, "scale", *pmap.shapes[scale])]
            else:
                parts = [(name, "plain", *pmap.shapes[name])]
            for tensor, part, dtype, shape in parts:
                target = "U8" if part != "plain" else "F32" if group[1] in _FP32_WEIGHTS else "BF16"
                nbytes = math.prod(shape) * (_WIDTH[dtype] if target == "U8" else _WIDTH[target])
                start = sizes.get((group, part), 0)
                slots[tensor] = FusedSlot(group, part, start, nbytes, dtype, tuple(shape), target)
                sizes[(group, part)] = start + nbytes
    return slots, sizes


class FusedLoader:
    """Loads checkpoint tensors straight into their plan weights' buffers (`fused_layout`) on `device`: one host to
    device copy per tensor into its byte range, NaN codes and scales refused on the host first, BF16/F32 conversion
    on the host. No per-tensor device tensor ever exists, so after loading the device holds each weight once.
    `tensors` maps every loaded name to a view of its range. `fused(plan)` returns the plan weights (`fuse_loaded`).
    Imports torch."""

    def __init__(self, pmap: ParameterMap, device: Any) -> None:
        import torch

        self.torch, self.pmap, self.device = torch, pmap, device
        self.slots, self.sizes = fused_layout(pmap)
        self.buffers: dict[tuple[tuple[int, str], str], Any] = {}
        self.written: set[str] = set()
        self.tensors: dict[str, Any] = {}

    def load(self, name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> bool:
        """Copy `name` into place; False when no plan weight takes it (the caller decides whether that is an error)."""
        slot = self.slots.get(name)
        if slot is None:
            return False
        if (dtype, tuple(shape)) != (slot.dtype, slot.shape):
            raise FusionError(f"MPK load: {name} arrives as {dtype} {list(shape)}, mapped as {slot.dtype} "
                              f"{list(slot.shape)}")
        torch = self.torch
        host = torch.frombuffer(data, dtype=getattr(torch, LOAD_DTYPES[dtype]))
        if slot.part == "scale" and bool((host == 255).any()):
            raise FusionError(f"MPK load: {name}: a scale byte 255 is NaN in F8_E8M0")
        if slot.part == "codes" and dtype == "F8_E4M3" and bool(((host & 0x7F) == 0x7F).any()):
            raise FusionError(f"MPK load: {name}: an E4M3 code 0x7F/0xFF is NaN")
        if slot.part == "plain" and dtype != slot.target:
            host = host.to(getattr(torch, LOAD_DTYPES[slot.target]))  # on the host, before the copy
        key = (slot.group, slot.part)
        buffer = self.buffers.get(key)
        if buffer is None:
            buffer = self.buffers[key] = torch.empty(self.sizes[key], dtype=torch.uint8, device=self.device)
        target = buffer[slot.start:slot.start + slot.nbytes]
        target.copy_(host.reshape(-1).view(torch.uint8))
        view = target if slot.part != "plain" else target.view(getattr(torch, LOAD_DTYPES[slot.target]))
        self.tensors[name] = view.reshape(slot.shape)
        self.written.add(name)
        return True

    def fused(self, plan: Any) -> dict[tuple[int, str], Any]:
        return fuse_loaded(plan, self.pmap, self.buffers, self.written)


def fuse_loaded(plan: Any, pmap: ParameterMap, buffers: Mapping[tuple[tuple[int, str], str], Any],
                written: set[str]) -> dict[tuple[int, str], Any]:
    """`fuse_weights` for weights loaded straight into their buffers (`fused_layout`): each plan weight is a view of
    its buffer (a `PackedWeight` over the codes and scale buffers), so nothing is copied and no per-tensor part ever
    existed on the device. `written` names the tensors the loader filled; a plan weight missing one is refused."""
    import torch

    from superinfer.mpk.builders.packed_weight import PackedWeight

    slots, _ = fused_layout(pmap)
    ops = {op.index: op for op in plan.ops}
    for name, slot in slots.items():
        if name not in written:
            op = ops[slot.group[0]]
            raise FusionError(f"MPK wiring: op {op.name}#{op.index} (layer {'-' if op.layer is None else op.layer}) "
                              f"weight {slot.group[1]} misses checkpoint tensor {name}")
    out: dict[tuple[int, str], Any] = {}
    for (index, key), part in sorted({(s.group, s.part) for s in slots.values()}):
        if part == "scale":
            continue
        op = ops[index]
        label = f"op {op.name}#{op.index} (layer {'-' if op.layer is None else op.layer})"
        shape = tuple(op.weights[key])
        if op.repeat > 1:
            shape = (op.repeat * shape[0], *shape[1:])
        if part == "codes":
            first = next(n for n, s in slots.items() if s.group == (index, key) and s.part == "codes")
            out[(index, key)] = PackedWeight.from_fused(pmap.packed[first].fmt, buffers[((index, key), "codes")],
                                                        buffers[((index, key), "scale")], shape, label=label)
            continue
        dtype = torch.float32 if key in _FP32_WEIGHTS else torch.bfloat16
        flat = buffers[((index, key), "plain")].view(dtype)
        if flat.numel() != math.prod(shape):
            raise FusionError(f"MPK wiring: {label} weight {key} has {flat.numel()} elements, plan shape {shape}")
        out[(index, key)] = flat.reshape(shape)
    _add_computed_weights(plan, pmap, out)
    return out


# --- RoPE tables: the derived plan weights (every adapter) --------------------------------------------------------

def rope_layer(cfg: Mapping[str, Any], layer: int | None, *, label: str = "rope table") -> tuple[float, bool]:
    """(theta, yarn) of `layer`'s RoPE, as deepinfer builds V4.1 (hugging_face/config.py `_win_spec`,
    `_compress_spec`, `_dflash_spec`; mla_attn.py:150, :277): a compressed layer (compress_ratios[layer] > 0) rotates
    at compress_rope_theta with the yarn correction rope_scaling names, its indexer too; a sliding-window layer and
    an MTP layer rotate at rope_theta with no yarn. A config without compress_ratios is one RoPE for every layer:
    rope_theta, yarn when rope_scaling says so."""
    text = cfg.get("text_config", cfg)
    scaling = text.get("rope_scaling") or {}
    yarn = scaling.get("rope_type", scaling.get("type")) == "yarn"
    theta = float(text.get("rope_theta", 10000.0))
    ratios = text.get("compress_ratios")
    if ratios is None:
        return theta, yarn
    if layer is None:
        raise FusionError(f"MPK wiring: {label} has no layer; V4.1 RoPE differs per layer (compress_ratios)")
    if layer < text["num_hidden_layers"] and ratios[layer] > 0:
        return float(text.get("compress_rope_theta", theta)), yarn
    return theta, False


def rope_inv_freq(cfg: Mapping[str, Any], layer: int | None, *, label: str = "rope table") -> Any:
    """Per-pair rotation frequencies over qk_rope_head_dim lanes of `layer` (`rope_layer`), float64; DeepSeek's yarn
    correction where it applies (`precompute_freqs_cis`: low frequencies divided by factor, a linear ramp between
    beta_fast and beta_slow). `cfg` is the text config or the whole config.json. Imports torch."""
    import torch

    cfg = cfg.get("text_config", cfg)
    base, yarn = rope_layer(cfg, layer, label=label)
    dim = cfg["qk_rope_head_dim"]
    freqs = 1.0 / base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    scaling = cfg.get("rope_scaling") or {}
    if yarn:
        factor, original = float(scaling["factor"]), float(scaling["original_max_position_embeddings"])

        def correction(rotations: float) -> float:
            return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(correction(scaling.get("beta_fast", 32))), 0)
        high = min(math.ceil(correction(scaling.get("beta_slow", 1))), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float64) - low) / max(high - low, 1e-3)).clamp(0, 1)
        freqs = freqs / factor * ramp + freqs * (1 - ramp)
    return freqs


def rope_tables(cfg: Mapping[str, Any], shape: tuple[int, ...], layer: int | None, *,
                label: str = "rope table") -> tuple[Any, Any]:
    """float32 cos, sin of `shape` = [positions, qk_rope_head_dim / 2] for `layer`'s RoPE: row p, column i is the
    angle p * inv_freq[i] from position 0, the layout the SM90 RoPE tasks index (`cos,sin [max_position,
    ROTARY_DIM / 2]`, interleaved or not: interleaving picks the lanes a pair rotates, not the table). Imports torch."""
    import torch

    text = cfg.get("text_config", cfg)
    if "qk_rope_head_dim" not in text:
        raise FusionError(f"MPK wiring: {label} needs the checkpoint config's qk_rope_head_dim; the parameter map "
                          f"carries no config")
    if len(shape) != 2 or 2 * shape[1] != text["qk_rope_head_dim"]:
        raise FusionError(f"MPK wiring: {label} rope table shape {shape} is not [positions, qk_rope_head_dim / 2 = "
                          f"{text['qk_rope_head_dim'] // 2}]")
    angle = torch.arange(shape[0], dtype=torch.float64)[:, None] * rope_inv_freq(text, layer, label=label)[None, :]
    return angle.cos().float().contiguous(), angle.sin().float().contiguous()


# --- loading (inspection and tests) ------------------------------------------------------------------------------

def load_shard(index: CheckpointIndex, shard: str, device: str = "cpu") -> dict[str, Any]:
    """Every tensor of one shard. CPU: read-only numpy views over the shard's mapping (no copy; bf16/fp8 as raw
    bits, see `_NUMPY`). CUDA: torch tensors, each copied once from the mapping to the device.

    For inspection and tests; serving streams with `superinfer.engine._safetensors.load_checkpoint`."""
    name = Path(shard).name
    if name not in index.shards:
        raise MissingShardError(f"checkpoint shard {name} is not one of the {len(index.shards)} shards of "
                                f"{index.root}")
    path = index.root / name
    if not path.is_file():
        raise _missing_shard(index.root, name, len(index.shards), 1)
    with path.open("rb") as file:
        # ACCESS_COPY: writable views (torch warns on read-only buffers) without writing back or copying pages.
        mapped = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
    (length,) = struct.unpack("<Q", mapped[:8])
    base = 8 + length
    infos = {n: t for n, t in index.tensors.items() if t.shard == name}
    if device == "cpu":
        out = {}
        for n, t in infos.items():
            dtype = np.dtype(_NUMPY[t.dtype])
            array = np.frombuffer(mapped, dtype=dtype, count=t.nbytes // dtype.itemsize,
                                  offset=base + t.offsets[0]).reshape(t.shape)
            array.flags.writeable = False
            out[n] = array
        return out
    import torch  # a device load only

    raw = torch.frombuffer(mapped, dtype=torch.uint8)
    return {n: raw[base + t.offsets[0]:base + t.offsets[1]].view(getattr(torch, _TORCH[t.dtype])).reshape(t.shape)
            .to(device) for n, t in infos.items()}


# --- synthetic checkpoint (no-GPU path) --------------------------------------------------------------------------

# Tensors above this are zeros written as file holes, so a checkpoint at the real hidden size and vocab (embed and
# head alone are 1.3 GB each in BF16) costs almost no disk; smaller ones are seeded random.
SYNTHETIC_RANDOM_MAX_BYTES = 1 << 20


# `tiny=True` widths: small enough that every tensor is written seeded random (about 40 MB in all; norms near 1,
# matrices at 1/sqrt(fan_in)), so a real forward (the CPU adapter) yields ids that depend on the prompt and its
# context; the release widths write embed and head as zeros. The vocab covers superinfer.bench.serve.DEFAULT_TOKEN_RANGE,
# the ids the lab load sends.
TINY_WIDTHS = {"vocab_size": 32768, "hidden_size": 256, "moe_intermediate_size": 128, "num_attention_heads": 8,
               "head_dim": 64, "qk_rope_head_dim": 16, "q_lora_rank": 128, "o_lora_rank": 64, "o_groups": 2,
               "sliding_window": 16, "index_n_heads": 4, "index_head_dim": 32, "index_topk": 16}


# A tiny Engram (synthetic_config engram=True): layer 1, bigrams and trigrams, 2 heads of 32 columns, tables of the
# smallest primes above 64 (every hash bucket is a row: engram_num_embeddings is their sum), no tokenizer compression.
TINY_ENGRAM = {"engram_layer_ids": [1], "engram_max_ngram_size": 3, "engram_n_heads": 2, "engram_head_dim": 32,
               "engram_vocab_size": 64, "engram_compressed_vocab_size": 0, "engram_pad_token_id": 2}


def synthetic_config(layers: int, experts: int, *, tiny: bool = False,
                     widths: Mapping[str, int] | None = None, engram: bool = False) -> dict[str, Any]:
    """The V4.1 fixture config with `num_hidden_layers` and `n_routed_experts` reduced, per-layer lists cut.

    No Engram layer is declared (the shards hold no Engram tensors), unless `engram`: TINY_ENGRAM, which needs
    `tiny` and two layers, and write_synthetic then writes layer 1's table, projection and gate weights.
    `tiny`: the widths in TINY_WIDTHS, every main layer dense (compress_ratio 0), native tokenizer compatibility.
    The CPU runtime executes the compressed layers too (compress_ratios through `widths`). `widths` overrides
    text_config keys after that (o_groups 8, so a tiny checkpoint cuts over 8 tensor-parallel ranks)."""
    cfg = json.loads(FIXTURE_CONFIG.read_text())
    t = cfg["text_config"]
    if not 1 <= layers <= t["num_hidden_layers"]:
        raise ValueError(f"--layers {layers} outside [1, {t['num_hidden_layers']}]")
    if not t["num_experts_per_tok"] <= experts <= t["n_routed_experts"]:
        raise ValueError(f"--experts {experts} outside [num_experts_per_tok={t['num_experts_per_tok']}, "
                         f"{t['n_routed_experts']}]")
    # compress_ratios holds one entry per main layer, then one per MTP layer.
    ratios = t["compress_ratios"]
    t["compress_ratios"] = ratios[:layers] + ratios[t["num_hidden_layers"]:]
    t["num_hidden_layers"], t["n_routed_experts"] = layers, experts
    if tiny:
        t |= TINY_WIDTHS
        # the release fixups put the multimodal spans at the release vocab; native keeps the tiny vocab's tokenizer
        cfg["tokenizer_compatibility"] = "native"
        t["compress_ratios"] = [0] * layers + t["compress_ratios"][layers:]
    # The synthetic shards carry no Engram tensors: declare no Engram layer. A plan with the hc trunk splices Engram
    # into every declared layer (build_v41_graph), so the release's layers 1 and 14 would ask for 384M-row tables.
    t["engram_layer_ids"], t["engram_num_embeddings"] = [], []
    if engram:
        if not tiny or layers < 2:
            raise ValueError("a synthetic Engram layer needs tiny widths and at least 2 layers (it is layer 1)")
        from superinfer.mpk.builders.engram import NgramHashMapping

        t |= TINY_ENGRAM
        sizes = NgramHashMapping.from_config(t).vocab_sizes
        t["engram_num_embeddings"] = [int(np.sum(layer)) for layer in sizes]
    t |= dict(widths or {})
    return cfg


def _synthetic_tensors(t: Mapping[str, Any]) -> list[tuple[str, dict[str, tuple[str, tuple[int, ...]]]]]:
    """(shard file, {tensor: (dtype, shape)}): globals, one shard per layer, then the head."""
    h, ql, hd, heads = t["hidden_size"], t["q_lora_rank"], t["head_dim"], t["num_attention_heads"]
    groups, ol, inter, n = t["o_groups"], t["o_lora_rank"], t["moe_intermediate_size"], t["n_routed_experts"]
    shared, hc = t["n_shared_experts"] * inter, t["hc_mult"]
    shards = [{"embed.weight": ("BF16", (t["vocab_size"], h))}]
    for layer in range(t["num_hidden_layers"]):
        p = f"layers.{layer}"
        tensors = {
            f"{p}.attn_norm.weight": ("BF16", (h,)), f"{p}.ffn_norm.weight": ("BF16", (h,)),
            f"{p}.attn.q_norm.weight": ("BF16", (ql,)), f"{p}.attn.kv_norm.weight": ("BF16", (hd,)),
            f"{p}.attn.wq_a.weight": ("BF16", (ql, h)), f"{p}.attn.wkv.weight": ("BF16", (hd, h)),
            f"{p}.attn.wq_b.weight": ("BF16", (heads * hd, ql)),
            f"{p}.attn.wo_a.weight": ("BF16", (groups * ol, heads // groups * hd)),
            f"{p}.attn.wo_b.weight": ("BF16", (h, groups * ol)), f"{p}.attn.attn_sink": ("F32", (heads,)),
            f"{p}.ffn.gate.weight": ("BF16", (n, h)), f"{p}.ffn.gate.bias": ("F32", (n,)),
            f"{p}.ffn.gate.bias_vl": ("F32", (n,)),
            f"{p}.ffn.shared_experts.w1.weight": ("BF16", (shared, h)),
            f"{p}.ffn.shared_experts.w3.weight": ("BF16", (shared, h)),
            f"{p}.ffn.shared_experts.w2.weight": ("BF16", (h, shared)),
        }
        for e in range(n):
            tensors |= {f"{p}.ffn.experts.{e}.w1.weight": ("BF16", (inter, h)),
                        f"{p}.ffn.experts.{e}.w3.weight": ("BF16", (inter, h)),
                        f"{p}.ffn.experts.{e}.w2.weight": ("BF16", (h, inter))}
        ratio, ih, idim = t["compress_ratios"][layer], t.get("index_n_heads"), t.get("index_head_dim")
        if ratio and layer in (t.get("kv_source_layer_ids") or t.get("index_source_layer_ids", ())):  # compressor, index K
            tensors |= {f"{p}.attn.compressor.wkv.weight": ("BF16", (hd, h)),
                        f"{p}.attn.compressor.norm.weight": ("BF16", (hd,)),
                        f"{p}.attn.indexer.wk.weight": ("BF16", (idim, hd)),
                        f"{p}.attn.indexer.k_norm.weight": ("BF16", (idim,))}
            if ratio > 1:
                tensors[f"{p}.attn.compressor.wgate.weight"] = ("BF16", (hd, h))
        if ratio and layer in t.get("index_source_layer_ids", ()):  # the index query and head weights
            tensors |= {f"{p}.attn.indexer.wq_b.weight": ("BF16", (ih * idim, ql)),
                        f"{p}.attn.indexer.weights_proj.weight": ("BF16", (ih, h))}
        if layer in t.get("engram_layer_ids", ()):  # the release names and shapes (tensors.tsv layers.1.engram.*)
            rows = t["engram_num_embeddings"][t["engram_layer_ids"].index(layer)]
            dim, ids = t["engram_head_dim"], (t["engram_max_ngram_size"] - 1) * t["engram_n_heads"]
            tensors |= {f"{p}.engram.embed.weight": ("BF16", (rows, dim)),
                        f"{p}.engram.wkv.weight": ("BF16", ((hc + 1) * h, ids * dim)),
                        f"{p}.engram.q_weight": ("BF16", (hc, h)), f"{p}.engram.k_weight": ("BF16", (hc, h))}
        for site in ("attn", "ffn"):  # hyper-connection mixers (the hc ops; a hc=False device plan leaves them unused)
            tensors |= {f"{p}.hc_{site}_base": ("F32", ((2 + hc) * hc,)),
                        f"{p}.hc_{site}_fn": ("F32", ((2 + hc) * hc, hc * h)), f"{p}.hc_{site}_scale": ("F32", (3,))}
        shards.append(tensors)
    shards.append({"norm.weight": ("BF16", (h,)), "head.weight": ("BF16", (t["vocab_size"], h))})
    return [(f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors", s) for i, s in enumerate(shards)]


def _random_values(rng: np.random.Generator, count: int, scale: float = 0.02, shift: float = 0.0) -> np.ndarray:
    return (rng.standard_normal(count, dtype=np.float32) * scale + shift).astype(np.float32)


def _bf16_bytes(values: np.ndarray) -> bytes:
    return (np.ascontiguousarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()


# Synthetic storage modes for the matrices the release stores narrow (`packed.release_format`):
#   None       BF16, as before
#   "packed"   the release layout: F8_E4M3 or I8 codes plus an F8_E8M0 `.scale` sibling
#   "widened"  the exact BF16 values of the packed codes: what a load-time widening would materialise
QUANT_MODES = (None, "packed", "widened")


def _synthetic_entries(tensors: Mapping[str, tuple[str, tuple[int, ...]]],
                       quant: str | None) -> dict[str, tuple[str, tuple[int, ...], str, str]]:
    """name -> (dtype, shape, source tensor, part): part is value | codes | scale | widened."""
    out: dict[str, tuple[str, tuple[int, ...], str, str]] = {}
    for name, (dtype, shape) in tensors.items():
        fmt = packed.release_format(name) if quant else None
        if fmt is None:
            out[name] = (dtype, shape, name, "value")
        elif quant == "widened":
            out[name] = ("BF16", shape, name, "widened")
        else:
            rows, cols = shape
            if fmt == packed.FP8:
                out[name] = ("F8_E4M3", shape, name, "codes")
                grid = (-(-rows // packed.BLOCK), -(-cols // packed.BLOCK))
            else:
                out[name] = ("I8", (rows, cols // 2), name, "codes")
                grid = (rows, cols // packed.BLOCK)
            out[packed.scale_name(name)] = (packed.SCALE_DTYPE, grid, name, "scale")
    return out


def _write_synthetic_shard(path: Path, tensors: Mapping[str, tuple[str, tuple[int, ...]]],
                           rng: np.random.Generator, random_max: int | None = SYNTHETIC_RANDOM_MAX_BYTES,
                           trained_scale: bool = False, quant: str | None = None) -> None:
    """Tensors above `random_max` bytes (at their BF16 size) are zero holes; None writes every tensor seeded random.
    `trained_scale`: norm weights near 1 and matrices at std 1/sqrt(fan_in), as a model is initialised, instead of
    N(0, 0.02) for all; at 0.02 the norms shrink every activation and attention barely moves the residual stream.
    `quant`: one of QUANT_MODES. The random draws are the same in every mode, so "packed" and "widened" hold
    identical values."""
    entries = _synthetic_entries(tensors, quant)
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (dtype, shape, _, _) in entries.items():
        nbytes = int(np.prod(shape)) * _WIDTH[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(raw)) + raw)
        base = file.tell()
        drawn: dict[str, np.ndarray] = {}
        coded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, (dtype, shape, source, part) in entries.items():
            src_dtype, src_shape = tensors[source]
            if random_max is not None and int(np.prod(src_shape)) * _WIDTH[src_dtype] > random_max:
                continue  # a zero hole: codes 0 and scale bytes 0 decode to zeros too
            if source not in drawn:
                scale, shift = 0.02, 0.0
                if trained_scale and source.endswith("norm.weight"):
                    shift = 1.0
                elif trained_scale and len(src_shape) >= 2:
                    scale = src_shape[-1] ** -0.5
                drawn[source] = _random_values(rng, int(np.prod(src_shape)), scale, shift).reshape(src_shape)
            values = drawn[source]
            if part in ("codes", "scale", "widened") and source not in coded:
                fmt = packed.release_format(source)
                encode = packed.quantize_fp8_block if fmt == packed.FP8 else packed.quantize_fp4_row
                coded[source] = encode(values)
            file.seek(base + header[name]["data_offsets"][0])
            if part == "value":
                file.write(_bf16_bytes(values) if dtype == "BF16" else values.astype(np.float32).tobytes())
            elif part == "widened":
                file.write(_bf16_bytes(packed.dequantize(packed.release_format(source), *coded[source])))
            else:
                file.write(coded[source][0 if part == "codes" else 1].tobytes())
        file.truncate(base + offset)


def _write_tokenizer(root: Path, t: Mapping[str, Any], cfg: Mapping[str, Any]) -> None:
    """A byte-level BPE over the full vocab: bos/eos/pad at the config's ids, 256 byte tokens, then fillers, so
    every id a runtime emits decodes."""
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    specials = {cfg["bos_token_id"]: "<｜begin▁of▁sentence｜>", cfg["eos_token_id"]: "<｜end▁of▁sentence｜>",
                cfg["pad_token_id"]: "<｜▁pad▁｜>"}
    ordinary = iter([*bytes_to_unicode().values(), *(f"<synthetic_{i}>" for i in range(t["vocab_size"]))])
    vocab = {specials[i] if i in specials else next(ordinary): i for i in range(t["vocab_size"])}
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for i, s in sorted(specials.items())],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": []},
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False))
    (root / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": specials[cfg["bos_token_id"]],
        "eos_token": specials[cfg["eos_token_id"]], "pad_token": specials[cfg["pad_token_id"]],
        "unk_token": None, "add_bos_token": False, "add_eos_token": False}, ensure_ascii=False))


def write_synthetic(root: str | Path, *, layers: int = 2, experts: int = 8, seed: int = 0,
                    tiny: bool = False, quant: str | None = None, widths: Mapping[str, int] | None = None,
                    engram: bool = False) -> Path:
    """A V4.1 checkpoint with the released tensor names: config.json, shards + index, tokenizer.json. BF16 unless
    `quant` (QUANT_MODES) stores the release's narrow matrices packed or as their exact BF16 widening.
    `tiny`, `widths`, `engram`: see `synthetic_config`."""
    if quant not in QUANT_MODES:
        raise ValueError(f"quant {quant!r}; expected one of {QUANT_MODES}")
    root = Path(root)
    cfg = synthetic_config(layers, experts, tiny=tiny, widths=widths, engram=engram)
    t = cfg["text_config"]
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    rng = np.random.default_rng(seed)
    weight_map = {}
    for shard, tensors in _synthetic_tensors(t):
        _write_synthetic_shard(root / shard, tensors, rng, random_max=None if tiny else SYNTHETIC_RANDOM_MAX_BYTES,
                               trained_scale=tiny, quant=quant)
        weight_map |= dict.fromkeys(_synthetic_entries(tensors, quant), shard)
    total = sum(end - start for shard in dict.fromkeys(weight_map.values())
                for start, end in (e["data_offsets"] for e in _read_header(root / shard).values()))
    (root / INDEX).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    _write_tokenizer(root, t, cfg)
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m superinfer.mpk.builders.weights", description=__doc__.split("\n")[0])
    parser.add_argument("--synthetic", type=Path, required=True, metavar="DIR",
                        help="write a BF16 V4.1 checkpoint with the released tensor names into DIR")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tiny", action="store_true",
                        help="small widths, every tensor seeded random, dense layers: what the CPU adapter runs")
    parser.add_argument("--quant", choices=("packed", "widened"),
                        help="store the release's narrow matrices packed (F8_E4M3 / E2M1 + F8_E8M0 scales), or as "
                             "the exact BF16 values of those codes")
    args = parser.parse_args(argv)
    try:
        root = write_synthetic(args.synthetic, layers=args.layers, experts=args.experts, seed=args.seed,
                               tiny=args.tiny, quant=args.quant)
    except ValueError as exc:
        parser.error(str(exc))
    index = open_checkpoint(root)
    print(json.dumps({"path": str(root), "shards": len(index.shards), "tensors": len(index.tensors),
                      "total_bytes": index.total_bytes, "dtype": index.dtype}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

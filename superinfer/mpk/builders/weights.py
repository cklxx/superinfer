"""Bind a DeepSeek-V4.1 checkpoint on disk to the weights a `GraphPlan` owns, one shard at a time.

`open_checkpoint` reads `config.json` and the header of every safetensors shard, never a tensor payload.
`map_parameters` resolves each plan weight key (`deepseek_v4_1.py` `PlanOp.weights`) to checkpoint tensor
names. `load_shard` maps one shard and returns zero-copy views, so the 1103 GB BF16 plan (510 GB on disk as
FP8/FP4) never has to fit twice. Torch is imported only for a CUDA device.

The tensor-name scheme is the released checkpoint's own (`layers.{L}.attn.wq_a.weight`, `ffn.experts.{e}.w1`),
the one `deepinfer/hugging_face/names.py` loads; the DeepSeek-V3 HF names (`kv_a_proj_with_mqa`, `q_b_proj`,
`o_proj`) are accepted as aliases when the native name is absent. `docs/checkpoint-v41.md` lists both.
"""

from __future__ import annotations

import json
import mmap
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

INDEX = "model.safetensors.index.json"

# safetensors dtype -> numpy storage dtype. numpy has no bf16/fp8: those come back as same-width raw bits,
# and `TensorInfo.dtype` keeps the real type.
_NUMPY = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F64": np.float64, "F8_E4M3": np.uint8,
          "F8_E5M2": np.uint8, "F8_E8M0": np.uint8, "I8": np.int8, "U8": np.uint8, "I16": np.int16,
          "I32": np.int32, "I64": np.int64, "BOOL": np.bool_}
_TORCH = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "F8_E4M3": "float8_e4m3fn",
          "F8_E5M2": "float8_e5m2", "F8_E8M0": "float8_e8m0fnu", "I8": "int8", "U8": "uint8", "I16": "int16",
          "I32": "int32", "I64": "int64", "BOOL": "bool"}
# Plan dtype -> the safetensors dtype it stores as, and the config.json spelling.
_PLAN_DTYPE = {"bf16": "BF16"}
_CONFIG_DTYPE = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
# Stored at higher precision than the plan; cast on load (gate.bias, attn_sink, hc_* are F32 in V4.1).
_WIDER = {"F32"}
# Quantized storage: legal only next to its `.scale` (F8_E8M0 block scales; I8 holds two packed FP4 E2M1).
_QUANTIZED = {"F8_E4M3", "I8", "U8"}


class CheckpointError(RuntimeError):
    """A checkpoint that cannot feed the plan. The message is one line and names the missing piece."""


class MissingShardError(CheckpointError):
    pass


class UnmappedOpError(CheckpointError):
    pass


class DtypeMismatchError(CheckpointError):
    pass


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
    shards: tuple[str, ...]  # file names, in index order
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
    index_path = root / INDEX
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
        shards = tuple(dict.fromkeys(weight_map.values()))
        absent = [s for s in shards if not (root / s).is_file()]
        if absent:
            raise _missing_shard(root, absent[0], len(shards), len(absent))
    else:
        weight_map = {}
        shards = tuple(p.name for p in sorted(root.glob("*.safetensors")))
        if not shards:
            raise CheckpointError(f"checkpoint missing: {index_path} (and no *.safetensors in {root})")
    tensors: dict[str, TensorInfo] = {}
    for shard in shards:
        for name, entry in _read_header(root / shard).items():
            tensors[name] = TensorInfo(shard, entry["dtype"], tuple(entry["shape"]), tuple(entry["data_offsets"]))
    for name, shard in weight_map.items():
        if tensors.get(name, None) is None or tensors[name].shard != shard:
            raise CheckpointError(f"{INDEX} puts {name} in {shard}, whose header does not hold it")
    return CheckpointIndex(root, config, shards, tensors)


# --- parameter map -----------------------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ParamEntry:
    """One plan weight bound to the checkpoint tensors that make it, concatenated along dim 0 in this order."""

    op: str
    op_index: int
    layer: int | None
    key: str  # the PlanOp.weights key
    tensors: tuple[str, ...]
    scales: tuple[str | None, ...]  # `.scale` per tensor, None when stored unquantized
    dtypes: tuple[str, ...]
    shards: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Unmapped:
    op: str
    op_index: int
    layer: int | None
    key: str
    reason: str


@dataclass
class ParameterMap:
    entries: list[ParamEntry] = field(default_factory=list)
    unmapped: list[Unmapped] = field(default_factory=list)  # plan weights with no checkpoint tensor
    unclaimed: list[str] = field(default_factory=list)  # checkpoint tensors (not scales) no plan op reads

    def covers(self, op: str) -> bool:
        """True when every weight of every op named `op` is mapped."""
        mapped = {e.op for e in self.entries}
        return op in mapped and not any(u.op == op for u in self.unmapped)

    def by_shard(self) -> dict[str, list[str]]:
        """Shard -> the tensors (and scales) the plan reads from it, so a loader opens each shard once."""
        out: dict[str, list[str]] = {}
        for e in self.entries:
            for name, scale, shard in zip(e.tensors, e.scales, e.shards):
                out.setdefault(shard, []).extend(n for n in (name, scale) if n)
        return out

    def require_complete(self) -> None:
        if self.unmapped:
            first = self.unmapped[0]
            raise UnmappedOpError(f"plan op {first.op} (index {first.op_index}, layer {first.layer}) weight "
                                  f"{first.key!r} has no checkpoint tensor: {first.reason}; "
                                  f"{len(self.unmapped)} plan weights unmapped")


# Plan weight key -> candidate name lists; each list is one concatenation, the first list fully present wins.
# `{p}` is the layer prefix (`layers.{L}` or `mtp.{k}`); `{e}` expands over experts. The first list is the
# released V4.1 name, the rest DeepSeek-V3 HF aliases.
_LAYER_RULES: dict[str, tuple[tuple[str, ...], ...]] = {
    "attn_norm.weight": (("{p}.attn_norm.weight",), ("{p}.input_layernorm.weight",)),
    "Wq.A|Wkv.A": (("{p}.attn.wq_a.weight", "{p}.attn.wkv.weight"),
                   ("{p}.self_attn.q_a_proj.weight", "{p}.self_attn.kv_a_proj_with_mqa.weight")),
    "Wq.norm.weight": (("{p}.attn.q_norm.weight",), ("{p}.self_attn.q_a_layernorm.weight",)),
    "Wq.B": (("{p}.attn.wq_b.weight",), ("{p}.self_attn.q_b_proj.weight",)),
    "kv_norm.weight": (("{p}.attn.kv_norm.weight",), ("{p}.self_attn.kv_a_layernorm.weight",)),
    "Wv.group": (("{p}.attn.wo_a.weight",),),
    "out_proj": (("{p}.attn.wo_b.weight",), ("{p}.self_attn.o_proj.weight",)),
    "ffn_norm.weight": (("{p}.ffn_norm.weight",), ("{p}.post_attention_layernorm.weight",)),
    "mlp.w13": (("{p}.ffn.w1.weight", "{p}.ffn.w3.weight"),
                ("{p}.mlp.gate_proj.weight", "{p}.mlp.up_proj.weight")),
    "mlp.w2": (("{p}.ffn.w2.weight",), ("{p}.mlp.down_proj.weight",)),
    "gate.weight": (("{p}.ffn.gate.weight",), ("{p}.mlp.gate.weight",)),
    "gate.bias": (("{p}.ffn.gate.bias",), ("{p}.mlp.gate.e_score_correction_bias",)),
    "shared_experts.w13": (("{p}.ffn.shared_experts.w1.weight", "{p}.ffn.shared_experts.w3.weight"),
                           ("{p}.mlp.shared_experts.gate_proj.weight", "{p}.mlp.shared_experts.up_proj.weight")),
    "shared_experts.w2": (("{p}.ffn.shared_experts.w2.weight",), ("{p}.mlp.shared_experts.down_proj.weight",)),
    "experts.w13": (("{p}.ffn.experts.{e}.w1.weight", "{p}.ffn.experts.{e}.w3.weight"),
                    ("{p}.mlp.experts.{e}.gate_proj.weight", "{p}.mlp.experts.{e}.up_proj.weight")),
    "experts.w2": (("{p}.ffn.experts.{e}.w2.weight",), ("{p}.mlp.experts.{e}.down_proj.weight",)),
    "mtp_norm.weight": (("{p}.norm.weight",), ("{p}.shared_head.norm.weight",)),
}
_GLOBAL_RULES: dict[str, tuple[tuple[str, ...], ...]] = {
    "embed_tokens": (("embed.weight",), ("embed_tokens.weight",)),
    "norm.weight": (("norm.weight",),),
    "lm_head": (("head.weight",), ("lm_head.weight",)),
}
# Plan weights V4.1 stores no tensor for, and why (listed as unmapped, not skipped).
_NO_TENSOR = {
    "q_norm.weight": "dense_attention's per-head q norm (head_dim) has no V4.1 tensor; attn.q_norm is the "
                     "q_lora_rank norm, mapped to q_a_norm",
    "enorm.weight": "the V4.1 MTP block has no enorm; mtp.0 carries main_norm/main_proj (DSpark), not modelled",
    "hnorm.weight": "the V4.1 MTP block has no hnorm; mtp.0 carries main_norm/main_proj (DSpark), not modelled",
    "eh_proj": "the V4.1 MTP block has no eh_proj; mtp.0.main_proj is [hidden, 3*hidden] (DSpark), not modelled",
}


def _layer_prefix(layer: int | None, n_main: int) -> str | None:
    if layer is None:
        return None
    return f"layers.{layer}" if layer < n_main else f"mtp.{layer - n_main}"


def _expand(names: tuple[str, ...], prefix: str | None, experts: int) -> list[str]:
    out: list[str] = []
    for e in range(experts) if any("{e}" in n for n in names) else (None,):
        out += [n.format(p=prefix, e=e) for n in names]
    return out


def _check_dtype(index: CheckpointIndex, name: str, plan_dtype: str) -> str | None:
    """The `.scale` name for a quantized tensor, None for an unquantized one; DtypeMismatchError otherwise."""
    info = index.tensors[name]
    if info.dtype == _PLAN_DTYPE[plan_dtype] or info.dtype in _WIDER:
        return None
    if info.dtype in _QUANTIZED:
        scale = index.resolve(f"{name.removesuffix('.weight')}.scale")
        if scale is not None:
            return scale
        raise DtypeMismatchError(f"checkpoint tensor {name} is {info.dtype} with no "
                                 f"{name.removesuffix('.weight')}.scale; the plan dtype is {plan_dtype}")
    raise DtypeMismatchError(f"checkpoint tensor {name} is {info.dtype}; the plan dtype {plan_dtype} accepts "
                             f"{_PLAN_DTYPE[plan_dtype]}, {sorted(_WIDER)} or scaled {sorted(_QUANTIZED)}")


def map_parameters(index: CheckpointIndex, plan: Any) -> ParameterMap:
    """Bind every weight of every plan op to checkpoint tensors. Unmapped weights are listed, never dropped.

    Raises DtypeMismatchError when the config's dtype or a mapped tensor's storage cannot feed `plan.dtype`.
    """
    if plan.dtype not in _PLAN_DTYPE:
        raise DtypeMismatchError(f"plan dtype {plan.dtype!r}: the map knows {sorted(_PLAN_DTYPE)}")
    declared = _CONFIG_DTYPE.get(str(index.dtype), index.dtype)
    if declared is not None and declared != plan.dtype:
        raise DtypeMismatchError(f"checkpoint config.json dtype {index.dtype} does not match plan dtype {plan.dtype}")
    text = index.config.get("text_config", index.config)
    n_main = int(text["num_hidden_layers"])
    result = ParameterMap()
    claimed: set[str] = set()
    for op in plan.ops:
        for key, shape in op.weights.items():
            prefix = _layer_prefix(op.layer, n_main)
            rules = _GLOBAL_RULES.get(key) if prefix is None else _LAYER_RULES.get(key)
            if rules is None:
                why = _NO_TENSOR.get(key, f"no naming rule for plan weight {key!r}")
                result.unmapped.append(Unmapped(op.name, op.index, op.layer, key, why))
                continue
            experts = shape[0] if key.startswith("experts.") else 1
            found, tried = None, []
            for names in rules:
                wanted = _expand(names, prefix, experts)
                resolved = [index.resolve(n) for n in wanted]
                if all(resolved):
                    found = resolved
                    break
                tried.append(next(n for n, r in zip(wanted, resolved) if r is None))
            if found is None:
                result.unmapped.append(Unmapped(op.name, op.index, op.layer, key,
                                                f"absent from the checkpoint: {' / '.join(tried)}"))
                continue
            scales = tuple(_check_dtype(index, n, plan.dtype) for n in found)
            result.entries.append(ParamEntry(op.name, op.index, op.layer, key, tuple(found), scales,
                                             tuple(index.tensors[n].dtype for n in found),
                                             tuple(index.tensors[n].shard for n in found)))
            claimed.update(found)
            claimed.update(s for s in scales if s)
    result.unclaimed = sorted(n for n in index.tensors if n not in claimed and not n.endswith(".scale"))
    return result


# --- loading -----------------------------------------------------------------------------------------------------

def load_shard(index: CheckpointIndex, shard: str, device: str = "cpu") -> dict[str, Any]:
    """Every tensor of one shard. CPU: read-only numpy views over the shard's mapping (no copy; bf16/fp8 as raw
    bits, see `_NUMPY`). CUDA: torch tensors, each copied once from the mapping to the device."""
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
            array = np.frombuffer(mapped, dtype=_NUMPY[t.dtype], count=t.nbytes // np.dtype(_NUMPY[t.dtype]).itemsize,
                                  offset=base + t.offsets[0]).reshape(t.shape)
            array.flags.writeable = False
            out[n] = array
        return out
    import torch  # a device load only

    raw = torch.frombuffer(mapped, dtype=torch.uint8)
    return {n: raw[base + t.offsets[0]:base + t.offsets[1]].view(getattr(torch, _TORCH[t.dtype])).reshape(t.shape)
            .to(device) for n, t in infos.items()}

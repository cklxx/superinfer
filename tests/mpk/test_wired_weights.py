"""Every weight a wired SM90 task reads has a producer, at the values the model defines.

The H200 run stopped at "op swa_kv_store#5 (layer 0) kernel v41_swa_kv_store_sm90 weight cos was not loaded"
(docs/reports/h200-run-2026-10-26.md): a registrar read a weight no builder wrote. This file closes that class:

1. What is read. Per wired kernel, the persistent pointers its header reads (`tasks/hopper/v41_*.cuh`, every
   `void const *` parameter classified below as weight or activation) and the keys its registrar passes through
   `_Wiring.weight` (wire.py, read from the source). The two must agree, and every op of the release plan reads
   exactly the weights it declares.
2. Who writes it. Every weight read from a checkpoint resolves to the release checkpoint's own tensors, at the
   plan's element count (`tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv`: name, dtype, shape from the
   48 shard headers at the pinned revision) and is written by `weights.write_synthetic`; every derived weight
   (`weights.COMPUTED_WEIGHTS`) is built by `fuse_weights` at the declared shape, float32, with the RoPE deepinfer
   gives that layer (deepinfer/hugging_face/config.py + model_executor/layers/rotary_embedding.py, restated
   independently here).
   Weights a header reads through `float const *` fuse to float32.

CPU only. Not portable: it reads the Mirage adapter's wiring and headers.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

REPO = Path(__file__).resolve().parents[2]
HEADERS = REPO / "superinfer/mpk/adapters/mirage/runtime/tasks/hopper"
TENSORS = REPO / "tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv"
FULL = json.loads(weights.FIXTURE_CONFIG.read_text())
SEQ = 63

# Wired v41 kernel -> (header, the impl's weight pointers, the impl's activation pointers): every `void const *X_ptr`
# parameter of the impl is in exactly one of the two. A weight pointer X is the registrar's `X=w.weight(op, key)`.
V41_POINTERS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "v41_router_topk_sm90": ("v41_router_topk_hopper.cuh", ("bias",), ("logits",)),
    "v41_inverse_rope_sm90": ("v41_inverse_rope_hopper.cuh", ("cos", "sin"), ("input",)),
    "v41_sparse_mla_split_sm90": ("v41_sparse_mla_hopper.cuh", (), ("q", "rows")),
    "v41_sparse_mla_merge_sm90": ("v41_sparse_mla_hopper.cuh", ("sink",), ("partial", "lse")),
    "v41_index_logits_sm90": ("v41_index_hopper.cuh", (), ("q", "w", "k", "k_scale")),
    "v41_index_topk_sm90": ("v41_index_hopper.cuh", (), ("logits",)),
    "v41_swa_kv_store_sm90": ("v41_swa_kv_store_hopper.cuh", ("weight", "cos", "sin"), ("input",)),
    "v41_kv_gather_sm90": ("v41_kv_gather_hopper.cuh", (), ("swa", "topk", "cache_c")),
    "v41_index_q_prep_sm90": ("v41_index_q_prep_hopper.cuh", ("cos", "sin"), ("q_in", "w_in")),
    "v41_index_k_store_sm90": ("v41_index_k_store_hopper.cuh", ("weight", "cos", "sin"), ("k_in",)),
    "v41_kv_compress_sm90": ("v41_kv_compress_hopper.cuh", ("weight", "cos", "sin"), ("proj",)),
    "v41_argmax_slots_sm90": ("v41_argmax_slots_hopper.cuh", (), ("value", "index", "slots")),
}
# A kernel whose task has more than one impl (one per mode): its pointers are theirs together.
_IMPLS = {"v41_argmax_slots_sm90": ("v41_argmax_slot_pack_hopper_impl", "v41_argmax_slot_unpack_hopper_impl")}


def _impl_pointers(header: str, kernel: str) -> dict[str, str]:
    """`void const *X_ptr` parameters of the kernel's `_hopper_impl`, X -> the type its body casts it to."""
    text = (HEADERS / header).read_text()
    cast = {}
    for impl in _IMPLS.get(kernel, (kernel.removesuffix("_sm90") + "_hopper_impl",)):
        match = re.search(rf"{impl}\s*\(([^)]*)\)\s*{{", text)
        assert match, f"{header} has no {impl}"
        names = re.findall(r"void const \*(\w+)_ptr", match[1])
        body = text[match.end():]
        for name in names:
            typed = re.search(rf"static_cast<(\w+) const \*>\({name}_ptr\)", body)
            cast[name] = typed[1] if typed else "?"
    return cast


def _weight_key(node: ast.AST) -> tuple[bool, str | None]:
    """(is a `w.weight(op, key)` call, its key; None when the key is the op's one declared weight)."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "weight":
        key = node.args[1]
        return True, key.value if isinstance(key, ast.Constant) else None
    return False, None


def _registrar_weights(fn: Any) -> dict[str, str | None]:
    """layer kwarg -> weight key, for every `kwarg=w.weight(op, key)` a registrar passes."""
    found: dict[str, str | None] = {}
    for node in ast.walk(ast.parse(inspect.getsource(fn))):
        if isinstance(node, ast.keyword):
            is_weight, key = _weight_key(node.value)
            if is_weight:
                found[node.arg] = key
    return found


def _registrar_keys(fn: Any) -> list[str | None]:
    """The key of every `w.weight(op, key)` call in a registrar, wherever its result goes."""
    return [key for is_weight, key in map(_weight_key, ast.walk(ast.parse(inspect.getsource(fn)))) if is_weight]


def _plan(cfg: dict) -> Any:
    return build_v41_graph(cfg, seq_len=SEQ, max_new=1)


def _reads(plan: Any) -> dict[tuple[int, str], tuple[int, ...]]:
    """(op index, key) -> declared shape of every weight a wired op's registrar reads."""
    out = {}
    for op, kernel, register in wire.resolve(plan):
        keys = _registrar_keys(register)
        read = set(op.weights) if None in keys else set(keys)
        assert read == set(op.weights), (op.name, kernel, sorted(read), sorted(op.weights))
        out |= {(op.index, key): tuple(op.weights[key]) for key in read}
    return out


class _ReleaseTensors:
    """`CheckpointIndex.resolve` over the release checkpoint's tensors (each routed expert pattern is one row)."""

    def __init__(self) -> None:
        self.rows: dict[str, tuple[str, tuple[int, ...], int]] = {}  # name or pattern -> dtype, shape, experts
        for line in TENSORS.read_text().splitlines():
            name, dtype, shape, *experts = line.split("\t")
            self.rows[name] = (dtype, tuple(map(int, shape.split(","))), int(experts[0]) if experts else 0)

    def _row(self, name: str) -> tuple[str, tuple[int, ...], int] | None:
        expert = re.search(r"\.experts\.(\d+)\.", name)
        if not expert:
            return self.rows.get(name)
        row = self.rows.get(name.replace(expert[0], ".experts.{e}."))
        return row if row and int(expert[1]) < row[2] else None

    def resolve(self, name: str) -> str | None:
        return name if self._row(name) else None

    def values(self, name: str) -> int:
        """Logical values of a tensor: an I8 byte holds two E2M1 codes."""
        dtype, shape, _ = self._row(name)
        return math.prod(shape) * (2 if dtype == "I8" else 1)


# -- 1. what the kernels read ---------------------------------------------------------------------------------------

def test_every_wired_v41_kernel_reads_the_weights_its_registrar_passes() -> None:
    wired = {k for k in wire.REGISTRARS if k.startswith("v41_")}
    assert wired == V41_POINTERS.keys(), "classify the pointers of every wired v41 kernel in V41_POINTERS"
    for kernel, (header, weight_ptrs, activation_ptrs) in V41_POINTERS.items():
        pointers = _impl_pointers(header, kernel)
        assert set(pointers) == set(weight_ptrs) | set(activation_ptrs), (kernel, sorted(pointers))
        assert not set(weight_ptrs) & set(activation_ptrs), kernel
        passed = _registrar_weights(wire.REGISTRARS[kernel])
        assert set(passed) == set(weight_ptrs), (kernel, sorted(passed), weight_ptrs)


def test_the_release_plan_reads_every_declared_weight_of_every_wired_op() -> None:
    plan = _plan(FULL)
    assert wire.unwired_kinds(plan) == []
    reads = _reads(plan)
    assert reads.keys() == {(op.index, key) for op in plan.ops for key in op.weights}
    assert len(reads) == 827, len(reads)


# -- 2. who writes it -----------------------------------------------------------------------------------------------

def test_every_checkpoint_weight_read_resolves_to_release_tensors_of_its_size() -> None:
    plan = _plan(FULL)
    index, n_main = _ReleaseTensors(), FULL["text_config"]["num_hidden_layers"]
    missing = []
    for (i, key), shape in _reads(plan).items():
        if key in weights.COMPUTED_WEIGHTS:
            continue
        op = plan.ops[i]
        found, why = weights._resolve_weight(index, key, shape, weights._layer_prefix(op.layer, n_main))
        if found is None:
            missing.append(f"{op.name}#{i} {key}: {why}")
        elif sum(map(index.values, found)) != op.repeat * math.prod(shape):
            missing.append(f"{op.name}#{i} {key}: {sum(map(index.values, found))} values, plan shape {shape}")
    assert missing == [], missing


@pytest.mark.parametrize("layers, tiny", [(40, False), (4, True)])
def test_every_checkpoint_weight_read_is_written_by_the_synthetic_builder(tmp_path: Path, layers: int,
                                                                          tiny: bool) -> None:
    root = weights.write_synthetic(tmp_path / "ckpt", layers=layers, experts=8, tiny=tiny)
    index = weights.open_checkpoint(root)
    plan = _plan(index.config)
    pmap = weights.map_parameters(index, plan)
    assert pmap.unmapped_ops == [], [pmap.reasons[k] for k in pmap.unmapped_ops[:3]]
    stored = {k for k in _reads(plan) if k[1] not in weights.COMPUTED_WEIGHTS}
    assert stored <= set(pmap.entries.values()), sorted(stored - set(pmap.entries.values()))[:5]


def test_float_pointers_fuse_to_float32(tmp_path: Path) -> None:
    root = weights.write_synthetic(tmp_path / "ckpt", layers=2, experts=8, tiny=True)
    index = weights.open_checkpoint(root)
    plan = _plan(index.config)
    pmap = weights.map_parameters(index, plan)
    tensors: dict[str, Any] = {}

    def upload(name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
        if name in pmap.entries:
            torch_dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[dtype]
            tensors[name] = torch.frombuffer(bytearray(data), dtype=torch_dtype).reshape(shape)

    load_checkpoint(root, upload)
    fused = weights.fuse_weights(plan, pmap, tensors)
    checked = 0
    for op, kernel, register in wire.resolve(plan):
        if kernel not in V41_POINTERS:
            continue
        header, weight_ptrs, _ = V41_POINTERS[kernel]
        cast = _impl_pointers(header, kernel)
        for ptr, key in _registrar_weights(register).items():
            want = {"float": torch.float32, "TC": torch.float32, "T": torch.bfloat16}[cast[ptr]]
            assert fused[(op.index, key)].dtype == want, (op.name, key, cast[ptr], fused[(op.index, key)].dtype)
            checked += 1
    assert checked > 0


# -- the derived tables: deepinfer's RoPE per layer ------------------------------------------------------------------

def _deepinfer_rope(layer: int) -> tuple[float, dict | None]:
    """(base, yarn params) deepinfer builds for `layer` (hugging_face/config.py `_build_attn_module_list` overlaid
    on `_GPT_DEFAULTS`; mla_attn.py:277 picks compress_rope_theta when the layer packs heads)."""
    from deepinfer.hugging_face import config as di

    text = FULL["text_config"]
    specs = di._build_attn_module_list(text, di._shared_layer_cfg(text))
    n_main = text["num_hidden_layers"]
    cfg = {**di._GPT_DEFAULTS, "rope_theta": text["rope_theta"],
           **specs[layer if layer < n_main else layer + 1].cfg}  # specs[n_main] is the lm head placeholder
    base = cfg["compress_rope_theta"] if cfg["n_packed_heads"] > 0 else cfg["rope_theta"]
    return float(base), (cfg["rope_yarn_params"] if cfg["rope_variant"] == "yarn" else None)


def _deepinfer_inv_freq(base: float, yarn: dict | None, dim: int) -> torch.Tensor:
    """rotary_embedding.py RotaryEmbedding / YaRNScalingRotaryEmbedding._compute_inv_freq, on the CPU in float64;
    mscale is 1 (`mscale=False`)."""
    pos = base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    if yarn is None:
        return 1.0 / pos

    def correction(rotations: float) -> float:
        original = yarn["original_max_position_embeddings"]
        return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(correction(yarn["beta_fast"])), 0)
    high = min(math.ceil(correction(yarn["beta_slow"])), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float64) - low) / ((high + 0.001 if low == high else high) - low))
    mask = 1 - ramp.clamp(0, 1)
    return 1.0 / (yarn["factor"] * pos) * (1 - mask) + 1.0 / pos * mask


def test_every_derived_weight_read_is_built_with_its_layers_rope() -> None:
    plan = _plan(FULL)
    dim = FULL["text_config"]["qk_rope_head_dim"]
    fused = weights.fuse_weights(plan, weights.ParameterMap(config=FULL), {})
    computed = {k: s for k, s in _reads(plan).items() if k[1] in weights.COMPUTED_WEIGHTS}
    assert len(computed) == 192, len(computed)
    seen = set()
    positions = torch.arange(SEQ + 1, dtype=torch.float64)[:, None]
    for (i, key), shape in computed.items():
        op, table = plan.ops[i], fused[(i, key)]
        assert tuple(table.shape) == shape and table.dtype == torch.float32, (op.name, key)
        base, yarn = _deepinfer_rope(op.layer)
        angle = positions * _deepinfer_inv_freq(base, yarn, dim)[None, :]
        want = (angle.sin() if key == "sin" else angle.cos()).float()
        torch.testing.assert_close(table, want, rtol=0, atol=2e-6,
                                   msg=lambda m, op=op, key=key: f"{op.name}#{op.index} (layer {op.layer}) {key}: {m}")
        seen.add((base, yarn is not None))
    assert seen == {(10000.0, False), (160000.0, True)}, seen  # both RoPEs of the release plan were checked

"""Host Engram addressing, matching DeepInfer's NgramHashMapping and TileKernels 2.1.0.

Token windows are newest first, already compressed when tokenizer compression is enabled.
No tokenizer, checkpoint, device library or runtime is loaded by this module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isqrt, prod
from typing import Any

import numpy as np

ENGRAM_OPS = ("engram_hash", "engram_gather", "engram_projection", "engram_gate")
NGRAM_OP = "engram_ngram"  # the decoder's window producer: one per plan, ahead of the first Engram layer


def has_engram(plan: Any) -> bool:
    return ("engram_layer_ids" in plan.unmodeled or bool(getattr(plan, "engram_layer_ids", ()))
            or any(op.name in ENGRAM_OPS for op in plan.ops))


def engram_plan_gaps(plan: Any) -> list[str]:
    """Missing pieces in the module's actual op/dataflow contract, without loading an adapter.

    Merely deleting unmodeled metadata cannot authorize a half-wired module: the
    requested layers are also declared on the plan, and each must have a complete chain.
    """
    if not has_engram(plan):
        return []
    layers = tuple(dict.fromkeys((*getattr(plan, "engram_layer_ids", ()),
                                 *(op.layer for op in plan.ops if op.name in ENGRAM_OPS))))
    if not layers:
        return ["no wired n-gram hash producer or row gather", "no wired engram_projection or engram_gate consumer"]
    gaps = []
    for layer in layers:
        if layer is None:
            gaps.append("Engram ops have no configured layer")
            continue
        ops = [op for op in plan.ops if op.layer == layer and op.name in ENGRAM_OPS]
        by_name = {op.name: op for op in ops}
        for name in ENGRAM_OPS:
            if sum(op.name == name for op in ops) != 1:
                gaps.append(f"layer {layer}: needs exactly one wired {name}")
        if any(name not in by_name for name in ENGRAM_OPS):
            continue
        produced = {}
        contracts = {
            "engram_hash": ({"ngram_token_ids"}, {"engram_hash_ids"}, set()),
            "engram_gather": ({"engram_hash_ids"}, {"engram_rows"}, {"engram.embed.weight"}),
            "engram_projection": ({"engram_rows"}, {"engram_kv"}, {"engram.wkv"}),
            "engram_gate": ({"engram_hidden", "engram_kv"}, {"engram_output"}, {"engram.q_weight", "engram.k_weight"}),
        }
        if "hc_trunk" in by_name["engram_gate"].inputs:  # the decoder's gate: the hc trunk in place
            contracts["engram_gate"] = ({"hc_trunk", "engram_kv"}, {"hc_trunk"}, {"engram.q_weight", "engram.k_weight"})
        trunk_in, trunk_out = gate_trunk(by_name["engram_gate"])
        for op in ops:
            inputs, outputs, weights = contracts[op.name]
            if op.kernel is not None or set(op.inputs) != inputs or set(op.outputs) != outputs or set(op.weights) != weights:
                gaps.append(f"layer {layer}: {op.name} has no matching CPU glue operand contract")
            for key, shape in op.inputs.items():
                if key not in ("ngram_token_ids", "engram_hidden", "hc_trunk") and produced.get(key) != shape:
                    gaps.append(f"layer {layer}: {op.name} input {key} has no matching earlier producer")
            produced.update(op.outputs)
        try:
            hashed, gather, project, gate = (by_name[name] for name in ENGRAM_OPS)
            batch, heads = hashed.outputs["engram_hash_ids"]
            tokens, hc, hidden = gate.outputs[trunk_out]
            rows = gather.weights["engram.embed.weight"]
            windows = hashed.inputs["ngram_token_ids"]
            if (batch != plan.batch or tokens != batch or min(batch, heads, hc, hidden, *rows) < 1
                    or len(windows) != 2 or windows[0] != batch or windows[1] < 2 or heads % (windows[1] - 1)
                    or gate.inputs[trunk_in] != (batch, hc, hidden)
                    or gate.inputs["engram_kv"] != (batch, hc + 1, hidden)
                    or project.weights["engram.wkv"] != ((hc + 1) * hidden, heads * rows[1])
                    or gather.outputs["engram_rows"] != (batch, heads, rows[1])
                    or gate.weights["engram.q_weight"] != (hc, hidden)
                    or gate.weights["engram.k_weight"] != (hc, hidden)
                    or gather.attrs["row_start"] < 0
                    or gather.attrs["row_end"] - gather.attrs["row_start"] != rows[0]
                    or gate.attrs["eps"] <= 0 or gate.attrs["clamp_value"] <= 0):
                gaps.append(f"layer {layer}: engram_gather/projection/gate shapes or scalars do not match")
        except (KeyError, TypeError, ValueError):
            gaps.append(f"layer {layer}: incomplete engram_gather/projection/gate addressing metadata")
    return gaps


def gate_trunk(op: Any) -> tuple[str, str]:
    """(input, output) names of an engram_gate's trunk: the module's engram_hidden -> engram_output, or the
    decoder's hc_trunk in place (`build_decoder_engram_ops`)."""
    return ("hc_trunk", "hc_trunk") if "hc_trunk" in op.inputs else ("engram_hidden", "engram_output")


def _next_prime(start: int) -> int:
    candidate = max(2, start + 1)
    while any(candidate % divisor == 0 for divisor in range(2, isqrt(candidate) + 1)):
        candidate += 1
    return candidate


@dataclass(frozen=True)
class NgramHashMapping:
    layer_ids: tuple[int, ...]
    multipliers: tuple[tuple[int, ...], ...]
    vocab_sizes: tuple[tuple[tuple[int, ...], ...], ...]
    token_vocab_size: int

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, seed: int = 0) -> NgramHashMapping:
        """HF text config -> the exact per-layer primes and seeded odd multipliers.

        DeepInfer: engram_metadata.py:63-116 and hugging_face/config.py:195-214.
        Primes are unique across all layers, orders and heads, in config order.
        """
        cfg = config.get("text_config", config)
        layers = tuple(int(layer) for layer in cfg["engram_layer_ids"])
        order, heads = int(cfg["engram_max_ngram_size"]), int(cfg["engram_n_heads"])
        vocab = int(cfg.get("engram_compressed_vocab_size") or cfg["vocab_size"])
        table_vocab = int(cfg["engram_vocab_size"])
        if not layers or order < 2 or heads < 1 or vocab < 1 or table_vocab < 2 or len(set(layers)) != len(layers):
            raise ValueError("Engram hash needs distinct layers, order >= 2 and positive head/vocabulary sizes")
        seen, sizes, multipliers = set(), [], []
        bound = max(1, (np.iinfo(np.int64).max // vocab) // 2)
        for layer in layers:
            per_order = []
            for _ in range(order - 1):
                start, primes = table_vocab - 1, []
                for _ in range(heads):
                    prime = _next_prime(start)
                    while prime in seen:
                        prime = _next_prime(prime)
                    seen.add(prime)
                    primes.append(prime)
                    start = prime
                per_order.append(tuple(primes))
            sizes.append(tuple(per_order))
            rng = np.random.default_rng(int(seed + 10007 * layer))
            multipliers.append(tuple(int(x) for x in rng.integers(0, bound, size=order, dtype=np.int64) * 2 + 1))
        return cls(layers, tuple(multipliers), tuple(sizes), vocab)

    @property
    def offsets(self) -> np.ndarray:
        sizes = np.asarray(self.vocab_sizes, dtype=np.int64).reshape(len(self.layer_ids), -1)
        return np.concatenate([np.zeros((len(self.layer_ids), 1), dtype=np.int64), sizes[:, :-1].cumsum(-1)], -1)

    def hash_ids(self, token_ids: Sequence[Sequence[int]] | np.ndarray, *,
                 image_token_mask: Sequence[bool] | None = None) -> np.ndarray:
        """Newest-first windows [tokens, max_order] -> int32 [layers, tokens, orders * heads].

        TileKernels torch/engram.py:134-180. History padding/compression belongs to the
        caller. Masked image rows return -1 and must never index an embedding table.
        """
        tokens = np.asarray(token_ids)
        order = len(self.multipliers[0])
        if tokens.ndim != 2 or tokens.shape[1] != order or tokens.dtype.kind not in "iu":
            raise ValueError(f"Engram token windows must be integer [tokens, {order}]")
        mask = np.zeros(len(tokens), dtype=bool) if image_token_mask is None else np.asarray(image_token_mask, dtype=bool)
        if mask.shape != (len(tokens),):
            raise ValueError("Engram image mask must have one entry per token")
        if np.any((tokens[~mask] < 0) | (tokens[~mask] >= self.token_vocab_size)):
            raise ValueError(f"Engram token ids must be in [0, {self.token_vocab_size}) after compression")
        products = tokens.astype(np.int64)[None, :, :] * np.asarray(self.multipliers, dtype=np.int64)[:, None, :]
        hashes, result = products[:, :, 0].copy(), []
        sizes = np.asarray(self.vocab_sizes, dtype=np.int64)
        for index in range(1, order):
            hashes ^= products[:, :, index]
            result.append(hashes[:, :, None] % sizes[:, None, index - 1, :])
        out = np.concatenate(result, -1) + self.offsets[:, None, :]
        out[:, mask, :] = -1
        if out.max(initial=0) > np.iinfo(np.int32).max:
            raise ValueError("Engram table row ids exceed int32")
        return out.astype(np.int32)


def _module_bytes(op: Any) -> None:
    """Exact CPU operand bytes: int32 IDs, BF16 maths, checkpoint-width packed weights."""
    from superinfer.mpk.builders.deepseek_v4_1 import _op_bytes

    _op_bytes(op, 2)
    integer_keys = {"tokens", "ngram_token_ids", "engram_hash_ids"}
    op.activation_bytes = sum(prod(shape) * (4 if key in integer_keys else 2)
                              for operands in (op.inputs, op.outputs) for key, shape in operands.items())
    if op.weight_format == "w4a8":
        if op.name == "engram_gather":
            rows, width = op.weights["engram.embed.weight"]
            op.param_bytes = rows * width + rows * (width // 32)
        elif op.name == "engram_projection":
            rows, width = op.weights["engram.wkv"]
            op.param_bytes = rows * width + -(-rows // 32) * (width // 32)


def ngram_attrs(config: Mapping[str, Any]) -> dict[str, int]:
    """The window's scalars: its width (engram_max_ngram_size), the raw pad id that stands before position 0
    (engram_pad_token_id; DeepInfer's DEEPINFER_ENGRAM_PAD_TOKEN, 2) and the compressed vocabulary (0: none)."""
    cfg = config.get("text_config", config)
    return {"order": int(cfg["engram_max_ngram_size"]), "pad_token_id": int(cfg.get("engram_pad_token_id", 2)),
            "compressed_vocab": int(cfg.get("engram_compressed_vocab_size") or 0)}


def build_ngram_op(config: Mapping[str, Any], *, batch: int = 1) -> Any:
    """engram_ngram: the step's token -> its compressed, newest-first window, int64 [batch, engram_max_ngram_size].

    window[r] = lut[token at position - r], and lut[engram_pad_token_id] where position - r < 0 (DeepInfer
    prepare_tensor_input_zos.py:188, ngram_token_ids[q, r] = compressed_token[pos_q - r]). lut is the tokenizer's
    compression table (CompressedTokenizer.lookup_table, int32 [vocab_size]); the identity when the config has no
    engram_compressed_vocab_size. The runtime supplies it, as it supplies the token stream.

    Where the window comes from: no host input. On the device the persistent kernel already keeps each request's
    tokens (the `tokens` meta buffer argmax writes and embedding reads, at `step`); the task reads positions
    step .. step - (order - 1) of it through the lut. On the CPU the runtime keeps the tokens this op has seen per
    slot, position by position, which is the same sequence.
    """
    from superinfer.mpk.builders.deepseek_v4_1 import PlanOp

    attrs = ngram_attrs(config)
    if attrs["order"] < 2 or batch < 1:
        raise ValueError("Engram windows need engram_max_ngram_size >= 2 and a positive batch")
    op = PlanOp(NGRAM_OP, "engram", None, inputs={"tokens": (batch, 1)},
                outputs={"ngram_token_ids": (batch, attrs["order"])}, attrs=attrs)
    _module_bytes(op)
    return op


def build_engram_gather_plan(config: Mapping[str, Any], *, layer: int, batch: int = 1,
                             row_range: tuple[int, int] | None = None, weights: str = "bf16") -> Any:
    """An explicit Engram module subplan: host windows -> hash IDs -> local BF16 rows.

    This subplan does not manufacture an hc_mult trunk or claim to execute the decoder.
    `row_range` is the owning rank's [lo, hi) block, as recorded by TPShard.gathers.
    External ngram_token_ids are compressed, newest-first windows, not raw input_tokens.
    `weights='w4a8'` keeps the release FP8 table with per-row/32-column scales;
    the adapter widens selected rows only. `bf16` takes an already widened table.
    """
    from superinfer.mpk.builders.deepseek_v4_1 import WEIGHT_FORMATS, GraphPlan, PlanOp, derive_dims

    cfg = config.get("text_config", config)
    if weights not in WEIGHT_FORMATS:
        raise ValueError(f"Engram weights must be one of {WEIGHT_FORMATS}")
    mapping = NgramHashMapping.from_config(config)
    if layer not in mapping.layer_ids or batch < 1:
        raise ValueError("Engram module needs a configured layer and positive batch")
    layer_index = mapping.layer_ids.index(layer)
    sizes = np.asarray(mapping.vocab_sizes[layer_index])
    rows = int(cfg["engram_num_embeddings"][layer_index])
    lo, hi = row_range if row_range is not None else (0, rows)
    if rows < int(sizes.sum()) or not 0 <= lo < hi <= rows:
        raise ValueError("Engram row block must fit the table and the table must contain every hash bucket")
    order, heads = sizes.shape
    dim = int(cfg["engram_head_dim"])
    if dim < 1:
        raise ValueError("Engram head dimension must be positive")
    if weights == "w4a8" and dim % 32:
        raise ValueError("Packed Engram head dimension must be a multiple of 32")
    ids, gathered = (batch, order * heads), (batch, order * heads, dim)
    ops = [
        PlanOp("engram_hash", "engram", None, inputs={"ngram_token_ids": (batch, order + 1)},
               outputs={"engram_hash_ids": ids}, layer=layer,
               # the device hash's constants (v41_engram_hopper.cuh): this layer's odd multipliers, the primes in
               # (order, head) order and their exclusive row offsets
               attrs={"multipliers": list(mapping.multipliers[layer_index]), "primes": [int(p) for p in sizes.flat],
                      "offsets": [int(o) for o in mapping.offsets[layer_index]]}),
        PlanOp("engram_gather", "engram", None, inputs={"engram_hash_ids": ids},
               outputs={"engram_rows": gathered}, weights={"engram.embed.weight": (hi - lo, dim)},
               layer=layer, attrs={"row_start": lo, "row_end": hi}),
    ]
    for index, op in enumerate(ops):
        op.index = index
        op.weight_format = weights
        _module_bytes(op)
    derived = derive_dims(cfg)
    return GraphPlan(model_type="engram", batch=batch, seq_len=1, max_new=1, dtype="bf16", device="cpu",
                     target_cc=90, attention_impl="engram module", include_mtp=False, ops=ops, derived=derived,
                     unmodeled={"engram_layer_ids": "Engram rows have no wired projection or engram_gate consumer"},
                     kv_cache_bytes=0, engram_layer_ids=(layer,), weights=weights)


def build_engram_plan(config: Mapping[str, Any], *, layer: int, batch: int = 1,
                      row_range: tuple[int, int] | None = None, weights: str = "bf16") -> Any:
    """Engram module: explicit host windows and [batch,hc_mult,hidden] trunk -> gated trunk.

    The projection and both RMSNorm weights use the released checkpoint tensor names.
    `weights='w4a8'` also keeps projection codes with their 32x32 block scales.
    No HC mixing, decoder execution, tokenizer compression or remote gather is implied.
    """
    from superinfer.mpk.builders.deepseek_v4_1 import PlanOp

    cfg = config.get("text_config", config)
    plan = build_engram_gather_plan(config, layer=layer, batch=batch, row_range=row_range, weights=weights)
    hc, hidden = int(cfg["hc_mult"]), int(cfg["hidden_size"])
    if hc < 1:
        raise ValueError("Engram gate needs positive hc_mult")
    shape = plan.ops[-1].outputs["engram_rows"]
    kv, trunk = (batch, hc + 1, hidden), (batch, hc, hidden)
    plan.ops += [
        PlanOp("engram_projection", "engram", None, inputs={"engram_rows": shape}, outputs={"engram_kv": kv},
               weights={"engram.wkv": ((hc + 1) * hidden, shape[1] * shape[2])}, layer=layer),
        PlanOp("engram_gate", "engram", None, inputs={"engram_hidden": trunk, "engram_kv": kv},
               outputs={"engram_output": trunk}, weights={"engram.q_weight": (hc, hidden),
                                                         "engram.k_weight": (hc, hidden)}, layer=layer,
               attrs={"eps": float(cfg["rms_norm_eps"]), "clamp_value": 1e-6}),
    ]
    for index, op in enumerate(plan.ops):
        op.index = index
        op.weight_format = weights
        _module_bytes(op)
    plan.unmodeled = {}
    return plan


HOST = "host"  # gather attrs["residency"]: the whole table in pinned host memory, read zero-copy by every rank


def build_engram_host_plan(config: Mapping[str, Any], *, batch: int = 1, weights: str | None = None) -> Any:
    """The four Engram ops for every configured layer, each table whole and host-resident.

    One module plan, layers in config order, each `build_engram_plan`'s chain: host-fed windows and HC trunk ->
    hash -> gather -> projection -> gate. Every gather reads rows [0, engram_num_embeddings) of its layer's table
    and is marked `residency: host` (docs/reports/engram-host-resident.md): one pinned host copy serves every rank,
    so no row is remote and no engram_nvshmem_get is needed. `weights` defaults to the config's format (w4a8 when
    it declares the release quantization).
    """
    from dataclasses import replace

    from superinfer.mpk.builders.deepseek_v4_1 import releases_packed

    weights = weights or ("w4a8" if releases_packed(dict(config)) else "bf16")
    layers = NgramHashMapping.from_config(config).layer_ids
    plans = [build_engram_plan(config, layer=layer, batch=batch, weights=weights) for layer in layers]
    ops = []
    for plan in plans:
        for op in plan.ops:
            attrs = {**op.attrs, "residency": HOST} if op.name == "engram_gather" else op.attrs
            ops.append(replace(op, index=len(ops), attrs=attrs))
    return replace(plans[0], ops=ops, engram_layer_ids=layers, unmodeled={})


def build_decoder_engram_ops(config: Mapping[str, Any], *, layer: int, batch: int = 1, weights: str = "bf16") -> list:
    """Decoder layer `layer`'s Engram: `build_engram_plan`'s hash, gather, projection and gate, the gather's table
    whole and host-resident (`residency: host`, as `build_engram_host_plan`), and the gate on the hc trunk itself:
    it reads `hc_trunk` and writes it back. DeepInfer runs it as the layer's hc_post_intervention, after the previous
    sub-layer's post and before this layer's attention pre (decoder_layer.py:111-143, hc.py:240), so the decoder
    places these four ops ahead of the layer's attn hc site. The windows are the plan's engram_ngram output."""
    from dataclasses import replace

    out = []
    for op in build_engram_plan(config, layer=layer, batch=batch, weights=weights).ops:
        if op.name == "engram_gather":
            op = replace(op, attrs={**op.attrs, "residency": HOST})
        elif op.name == "engram_gate":
            op = replace(op, inputs={"hc_trunk": op.inputs["engram_hidden"], "engram_kv": op.inputs["engram_kv"]},
                         outputs={"hc_trunk": op.outputs["engram_output"]})
        out.append(op)
    return out

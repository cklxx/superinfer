"""Execute a V4.1 `GraphPlan` op by op on the CPU with torch: the same plan the device adapter compiles.

One request row runs at a time; a prompt runs token by token, so every position writes its KV row into the slot's
pages before the next attends. Weights are the checkpoint tensors the `ParameterMap` names, fused exactly as
`builders.weights.fuse_weights` fuses them for the device. A BF16 checkpoint tensor stays BF16; a packed one (FP8 32x32
blocks, E2M1 rows, `ParameterMap.packed`) stays packed in memory and is dequantised OPERAND_TILE rows at a time inside
the GEMM (`PackedWeight.rows`), only the selected routed experts. Every linear is a BF16 GEMM, and activations are
rounded to BF16 at each op boundary as the device stores them. Reductions (norms, softmax, routing) run in float32.
The sums a tensor-parallel cut splits across ranks -- o_proj (out_proj) and shared_w2 over their input columns, and
moe_combine over the experts -- accumulate in float64 from the BF16 operands and are rounded once, at the op
boundary; the shared expert's output (`x_shared`) and a rank's partial stream (`x_partial`) stay float64 until then.
Attention multiplies one head at a time (batched over heads) and wv_group one o_group at a time. So every value a
rank computes is the one a single runtime computes for the same heads, groups and experts, and the order in which
ranks sum cannot reach a BF16 bit: 8 ranks reproduce one rank's logits exactly (`CPUGroupRuntime`).

Per op (`_KERNELS` by `op.kernel`, `_GLUE` by `op.name` for the ops the plan emits with kernel=None):

    embedding                 row gather from embed_tokens
    engram_ngram              the step's newest-first window: lut[token at position - r], lut[pad] before 0, from
                              the tokens this runtime has stepped for the slot (lut: `engram_token_table`, or none)
    engram_hash/gather        n-gram windows -> hash IDs -> select owning BF16 or FP8 row-scale rows
    engram_projection/gate    gathered rows -> KV projection -> normalized dot, signed sqrt, sigmoid and residual
    rmsnorm_hopper            x * rsqrt(mean(x^2) + rms_norm_eps) * weight
    linear_swapAB_hopper      x @ W.T; op.repeat > 1 splits input and W into that many groups (the o_groups Wv)
    ..._with_residual_hopper  x @ W.T + residual (the stream `x` as it stands); out_proj and shared_experts.w2 in
                              float64
    silu_mul / moe_silu_mul   silu(gate) * up over [gate | up], clamped by swiglu_limit (Expert.forward, both FFNs)
    router_topk               scoring_func (sigmoid | softmax | sqrtsoftplus), top-k on score + gate.bias for
                              noaux_tc, norm_topk_prob, routed_scaling_factor; v41_moe.route_tokens' encoding
    moe_w13/w2_linear_sm90    per selected expert, x @ W[e].T, the expert read from routing_indices
    moe_combine               x_shared + sum_k topk_weight[k] * expert_out[k], float64, over the experts this
                              runtime holds (all of them, but on a rank of a group)
    swa_kv_store              this position's KV row (the last head_dim columns of q_a_kv): RMSNorm by kv_norm,
                              interleaved RoPE on the last qk_rope_head_dim lanes at the layer's frequencies (`layer_inv_freq`:
                              base at rope_theta on a window layer, YaRN at compress_rope_theta on a compressed one),
                              E4M3 with one UE8M0 scale per 32 lanes, stored dequantized into the slot's pages
    kv_gather                 the last sliding_window rows read back from the pages; on a compressed layer then the
                              row's top-k compressed rows, in top-k order, -1 skipped
    kv_compress               C2: each position's fp32 [score | latent] into the state, a completed block softmax-pooled
                              to bf16; C1: the bf16 projection. RMSNorm by compressor.norm, RoPE at index * ratio,
                              E4M3 with one UE8M0 scale per 32 lanes, stored dequantized by compressed index
    index_k_store             a completed row's index K: RMSNorm by indexer.k_norm, RoPE at index * ratio, FP4 per 32
                              with E8M0 scales (the release reference's), as bytes in the index layout (`_pack_fp4`)
    index_q_prep              RoPE per index head at the position, FP4 the same; head weights * softmax_scale *
                              heads^-0.5
    index_logits              the reference's bf16 scores sum_h relu(q_h . k) * w_h (`_fp4_scores`) over the compressed
                              rows c < (p + 1) / ratio of row p
    index_topk                the index_topk highest, highest first, ties to the lower position, -1 past the valid count
    attend_split              RoPE on q, then one KV head (K = V) over the gathered rows, in attn_kv_tile-row
                              tiles, each with its log-sum-exp
    attend_merge              the tiles merged by log-sum-exp, the per-head attn_sink logit joined in the denominator:
                              out = sum_s e^lse_s o_s / (sum_s e^lse_s + e^sink)
    attn_inverse_rope         the conjugate RoPE at the query position on each head's last qk_rope_head_dim lanes
    hc_expand                 the hyper-connection trunk: hc_mult copies of the embedding, pre mix one-hot on 0
    hc_pre_apply              the sub-layer input: sum_j pre_mix[j] * trunk[j] (the previous site's pre mix)
    hc_prenorm                trunk.flatten @ fn.T * rsqrt(mean(trunk^2) + rms_norm_eps), float32
    hc_split_mixes            sigmoid(m * scale0 + base) + hc_eps; sigmoid(m * scale1 + base) * post_mult; comb
                              logits m * scale2 + base (tile_kernels mhc/pre_split_mixes_cuda.py:54-64)
    hc_sinkhorn               row softmax + eps, then column, then hc_sinkhorn_iters - 1 rounds of row and column
                              normalisation, each + eps (mhc/sinkhorn_cuda.py:33-52)
    hc_post                   trunk[o] = post[o] * x + sum_i comb[i, o] * trunk[i] (mhc/post_cuda.py:53-58)
    argmax_partial/_reduce    the greedy token over the logits
    argmax_pack/_unpack       a rank's candidates as byte lanes in its slot (the index offset to the whole vocab),
                              and back, as v41_argmax_slots_hopper.cuh does
    allreduce                 (a group only) the ranks' `x_partial` summed in rank order, float64
    argmax_allreduce          (a group only) the ranks' packed slots summed: every rank's candidates, exact

An op not in either table, or a plan input no op produces, is refused at construction with the op's name: `UnsupportedOpError`. Nothing here is random and nothing is skipped.

A plan shard (`builders.shard.PlanShard`, one rank of a pipeline) runs its slice of the ops per position: rank 0
starts from the token, a later rank from the tensors `link.receive()` returns (the shard's `receives`), and each rank
hands its `sends` to `link.send`; the last rank's are the logits, which rank 0 receives back and returns. Tensors
cross the link as (dtype, shape, bytes), bit for bit. A rank in the middle returns zero-width rows.

`CPUGroupRuntime` runs the (N, N, N) tensor- and expert-parallel cut (`builders.tp_shard`) in one process: N rank
runtimes, each holding only its slices of the checkpoint (`tp_shard.rank_slice`), step through their rank plans in
lockstep; at each allreduce op the group sums the ranks' partials, rank 0 first, and hands every rank the result.
Its logits row is the ranks' vocab slices side by side (a host gather; the token is the slotted argmax's).
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from superinfer.mpk.builders.bind import BoundRuntime
from superinfer.mpk.builders.deepseek_v4_1 import SPARSE_PAGE_SIZE
from superinfer.mpk.builders.dspark_draft import ACCEPTED, BLOCK_TOKENS
from superinfer.mpk.builders.engram import NgramHashMapping, engram_plan_gaps, gate_trunk
from superinfer.mpk.builders.packed_weight import PackedWeight
from superinfer.mpk.builders.tp_shard import ALLREDUCE_OPS, SLOT_LANES, rank_parameters, rank_slice, rank_tensor, tp_shards
from superinfer.mpk.builders.weights import LOAD_DTYPES, fuse_weights
from superinfer.mpk.builders.v41_attention import V41AttentionShape, attn_kv_tile, dequantize_kv_records, quantize_kv_records
from superinfer.mpk.builders.v41_rope import rope_inv_freq, rope_kind

PAGE_SIZE = SPARSE_PAGE_SIZE
OPERAND_TILE = 256  # rows of a packed matrix dequantised per GEMM call: the only BF16 copy that ever exists


class UnsupportedOpError(RuntimeError):
    """One line naming the plan op the CPU runtime cannot execute and why."""


_Env = dict[str, torch.Tensor]


def _label(op: Any) -> str:
    return f"op {op.name}#{op.index} (layer {'-' if op.layer is None else op.layer})"


# -- RoPE ---------------------------------------------------------------------------------------------------------

def layer_inv_freq(plan: Any, layer: int | None) -> torch.Tensor:
    """Per-pair rotation frequencies of `layer`, float64: the plan's theta and variant for it (`builders.v41_rope`,
    the tables the device reads too): base RoPE at rope_theta on a window-only layer, YaRN at compress_rope_theta on
    a compressed one. ValueError naming the layer when the plan carries no theta for it."""
    why, kind = rope_kind(plan, layer)
    if why:
        raise ValueError(why)
    return rope_inv_freq(torch, plan.derived, kind, torch.float64)


def _rotate(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor, *, conjugate: bool = False) -> torch.Tensor:
    """Interleaved RoPE on the last 2 * len(inv_freq) lanes of x [..., rows, lanes]; positions [rows]: pair i is lanes
    (2i, 2i + 1), a' = a cos - b sin, b' = a sin + b cos. V4.1 rotates interleaved pairs: DeepInfer
    (hugging_face/config.py:36 rope_interleaved True -> v4_modules/utils.py:45 is_neox_style=False) and the device
    (wire.V41_ROPE_INTERLEAVED, v41_kv_common_hopper.cuh v41_rope_inplace) alike. cos/sin are the device's tables:
    float64 angles rounded to float32 (weights.rope_tables)."""
    rope = 2 * inv_freq.numel()
    angle = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    cos, sin = angle.cos().float(), angle.sin().float()
    if conjugate:
        sin = -sin
    keep, rot = x[..., :-rope], x[..., -rope:].float()
    a, b = rot[..., 0::2], rot[..., 1::2]
    pairs = torch.stack([a * cos - b * sin, b * cos + a * sin], dim=-1).flatten(-2)
    return torch.cat([keep.float(), pairs], dim=-1)


# -- the runtime ----------------------------------------------------------------------------------------------------

class CPURuntime(BoundRuntime):
    """The plan on the CPU. GraphPlan + ParameterMap + the checkpoint's text config; refuses what it cannot run."""

    name = "cpu"
    device = "cpu"

    def __init__(self, plan: Any, *, config: Mapping[str, Any] | None = None, shard: Any = None, link: Any = None,
                 tp: Any = None, **kw: Any) -> None:
        super().__init__(plan, **kw)
        self.shard = shard
        self.link = link
        self.tp = tp  # a tp_shard.TPShard when this runtime is one rank of a CPUGroupRuntime
        if getattr(plan, "engram_layer_ids", ()) and "engram_layer_ids" not in plan.unmodeled:
            gaps = engram_plan_gaps(plan)
            if gaps:
                raise UnsupportedOpError("CPU runtime: Engram refused: " + "; ".join(gaps))
        if shard is not None and shard.ranks > 1 and link is None:
            raise RuntimeError(f"CPU runtime: rank {shard.rank} of {shard.ranks} has no link to its neighbours")
        refused = unsupported_ops(plan, receives=shard.receives if shard is not None else (), group=tp is not None)
        if refused:
            op, why = refused[0]
            raise UnsupportedOpError(f"CPU runtime: {_label(op)} cannot execute: {why} "
                                     f"({len(refused)} of {len(plan.ops)} plan ops refused)")
        if self.weights is None:
            raise RuntimeError("CPU runtime: no parameter map; executing the plan needs map_parameters(index, plan)")
        if config is None:
            raise RuntimeError("CPU runtime: no checkpoint config; norms, RoPE and routing read it")
        self.cfg = dict(config.get("text_config", config))
        self._engram_mapping = (NgramHashMapping.from_config(self.cfg)
                                if any(op.name == "engram_hash" for op in plan.ops) else None)
        experts = plan.derived["n_routed_experts"][0]
        self.experts = tp.experts if tp is not None else (0, experts)  # [lo, hi) of the routed experts held
        self.vocab_lo = tp.vocab[0] if tp is not None else 0  # the whole-vocab id of this runtime's logit 0
        self._inv_freqs = {layer: layer_inv_freq(plan, layer)
                           for layer in {op.layer for op in plan.ops if op.name in _ROPE_OPS}}
        self._dtype = torch.bfloat16
        self.tensors: dict[str, torch.Tensor] = {}  # checkpoint name -> host tensor, until the first step fuses them
        self._w: dict[tuple[int, str], torch.Tensor] | None = None
        # KV pages: one pool per layer, one page table per slot shared by every layer
        pages = self.max_batch_size * math.ceil(self.max_model_len / PAGE_SIZE)
        head_dim = self.cfg["head_dim"]
        layers = sorted({op.layer for op in plan.ops if op.layer is not None})
        self._pools = {layer: torch.zeros(pages, PAGE_SIZE, head_dim, dtype=self._dtype) for layer in layers}
        self._free_pages = list(range(pages))
        self._pages: dict[int, list[int]] = {}
        self._cached: dict[int, int] = {}  # slot -> positions whose KV rows are in its pages
        # compressed-layer stores, (layer, slot) -> position-keyed rows: C2 compressor state by token position,
        # compressed KV rows (dequantized records) and index K (decoded codes times scale) by compressed position.
        # Keyed by position, so a rejected row is simply rewritten by the next pass before any committed row reads it.
        self._c_state: dict[tuple[int, int], dict[int, torch.Tensor]] = {}
        self._c_rows: dict[tuple[int, int], dict[int, torch.Tensor]] = {}
        self._index_k: dict[tuple[int, int], dict[int, torch.Tensor]] = {}
        self._attn_shape = None
        self._history: dict[int, list[int]] = {}
        self._ngram: dict[int, list[int]] = {}  # slot -> the token engram_ngram saw at each position
        self.engram_token_table: torch.Tensor | None = None  # the tokenizer's compression lut, int [vocab_size]
        self._decoding: list[int] | None = None
        self.collective_count = 0
        self.observations: dict[int, dict[str, Any]] | None = None
        self.feature_layers: tuple[int, ...] = ()
        self._marked_features = False

    def observe(self, feature_layers: Sequence[int] = ()) -> None:
        """Capture actual router choices and attention inputs, keyed by token position."""
        self.observations = {}
        self.feature_layers = tuple(feature_layers)
        # a plan with its DSpark feature producers marked (dspark_heads.mark_features) records their outputs; else
        # the input of each feature layer's attn_norm (the same tensor)
        self._marked_features = any(str(op.attrs.get("dspark_output", "")).startswith("dspark_feature_")
                                    for op in self.plan.ops)

    def truncate(self, slot: int, length: int) -> None:
        """Rollback logical KV visibility; retain owned pages for overwrite or request completion."""
        if not 0 <= length <= len(self._history[slot]):
            raise ValueError("CPU runtime: invalid rollback length")
        del self._history[slot][length:]
        self._positions[slot] = length
        self._cached[slot] = min(self._cached.get(slot, 0), length)
        if self.observations is not None:
            for position in list(self.observations):
                if position >= length:
                    del self.observations[position]

    def load_weight(self, name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
        if self.weights.skips(name):  # no op of this plan (or plan shard) reads it: its bytes are never copied
            return
        if name in self.weights.scale_of:
            self._upload(name, dtype, tuple(shape), data)
            return
        super().load_weight(name, dtype, shape, data)

    def _upload(self, name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
        self.tensors[name] = torch.frombuffer(bytearray(data), dtype=getattr(torch, LOAD_DTYPES[dtype])).reshape(shape)

    def resident_weight_bytes(self) -> int:
        """Bytes of weights this runtime holds after fusion (packed codes and scales at their stored width)."""
        if self._w is None:
            self._w = fuse_weights(self.plan, self.weights, self.tensors)
        return sum(w.nbytes if isinstance(w, PackedWeight) else w.numel() * w.element_size() for w in self._w.values())

    def expert_linear(self, op: Any, expert: int, x: torch.Tensor, wide: bool = False) -> torch.Tensor:
        """x [K] through routed expert `expert` of `op`: a packed expert is dequantised alone, tile by tile. `wide`:
        the GEMM in float64, for a weight whose columns a tensor-parallel cut splits (`_WIDE_WEIGHTS`)."""
        w = self.weight(op)
        if isinstance(w, PackedWeight):
            return _packed_linear(x[None], w, expert, wide=wide)[0]
        if wide:
            return torch.nn.functional.linear(x.double(), w[expert].double())
        return torch.nn.functional.linear(x.to(w.dtype), w[expert]).float()

    # -- slots, history, pages --------------------------------------------------------------------------------------
    def prefill(self, slot: int, input_ids: Sequence[int]) -> Any:
        self._history[slot] = [int(t) for t in input_ids]
        self._decoding = [slot]
        try:
            return super().prefill(slot, input_ids)
        finally:
            self._decoding = None

    def decode(self, slots: Sequence[int], token_ids: Sequence[int], positions: Sequence[int]) -> Any:
        for slot, token, position in zip(slots, token_ids, positions, strict=True):
            history = self._history.setdefault(slot, [])
            if len(history) != int(position):
                raise RuntimeError(f"CPU runtime: slot {slot} decodes position {position} after {len(history)} tokens")
            history.append(int(token))
        self._decoding = list(slots)
        try:
            return super().decode(slots, token_ids, positions)
        finally:
            self._decoding = None

    def verify(self, slot: int, token_ids: Sequence[int], start: int) -> torch.Tensor:
        """The R-row pass (docs/reports/dspark-multirow.md): `token_ids` at positions start .. start + R - 1 through
        every op once, [R, vocab] float32 logits. Every row's KV is stored before any row gathers that layer; row t
        attends causally to the window ending at its own position. Rejected rows are dropped with `truncate`, and
        the next pass rewrites their positions before any later row reads them."""
        history = self._history.get(slot)
        if history is None or len(history) != start or self._cached.get(slot, 0) != start:
            raise RuntimeError(f"CPU runtime: slot {slot} verifies from position {start} after "
                               f"{0 if history is None else len(history)} tokens")
        if self.shard is not None and self.shard.ranks > 1:
            raise RuntimeError("CPU runtime: the R-row pass runs on one runtime or a tensor-parallel group")
        history.extend(int(t) for t in token_ids)
        self._decoding = [slot]
        try:
            self._prepare()
            for t in history:
                if not 0 <= t < self.vocab:
                    raise ValueError(f"CPU runtime: token id {t} is outside the plan's vocab of {self.vocab}")
            with torch.inference_mode():
                rows = self._step_rows(slot, [int(t) for t in token_ids], start + len(token_ids) - 1)
        finally:
            self._decoding = None
        self._cached[slot] = self._positions[slot] = start + len(token_ids)
        self._steps += 1
        return rows

    def _prepare(self) -> None:
        if self._w is None:
            self._w = fuse_weights(self.plan, self.weights, self.tensors)

    def free(self, slot: int) -> None:
        self._history.pop(slot, None)
        self._ngram.pop(slot, None)
        self._cached.pop(slot, None)
        for store in (self._c_state, self._c_rows, self._index_k):
            for key in [k for k in store if k[1] == slot]:
                del store[key]
        self._free_pages += self._pages.pop(slot, [])
        super().free(slot)

    def close(self) -> None:
        for slot in list(self._history):
            self.free(slot)
        super().close()

    def _page_slot(self, slot: int, position: int) -> tuple[int, int]:
        table = self._pages.setdefault(slot, [])
        while len(table) <= position // PAGE_SIZE:
            if not self._free_pages:
                raise RuntimeError(f"CPU runtime: no free KV page for slot {slot} position {position}")
            table.append(self._free_pages.pop(0))
        return table[position // PAGE_SIZE], position % PAGE_SIZE

    # -- execution ----------------------------------------------------------------------------------------------------
    def _logits(self, tokens: Sequence[int], positions: Sequence[int]) -> torch.Tensor:
        if self._w is None:
            self._w = fuse_weights(self.plan, self.weights, self.tensors)
        slots = self._decoding or [0]
        for slot in slots:
            outside = [t for t in self._history[slot] if not 0 <= t < self.vocab]
            if outside:
                raise ValueError(f"CPU runtime: token id {outside[0]} is outside the plan's vocab of {self.vocab}")
        middle = self.shard is not None and 0 < self.shard.rank < self.shard.ranks - 1
        rows = torch.empty((len(tokens), 0 if middle else self.vocab), dtype=torch.float32)
        with torch.inference_mode():
            for i, (slot, position) in enumerate(zip(slots, positions, strict=True)):
                history = self._history[slot]
                # every position not yet in the slot's pages runs, in order: the whole prompt on prefill
                for p in range(self._cached.get(slot, 0), int(position) + 1):
                    rows[i] = self._step(slot, history[p], p)
                    self._cached[slot] = p + 1
        return rows

    def _step(self, slot: int, token: int, position: int) -> torch.Tensor:
        """One token through every op of the plan (or of this rank's shard); the float32 logits row."""
        return self._step_rows(slot, [token], position)[0]

    def _step_rows(self, slot: int, tokens: Sequence[int], position: int) -> torch.Tensor:
        """R tokens, the last at `position`, through every op once; [R, vocab] float32 logits."""
        shard = self.shard
        if shard is None or shard.rank == 0:
            env: _Env = {"tokens": torch.tensor([[t] for t in tokens], dtype=torch.int64)}
        else:
            env = _unpack(self.link.receive())
        for op in self.plan.ops:
            self._apply(op, env, slot, position)
        if shard is not None and shard.ranks > 1:
            self.link.send(_pack({name: env[name] for name in shard.sends}))
            if shard.rank == 0:
                env = _unpack(self.link.receive())  # the last rank's logits
            elif shard.rank < shard.ranks - 1:
                return torch.empty(len(tokens), 0)
        return env["logits"].float()

    def _apply(self, op: Any, env: _Env, slot: int, position: int) -> None:
        """Run one plan op on `env`, its outputs stored at the width the device stores them."""
        rows = _rows(env)
        observe = self.observations is not None and op.layer in self.feature_layers
        if observe and not self._marked_features and op.name == "attn_norm":
            self._observe_features(op.layer, env["x"], position, rows)
        fn = _KERNELS[op.kernel] if op.kernel is not None else _GLUE[op.name]
        for key, value in fn(self, op, env, slot, position).items():
            env[key] = _stored(key, value)
        if observe and self._marked_features and str(op.attrs.get("dspark_output", "")).startswith("dspark_feature_"):
            self._observe_features(op.layer, env["x"], position, rows)
        if self.observations is not None and op.name == "router_topk":
            selected = _selected_experts(env, self.cfg["num_experts_per_tok"])
            for t, p in enumerate(_positions(position, rows)):
                self.observations.setdefault(p, {}).setdefault("expert_ids", {})[str(op.layer)] = selected[t].tolist()

    def _observe_features(self, layer: int, x: torch.Tensor, position: int, rows: int) -> None:
        for t, p in enumerate(_positions(position, rows)):
            self.observations.setdefault(p, {}).setdefault("features", {})[layer] = x[t:t + 1].clone()

    def execute(self, inputs: Mapping[str, torch.Tensor], *, slot: int = 0, position: int = 0) -> _Env:
        """Execute a module plan on supplied CPU tensors through the normal op dispatch.

        Module inputs (including compressed n-gram windows and an hc_mult trunk) are
        explicit. This does not claim to construct the decoder's missing HC stream.
        """
        if any(value.device.type != "cpu" for value in inputs.values()):
            raise ValueError("CPU runtime execute needs CPU input tensors")
        if self._w is None:
            self._w = fuse_weights(self.plan, self.weights, self.tensors)
        env = dict(inputs)
        with torch.inference_mode():
            for op in self.plan.ops:
                self._apply(op, env, slot, position)
        return env

    def weight(self, op: Any, key: str | None = None) -> torch.Tensor:
        return self._w[(op.index, key if key is not None else next(iter(op.weights)))]

    def shape(self) -> Any:
        """V41AttentionShape of the checkpoint config: compress ratios, KV/index sources, index_topk."""
        if self._attn_shape is None:
            self._attn_shape = V41AttentionShape.from_config(self.cfg)
        return self._attn_shape


class CPUGroupRuntime(CPURuntime):
    """The (world, world, world) cut of `plan` in one process: `world` rank runtimes in lockstep (module docstring).

    This runtime keeps the request bookkeeping (slots, history, positions) for the whole plan and holds no weights
    itself; `ranks[r]` is a CPURuntime of rank r's plan that holds only rank r's slices of the checkpoint, its own KV
    pages, and runs every op but the allreduces, which the group runs across them."""

    name = "cpu"
    rank_class: type[CPURuntime] = CPURuntime  # each rank's runtime

    def __init__(self, plan: Any, *, world: int, config: Mapping[str, Any] | None = None, **kw: Any) -> None:
        super().__init__(plan, config=config, **kw)
        self.world = world
        self.shards = tp_shards(plan, world, config=config)
        self.ranks = [self.rank_class(shard.plan, config=config, tp=shard, max_batch_size=self.max_batch_size,
                                 max_model_len=self.max_model_len,
                                 weights=rank_parameters(self.weights, plan, shard))
                      for shard in self.shards]
        self._n_experts = plan.derived["n_routed_experts"][0]
        self._w = {}  # the group fuses nothing: each rank fuses its own slices
        self.last_tokens: list[int] = []  # the slotted argmax's token of every step, in order

    def _upload(self, name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
        for rank in self.ranks:
            if name not in rank.weights.entries and name not in rank.weights.scale_of:
                continue  # a routed expert another rank holds
            rank.tensors[name] = rank_tensor(name, dtype, shape, data, rank.tp.rank, self.world, self._n_experts)

    def resident_weight_bytes(self) -> int:
        return sum(rank.resident_weight_bytes() for rank in self.ranks)

    def _logits(self, tokens: Sequence[int], positions: Sequence[int]) -> torch.Tensor:
        for rank in self.ranks:
            if rank._w is None:
                rank._w = fuse_weights(rank.plan, rank.weights, rank.tensors)
        return super()._logits(tokens, positions)

    def _prepare(self) -> None:
        for rank in self.ranks:
            rank._prepare()

    def _step_rows(self, slot: int, tokens: Sequence[int], position: int) -> torch.Tensor:
        envs: list[_Env] = [{"tokens": torch.tensor([[t] for t in tokens], dtype=torch.int64)} for _ in self.ranks]
        for ops in zip(*(rank.plan.ops for rank in self.ranks), strict=True):
            name = ops[0].name
            if name == "allreduce":  # rank 0's partial first, then each rank's in order, float64
                self.collective_count += 1
                total = envs[0]["x_partial"].double()
                for env in envs[1:]:
                    total = total + env["x_partial"].double()
                for env in envs:
                    env["x"] = _stored("x", total)
            elif name == "argmax_allreduce":  # rank r's byte lanes are in slot r, +0 elsewhere: the sum is exact
                self.collective_count += 1
                total = envs[0]["argmax_slots"].float()
                for env in envs[1:]:
                    total = total + env["argmax_slots"].float()
                for env in envs:
                    env["argmax_slots"] = _stored("argmax_slots", total)
            else:
                for rank, op, env in zip(self.ranks, ops, envs):
                    rank._apply(op, env, slot, position)
        self.last_tokens += [int(t) for t in envs[0]["token"][:, 0]]
        return torch.cat([env["logits"].float() for env in envs], dim=-1)  # the vocab slices, rank order

    def observe(self, feature_layers: Sequence[int] = ()) -> None:
        self.ranks[0].observe(feature_layers)
        self.observations = self.ranks[0].observations
        self.feature_layers = tuple(feature_layers)

    def truncate(self, slot: int, length: int) -> None:
        # Group request history lives on the group; rank page tables retain capacity.
        super().truncate(slot, length)

    def free(self, slot: int) -> None:
        for rank in self.ranks:
            rank.free(slot)
        super().free(slot)

    def metrics(self) -> dict[str, Any]:
        return super().metrics() | {"world": self.world, "rank_plan_ops": len(self.ranks[0].plan.ops)}


def _pack(env: _Env) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Tensors as (dtype, shape, raw bytes): what crosses a rank link, with no torch sharing behind it."""
    out = {}
    for name, value in env.items():
        value = value.contiguous()
        raw = value.view(torch.int16) if value.dtype == torch.bfloat16 else value
        out[name] = (str(value.dtype).removeprefix("torch."), tuple(value.shape), raw.numpy().tobytes())
    return out


def _unpack(packed: Mapping[str, tuple[str, tuple[int, ...], bytes]]) -> _Env:
    env = {}
    for name, (dtype, shape, raw) in packed.items():
        kind = getattr(torch, dtype)
        carrier = torch.int16 if kind == torch.bfloat16 else kind
        env[name] = torch.frombuffer(bytearray(raw), dtype=carrier).view(kind).reshape(shape)
    return env


# -- op implementations: fn(runtime, op, env, slot, position) -> outputs --------------------------------------------

_Fn = Callable[[CPURuntime, Any, _Env, int, int], _Env]
# kept in float32, as the device keeps them; partial_value is the logits' (the device's are bf16, and so its value)
_FP32 = {"partial", "partial_lse", "topk_weight", "logits", "partial_value", "hc_mixes", "hc_pre_mix", "hc_post_mix",
         "hc_comb", "kv_proj", "weights", "out"}
_FP64 = {"x_shared", "x_partial", "expert_out"}  # sums a rank cut splits: float64 until the op that completes them


def _stored(key: str, value: torch.Tensor) -> torch.Tensor:
    if not value.is_floating_point() or key in _FP32:
        return value
    return value if key in _FP64 else value.to(torch.bfloat16)


def _input(env: _Env, key: str) -> torch.Tensor:
    """The latest output named `key`, or the slice the plan derives it from (the plan's derived inputs)."""
    if key in env:
        return env[key]
    if key == "residual":
        return env["x"]
    raise KeyError(key)


def _out(op: Any) -> str:
    return next(iter(op.outputs))


def _rows(env: _Env) -> int:
    """R: the rows of this pass, from the token column, the runtime's or the DSpark draft block's (a module plan
    without tokens runs one row)."""
    tokens = env.get("tokens", env.get(BLOCK_TOKENS))
    return 1 if tokens is None else tokens.shape[0]


def _positions(position: int, rows: int) -> range:
    """Row t of an R-row pass sits at position - R + 1 + t: `position` is the last row's."""
    return range(position - rows + 1, position + 1)


def _embedding(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    (src,) = op.inputs  # the runtime's tokens, or the DSpark draft block's token rows
    return {_out(op): rt.weight(op)[env[src][:, 0]]}


def _dspark_scatter(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    # the draft block's golden token into slot `slot` of its token rows (builders/dspark_draft.py)
    (src,), (dst,) = op.inputs, op.outputs
    out = env[dst].clone()
    out.view(-1)[op.attrs["slot"]] = env[src].view(-1)[0]
    return {dst: out}


def _engram_ngram(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    # R rows: row t is at position - R + 1 + t (the device's pos = kv_len - num_tokens + t, `position` the last row)
    tokens = [int(t) for t in env["tokens"][:, 0]]
    first = position - len(tokens) + 1
    seen = rt._ngram.setdefault(slot, [])
    if first < 0 or len(seen) < first:
        raise UnsupportedOpError(f"CPU runtime: {_label(op)} rows at {first}..{position} after {len(seen)} tokens")
    del seen[first:]  # a rewound slot steps its positions again
    seen += tokens
    rows = [[seen[p - r] if p >= r else op.attrs["pad_token_id"] for r in range(op.attrs["order"])]
            for p in range(first, position + 1)]
    if op.attrs["compressed_vocab"]:
        if rt.engram_token_table is None:
            raise UnsupportedOpError(f"CPU runtime: {_label(op)} needs the tokenizer's compression table "
                                     f"(engram_compressed_vocab_size {op.attrs['compressed_vocab']}): set "
                                     "engram_token_table")
        rows = [[int(rt.engram_token_table[t]) for t in row] for row in rows]
    return {_out(op): torch.tensor(rows, dtype=torch.int64)}


def _engram_hash(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    mapping = rt._engram_mapping
    ids = mapping.hash_ids(env["ngram_token_ids"].numpy(), image_token_mask=env.get("image_token_mask"))
    return {_out(op): torch.from_numpy(ids[mapping.layer_ids.index(op.layer)])}


def _engram_gather(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    if env["engram_hash_ids"].dtype not in (torch.int32, torch.int64):
        raise UnsupportedOpError(f"CPU runtime: {_label(op)} needs integer row IDs")
    ids, weight = env["engram_hash_ids"].to(torch.int64), rt.weight(op)
    lo, hi = int(op.attrs["row_start"]), int(op.attrs["row_end"])
    if weight.shape[0] != hi - lo or (not isinstance(weight, PackedWeight) and weight.dtype != torch.bfloat16):
        raise UnsupportedOpError(f"CPU runtime: {_label(op)} needs a BF16 or packed FP8 row block [{lo}, {hi})")
    outside = (ids != -1) & ((ids < lo) | (ids >= hi))
    if outside.any():
        row = int(ids[outside][0])
        raise UnsupportedOpError(f"CPU runtime: {_label(op)} row {row} is outside local block [{lo}, {hi}); "
                                 "remote Engram gathering needs engram_nvshmem_get (NVSHMEM)")
    local = torch.where(ids == -1, 0, ids - lo)
    rows = (weight.gather_rows(local.reshape(-1)) if isinstance(weight, PackedWeight)
            else torch.index_select(weight, 0, local.reshape(-1)))
    rows = rows.reshape(*ids.shape, weight.shape[-1])
    return {_out(op): rows.masked_fill((ids == -1)[..., None], 0)}


def _engram_projection(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    rows = env["engram_rows"].flatten(1)
    weight = rt.weight(op)
    kv = _packed_linear(rows, weight) if isinstance(weight, PackedWeight) else torch.nn.functional.linear(rows, weight)
    return {_out(op): kv.reshape(op.outputs[_out(op)])}


def engram_gate(hidden: torch.Tensor, kv: torch.Tensor, weight_hidden: torch.Tensor, weight_embed: torch.Tensor, *,
                eps: float, clamp_value: float = 1e-6, image_token_mask: torch.Tensor | None = None) -> torch.Tensor:
    """TileKernels 2.1.0 engram_gate_ref, float32 reductions and a BF16 output.

    k has one vector per HC stream; the final kv vector is v, shared across streams.
    Norms are unweighted; learned q/k weights enter only the dot product. The
    signed square root precedes sigmoid, with sign(0)=0 (therefore gate(0)=1/2).
    """
    if hidden.ndim != 3:
        raise ValueError("Engram hidden must be [tokens,hc_mult,hidden]")
    tokens, hc, width = hidden.shape
    if kv.shape != (tokens, hc + 1, width) or weight_hidden.shape != (hc, width) or weight_embed.shape != (hc, width):
        raise ValueError("Engram kv and learned weights must match the HC trunk")
    if eps <= 0 or clamp_value <= 0:
        raise ValueError("Engram eps and clamp_value must be positive")
    x, k, v = hidden.float(), kv[:, :hc].float(), kv[:, hc].float()
    rstd_x = torch.rsqrt(x.square().mean(-1) + eps)
    rstd_k = torch.rsqrt(k.square().mean(-1) + eps)
    raw_dot = ((x * weight_hidden.float()) * (k * weight_embed.float())).sum(-1)
    dot = raw_dot * rstd_x * rstd_k * width**-0.5
    score = (dot.abs().clamp_min(clamp_value).sqrt() * dot.sign()).sigmoid()
    output = (x + score[..., None] * v[:, None]).bfloat16()
    if image_token_mask is not None:
        output = torch.where(image_token_mask[:, None, None], hidden, output)
    return output


def _engram_gate(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    trunk, _ = gate_trunk(op)  # the module's engram_hidden, or the decoder's hc_trunk
    return {_out(op): engram_gate(env[trunk], env["engram_kv"], rt.weight(op, "engram.q_weight"),
                                 rt.weight(op, "engram.k_weight"), eps=op.attrs["eps"],
                                 clamp_value=op.attrs["clamp_value"], image_token_mask=env.get("image_token_mask"))}


def _rmsnorm(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    (key,) = op.inputs
    x = _q_a(rt, env) if key == "q_a" else _input(env, key)
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + float(rt.cfg["rms_norm_eps"]))
    return {_out(op): y * rt.weight(op).float()}


def _q_a(rt: CPURuntime, env: _Env) -> torch.Tensor:
    return env["q_a_kv"][:, : rt.cfg["q_lora_rank"]]


# The release reference's linear() quantizes the activation before every FP8/FP4 GEMM (act_quant: E4M3 per 32
# along K, UE8M0 scale; model.py:181-205); MPK's linears keep bf16 activations. SI_CPU_ACT_QUANT=1 does it here, an
# experiment for the fidelity gap against the reference, not what the device computes.
ACT_QUANT = os.environ.get("SI_CPU_ACT_QUANT") == "1"


def _act_quant(x: torch.Tensor) -> torch.Tensor:
    """x [..., K] -> bf16 values of act_quant(x, 32, "ue8m0") dequantized (kernel.py:41, inplace=True): amax clamped to
    1e-4, s = 2^ceil(log2(amax * fp32(1/448))), bf16(fp32(e4m3(clamp(x / s, +-448))) * s)."""
    blocks = x.to(torch.bfloat16).float().reshape(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    sf = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    sf = ((sf.view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    y = (blocks / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sf
    return y.reshape(x.shape).to(torch.bfloat16)


def _packed_linear(x: torch.Tensor, w: PackedWeight, expert: int | None = None, start: int = 0,
                   stop: int | None = None, *, wide: bool = False) -> torch.Tensor:
    """x [R, K] @ rows [start, stop) of a packed matrix .T, dequantising OPERAND_TILE rows per GEMM call; `wide`:
    the GEMM in float64 (`_WIDE_WEIGHTS`)."""
    stop = w.shape[-2] if stop is None else stop
    xb = _act_quant(x) if ACT_QUANT else x.to(torch.bfloat16)
    if wide:
        return torch.cat([torch.nn.functional.linear(xb.double(), w.rows(a, min(a + OPERAND_TILE, stop), expert).double())
                          for a in range(start, stop, OPERAND_TILE)], dim=-1)
    return torch.cat([torch.nn.functional.linear(xb, w.rows(a, min(a + OPERAND_TILE, stop), expert)).float()
                      for a in range(start, stop, OPERAND_TILE)], dim=-1)


# Weights whose input columns a tensor-parallel cut splits: their GEMM accumulates in float64 (`_matmul`).
_WIDE_WEIGHTS = {"out_proj", "shared_experts.w2", "experts.w2", "compressor.wgate|compressor.wkv"}


def _matmul(rt: CPURuntime, op: Any, x: torch.Tensor) -> torch.Tensor:
    """x @ W.T: float32 from a BF16 GEMM, float64 (exact BF16 products, float64 sums) for `_WIDE_WEIGHTS`. op.repeat
    groups multiply one at a time, so a rank holding some of the groups computes them as a single runtime does. Rows of
    an R-row pass multiply one at a time too: a row's sums never depend on the rows beside it (the device's acc[BATCH])."""
    if x.shape[0] > 1:
        return torch.cat([_matmul(rt, op, x[t:t + 1]) for t in range(x.shape[0])])
    key = next(iter(op.weights))
    w = rt.weight(op)
    wide = key in _WIDE_WEIGHTS
    if isinstance(w, PackedWeight):
        rows = w.shape[-2] // op.repeat
        groups = x.reshape(x.shape[0], op.repeat, -1)
        return torch.cat([_packed_linear(groups[:, g], w, None, g * rows, (g + 1) * rows, wide=wide)
                          for g in range(op.repeat)], dim=-1)
    if wide:
        return torch.nn.functional.linear(x.to(w.dtype).double(), w.double())
    groups = op.repeat
    xg = x.reshape(x.shape[0], groups, -1).to(w.dtype)
    wg = w.reshape(groups, -1, w.shape[-1])
    return torch.cat([torch.nn.functional.linear(xg[:, g], wg[g]) for g in range(groups)], dim=-1).float()


def _linear(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    (key,) = op.inputs
    return {_out(op): _matmul(rt, op, _input(env, key))}


def _linear_residual(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    key = next(k for k in op.inputs if k != "residual")
    y = _matmul(rt, op, _input(env, key))
    return {_out(op): y + _input(env, "residual").to(y.dtype)}


def _silu_mul(x: torch.Tensor, limit: float | None) -> torch.Tensor:
    gate, up = x.float().chunk(2, dim=-1)
    if limit:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return torch.nn.functional.silu(gate) * up


def _shared_act(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    (key,) = op.inputs  # the shared expert clamps as the routed ones (Expert(..., swiglu_limit), model.py:883)
    return {_out(op): _silu_mul(_input(env, key), rt.cfg.get("swiglu_limit"))}


def _experts_act(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    (key,) = op.inputs
    return {_out(op): _silu_mul(_input(env, key), rt.cfg.get("swiglu_limit"))}


def _router_topk(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    cfg = rt.cfg
    logits = env["router_logits"].float()
    scoring = cfg["scoring_func"]
    if scoring == "sigmoid":
        scores = logits.sigmoid()
    elif scoring == "softmax":
        scores = logits.softmax(-1)
    else:  # sqrtsoftplus
        scores = torch.nn.functional.softplus(logits).sqrt()
    choice = scores + rt.weight(op, "gate.bias").float() if cfg.get("topk_method") == "noaux_tc" else scores
    k, experts = cfg["num_experts_per_tok"], logits.shape[-1]
    # stable descending sort: ties go to the lower expert id, as v41_moe.route_tokens does
    indices = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :k]
    weights = scores.gather(-1, indices)
    if cfg.get("norm_topk_prob"):
        sums = weights.sum(-1, keepdim=True)
        weights = torch.where(sums != 0, weights / sums, torch.zeros_like(weights))
    weights = weights * float(cfg.get("routed_scaling_factor", 1.0))
    rows = logits.shape[0]
    routing = torch.zeros((experts, rows), dtype=torch.int32)
    routing[indices, torch.arange(rows)[:, None]] = torch.arange(1, k + 1, dtype=torch.int32)
    active = torch.unique(indices)  # sorted
    mask = torch.zeros(experts + 1, dtype=torch.int32)
    mask[: active.numel()] = active.to(torch.int32)
    mask[-1] = active.numel()
    return {"topk_weight": weights, "routing_indices": routing, "moe_mask": mask}


def _selected_experts(env: _Env, k: int) -> torch.Tensor:
    """[rows, k] expert ids from routing_indices (expert e, row r holds the 1-based slot it fills, 0 when unused),
    restricted to the active experts moe_mask lists."""
    routing, mask = env["routing_indices"], env["moe_mask"]
    active = mask[: int(mask[-1])].long()
    rows = routing.shape[1]
    experts = torch.full((rows, k), -1, dtype=torch.int64)
    for e in active.tolist():
        for r in range(rows):
            j = int(routing[e, r])
            if j:
                experts[r, j - 1] = e
    if (experts < 0).any():
        raise RuntimeError("CPU runtime: routing_indices leave a top-k slot without an expert")
    return experts


def _experts_linear(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    """Each selected expert this runtime holds (`rt.experts`); a slot whose expert another rank holds stays zero.

    experts.w2 is one of the reductions a tensor-parallel cut splits (its columns, like out_proj and the shared
    expert's w2), so its partial accumulates in float64 and stays there (`_FP64`): rounding it to bf16 per rank would
    make the allreduce's sum depend on how many ranks the columns were cut into."""
    key = next(k for k in op.inputs if k not in ("routing_indices", "moe_mask"))
    x = _input(env, key)
    k = rt.cfg["num_experts_per_tok"]
    experts = _selected_experts(env, k)
    lo, hi = rt.experts
    wide = next(iter(op.weights)) in _WIDE_WEIGHTS
    rows = x.shape[0]
    out = torch.zeros((rows, k, op.weights[next(iter(op.weights))][1]), dtype=torch.float64 if wide else torch.float32)
    for r in range(rows):
        for j in range(k):
            e = int(experts[r, j])
            if lo <= e < hi:
                y = rt.expert_linear(op, e - lo, x[r] if x.dim() == 2 else x[r, j], wide=wide)
                out[r, j] = y
    return {_out(op): out}


def _moe_combine(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    """x_shared + sum over the top-k slots whose expert this runtime holds, in slot order, float64."""
    experts = _selected_experts(env, rt.cfg["num_experts_per_tok"])
    lo, hi = rt.experts
    out, weight = env["expert_out"].double(), env["topk_weight"].double()
    combined = env["x_shared"].double().clone()
    for r in range(combined.shape[0]):
        for j in range(experts.shape[1]):
            if lo <= int(experts[r, j]) < hi:
                combined[r] += weight[r, j] * out[r, j]
    return {_out(op): combined}


def _swa_kv_store(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    cfg = rt.cfg
    # this position's KV row: the last head_dim columns of q_a_kv (Wkv fused after Wq.A, or Wkv alone in the DSpark
    # front's draft-window store)
    kv = env["q_a_kv"][:, -cfg["head_dim"] :].float()
    kv = kv * torch.rsqrt(kv.pow(2).mean(-1, keepdim=True) + float(cfg["rms_norm_eps"])) * rt.weight(op).float()
    positions = _positions(position, kv.shape[0])  # every row stored before any row of this layer gathers
    # the DSpark draft-window store (dspark_draft.window_store_ops): the verify pass's accepted rows only
    count = int(env[ACCEPTED].reshape(-1)[0]) if ACCEPTED in op.inputs else kv.shape[0]
    for t, p in enumerate(positions[:count]):
        row = _rotate(kv[t:t + 1], torch.tensor([p]), rt._inv_freqs[op.layer])
        # the E4M3/UE8M0-32 record the device stores, read back as the split reads it (exact in BF16)
        record = dequantize_kv_records(quantize_kv_records(row[0].numpy()), cfg["head_dim"])
        page, offset = rt._page_slot(slot, p)
        rt._pools[op.layer][page, offset] = torch.from_numpy(record).to(rt._dtype)
    return {}


def _kv_gather(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    # the rows this query sees: the last sliding_window positions, read back through the slot's page table
    # row t of an R-row pass: the window ending at its own position (the causal mask inside the block); a block
    # gather (the DSpark draft pass, attrs["block"]): every row the window before the block and the whole block
    pool, table = rt._pools[op.layer], rt._pages[slot]
    window = rt.cfg.get("sliding_window") or rt.max_model_len
    gathered = []
    compressed = rt._c_rows.get((int(env["kv_cache_c"][0]), slot), {}) if "kv_cache_c" in op.inputs else None
    block = op.attrs.get("block", False)
    first = position - _rows(env) + 1
    for t, p in enumerate(_positions(position, _rows(env))):
        end = position + 1 if block else p + 1
        start = max(0, first - window) if block else max(0, p - window + 1)
        rows = [pool[table[q // PAGE_SIZE], q % PAGE_SIZE] for q in range(start, end)]
        if compressed is not None:  # then the row's top-k compressed rows, in top-k order, -1 skipped
            rows += [compressed[int(c)] for c in env["out"][t] if c >= 0]
        gathered.append(torch.stack(rows))
    if len(gathered) == 1:
        return {"rows": gathered[0][None]}  # [1, W, D]
    width = max(g.shape[0] for g in gathered)  # rows shorter than the window (early positions) pad at the end
    rows = torch.zeros((len(gathered), width, gathered[0].shape[-1]), dtype=gathered[0].dtype)
    for t, g in enumerate(gathered):
        rows[t, :g.shape[0]] = g
    return {"rows": rows, "rows_valid": torch.tensor([g.shape[0] for g in gathered])}  # [R, W, D], [R]


def _attend_split(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    if _rows(env) == 1:
        return _attend_split_row(rt, op, env["q"], env["rows"][0], position)
    # one query row at a time over its own valid rows: the tiles a single-row pass at that position makes
    out = [_attend_split_row(rt, op, env["q"][t:t + 1], env["rows"][t, :int(env["rows_valid"][t])], p)
           for t, p in enumerate(_positions(position, _rows(env)))]
    tiles = max(o["partial"].shape[1] for o in out)
    partial = torch.zeros((len(out), tiles, *out[0]["partial"].shape[2:]), dtype=out[0]["partial"].dtype)
    lse = torch.full((len(out), tiles, out[0]["partial_lse"].shape[2]), -math.inf, dtype=out[0]["partial_lse"].dtype)
    for t, o in enumerate(out):
        partial[t, :o["partial"].shape[1]], lse[t, :o["partial_lse"].shape[1]] = o["partial"][0], o["partial_lse"][0]
    return {"partial": partial, "partial_lse": lse,
            "partial_tiles": torch.tensor([o["partial"].shape[1] for o in out])}  # [R, S, H, D], [R, S, H], [R]


def _attend_split_row(rt: CPURuntime, op: Any, q: torch.Tensor, rows: torch.Tensor, position: int) -> _Env:
    heads, head_dim = op.inputs["q"][1], rt.cfg["head_dim"]  # the heads this runtime holds
    rows = rows.float()  # [W, D]
    q = _rotate(q.reshape(heads, head_dim), torch.tensor([position]).expand(heads),
                rt._inv_freqs[op.layer])  # [H, D]
    scale = head_dim ** -0.5
    partials, lses = [], []
    step = attn_kv_tile()
    for start in range(0, rows.shape[0], step):
        tile = rows[start : start + step]
        # one head at a time (batched over heads): a rank holding some heads computes them as one runtime does
        scores = torch.bmm(q[:, None], tile.T.expand(heads, *tile.T.shape))[:, 0] * scale  # [H, T]
        lse = torch.logsumexp(scores, dim=-1)  # [H]
        probs = torch.softmax(scores, dim=-1)
        partials.append(torch.bmm(probs[:, None], tile.expand(heads, *tile.shape))[:, 0])  # K = V
        lses.append(lse)
    return {"partial": torch.stack(partials)[None], "partial_lse": torch.stack(lses)[None]}  # [1, S, H, D], [1, S, H]


def _attend_merge(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    tiles = env["partial_tiles"].tolist() if _rows(env) > 1 else [env["partial"].shape[1]]
    sink = rt.weight(op, "attn_sink").float()  # [H] fp32 logits, this runtime's heads
    out = []
    for t, s in enumerate(tiles):  # each row over its own tiles only
        partial, lse = env["partial"][t, :s], env["partial_lse"][t, :s]  # [S, H, D], [S, H]
        weights = torch.exp(lse - torch.logaddexp(torch.logsumexp(lse, dim=0), sink))  # the sink joins the denominator
        out.append((weights[..., None] * partial).sum(0).reshape(1, -1))  # [H, D]
    return {_out(op): torch.cat(out)}


def _inverse_rope(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    head_dim = rt.cfg["head_dim"]
    heads = op.inputs["attn_out"][1] // head_dim
    out = [_rotate(env["attn_out"][t].reshape(heads, head_dim), torch.tensor([p]).expand(heads),
                   rt._inv_freqs[op.layer], conjugate=True).reshape(1, -1)
           for t, p in enumerate(_positions(position, env["attn_out"].shape[0]))]
    return {_out(op): torch.cat(out)}


def _hc_weight(rt: CPURuntime, op: Any, part: str) -> torch.Tensor:
    return rt.weight(op, f"hc_{op.attrs['site']}_{part}").float()


def _hc_expand(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    x, hc = env["x"], op.attrs["hc_mult"]
    pre = torch.zeros((x.shape[0], hc), dtype=torch.float32)
    pre[:, 0] = 1.0
    return {"hc_trunk": x.unsqueeze(1).expand(-1, hc, -1).clone(), "hc_pre_mix": pre}


def _hc_pre_apply(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    trunk, mix = env["hc_trunk"].float(), env["hc_pre_mix"].float()
    return {"x": (mix.unsqueeze(-1) * trunk).sum(1)}


def _hc_prenorm(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    flat = env["hc_trunk"].float().flatten(1)
    rms = torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + op.attrs["norm_eps"])
    fn = _hc_weight(rt, op, "fn")
    mixes = torch.cat([flat[t:t + 1] @ fn.T for t in range(flat.shape[0])])  # one row at a time, as in _matmul
    return {"hc_mixes": mixes * rms}


def _hc_split_mixes(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    m, hc = env["hc_mixes"].float(), op.attrs["hc_mult"]
    scale, base = _hc_weight(rt, op, "scale"), _hc_weight(rt, op, "base")
    pre = torch.sigmoid(m[:, :hc] * scale[0] + base[:hc]) + op.attrs["pre_eps"]
    post = torch.sigmoid(m[:, hc:2 * hc] * scale[1] + base[hc:2 * hc]) * op.attrs["post_mult"]
    comb = (m[:, 2 * hc:] * scale[2] + base[2 * hc:]).reshape(-1, hc, hc)
    return {"hc_pre_mix": pre, "hc_post_mix": post, "hc_comb": comb}


def _hc_sinkhorn(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    c, eps = env["hc_comb"].float(), op.attrs["sinkhorn_eps"]
    c = torch.exp(c - c.amax(-1, keepdim=True))
    c = c / c.sum(-1, keepdim=True) + eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(op.attrs["iters"] - 1):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    return {"hc_comb": c}


def _hc_post(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    x, trunk = env["x"].float(), env["hc_trunk"].float()
    post, comb = env["hc_post_mix"].float(), env["hc_comb"].float()
    return {"hc_trunk": post.unsqueeze(-1) * x.unsqueeze(1) + torch.einsum("bio,bih->boh", comb, trunk)}


def _argmax_partial(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    value, index = env["logits"].float().max(dim=-1, keepdim=True)
    return {"partial_value": value, "partial_index": index}


def _argmax_pack(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    """This rank's candidates as SLOT_LANES byte lanes each (the value's fp32 bits, then its rank-local index) in
    its slot of the world, +0 in every other slot: what v41_argmax_slots_hopper.cuh packs. argmax_reduce adds the
    rank's vocab offset, as the device's does."""
    value, index = env["partial_value"].float(), env["partial_index"]
    world, rank = (rt.tp.world, rt.tp.rank) if rt.tp is not None else (1, 0)
    rows, tasks = value.shape
    words = torch.stack([value.view(torch.int32).long() & 0xFFFFFFFF, index], dim=-1)  # [rows, tasks, 2]
    shifts = torch.arange(4) * 8
    lanes = (words[..., None] >> shifts) & 0xFF  # [rows, tasks, 2, 4]
    slots = torch.zeros((rows, world, tasks, SLOT_LANES), dtype=torch.float32)
    slots[:, rank] = lanes.reshape(rows, tasks, SLOT_LANES).float()
    return {"argmax_slots": slots.reshape(rows, -1)}


def _argmax_unpack(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    lanes = env["argmax_slots"].float().long().reshape(env["argmax_slots"].shape[0], -1, 2, 4)
    words = (lanes << (torch.arange(4) * 8)).sum(-1)  # [rows, candidates, 2]
    value = words[..., 0].to(torch.int32).view(torch.float32)
    return {"partial_value": value, "partial_index": words[..., 1]}


def _argmax_reduce(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    """The device's argmax_reduce_kernel (ampere/argmax.cuh:143-155): the winning candidate i's index plus
    i * CHUNK_SIZE, the rows each candidate covers (a rank's V/N after argmax_unpack, one candidate otherwise)."""
    best = env["partial_value"].argmax(dim=-1, keepdim=True)
    chunk = rt.tp.vocab[1] - rt.tp.vocab[0] if rt.tp is not None and env["partial_value"].shape[-1] > 1 else 0
    return {"token": env["partial_index"].gather(-1, best) + best * chunk}


# -- the compressed (CSA/HCA) layers: compressor, index K and Q, indexer, top-k gather -------------------------------
# DeepInfer is the reference (v4_modules/compress.py, index_attn.py, tilelang_ops/fused_transform.py through
# superinfer/kernels/fused/reference.py); each function names where the device task differs.

def _rmsnorm_rows(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w), fp32 statistics, per row: rmsnorm_ref (reference.py:47), the
    fused transform's NormArgs; the device's v41_rmsnorm_inplace rounds the same two places."""
    x = x.float()
    y = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
    return (y * weight.to(torch.bfloat16)).float()


def _rope_rows(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """RoPE on the last rotary lanes, fp32 maths, bf16 result (rope_ref, reference.py:70)."""
    return _rotate(x, positions, inv_freq).to(torch.bfloat16).float()


def _cast_pow2(x: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """[rows, n] -> (E4M3 values decoded to fp32, [rows, n / group] fp32 power-of-two scales): per_token_cast_ref
    (reference.py:30) with round_sf, tile_kernels' amax clamp 1e-4, saturation at +-448; the device's
    v41_pow2_scale / v41_cast_row_warp compute the same scale."""
    rows, n = x.shape
    blocks = x.float().reshape(rows, n // group, group)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    sf = amax / 448.0
    sf = ((sf.view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    codes = (blocks * (1.0 / sf)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return codes.reshape(rows, n), sf.reshape(rows, n // group)



# The release reference's indexer quantizes q and k to FP4 (inference/model.py Indexer.forward, kernel.py
# fp4_quant_kernel); index_q_prep and index_k_store store that as bytes in each 128-byte head / row: E2M1 codes two to
# a byte (element 2j in byte j's low nibble, sign << 3 | magnitude code), then one E8M0 exponent byte per 32 elements,
# then zeros. INDEX_REF_MP: the reference's tensor-parallel width, whose per-rank head sums (in bf16) index_logits
# reproduces.
INDEX_REF_MP = 4
_FP4_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # between the E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6
_FP4_TWICE = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12])  # twice each magnitude: integers


def _cast_fp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[rows, n] -> (E2M1 nibbles [rows, n] int, E8M0 exponents e [rows, n / 32] int, scale 2^e): fp4_quant_kernel
    (block 32, E8M0): amax = max(|x|, 6 * 2^-126), s = 2^ceil(log2(amax * fp32(1/6))), x / s to E2M1 round to nearest
    even, saturating at 6. The sign bit is x's (-0 for a small negative)."""
    rows, n = x.shape
    blocks = x.float().reshape(rows, n // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=6 * 2.0 ** -126)
    sf = amax * torch.tensor(1 / 6, dtype=torch.float32)
    bits = (sf.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    a = (blocks / bits.view(torch.float32)).abs()
    code = sum((a > m) if i % 2 == 0 else (a >= m) for i, m in enumerate(_FP4_MIDS))  # ties to the even code
    nib = code.int() | (torch.signbit(blocks).int() << 3)
    return nib.reshape(rows, n), ((bits >> 23) - 127).reshape(rows, n // 32)


def _pack_fp4(x: torch.Tensor, width: int) -> torch.Tensor:
    """[rows, n] -> [rows, width] uint8, the index byte layout (above) of _cast_fp4(x)."""
    nib, exp = _cast_fp4(x)
    rows, n = nib.shape
    out = torch.zeros(rows, width, dtype=torch.uint8)
    out[:, :n // 2] = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
    out[:, n // 2:n // 2 + n // 32] = (exp + 127).to(torch.uint8)
    return out


def _unpack_fp4(b: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """[..., width] uint8 -> (twice the E2M1 values [..., n] int64, exponents [..., n / 32] int64)."""
    codes = b[..., :n // 2].long()
    nib = torch.stack([codes & 15, codes >> 4], dim=-1).flatten(-2)
    val = _FP4_TWICE[nib & 7] * (1 - 2 * (nib >> 3))
    return val, b[..., n // 2:n // 2 + n // 32].long() - 127


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _ftz(x: torch.Tensor) -> torch.Tensor:
    """fp32 results below 2^-126 flushed to a signed 0, as the megakernel's -use_fast_math (-ftz) does."""
    return torch.where(x.abs() < 2.0 ** -126, x * 0.0, x)


def _fp4_scores(q: torch.Tensor, w: torch.Tensor, k: torch.Tensor, group: int | None = None) -> torch.Tensor:
    """One row's index logits (_index_logits): q [heads, idim] and k [n, idim] in the index byte layout, w [heads]
    -> [n] fp32 holding bf16 values. Every fp32 operation flushes as the device's (`_ftz`); a block term's factor
    2^(e_q + e_k - 2) has its fp32 exponent byte clamped to [0, 254] as v41_index_logits does (0: the factor is 0).
    `group`: heads per reference rank (default heads / INDEX_REF_MP)."""
    heads, idim = q.shape
    n = k.shape[0]
    if group is None:
        group = heads // INDEX_REF_MP if heads % INDEX_REF_MP == 0 else heads  # the device asserts the former
    (qv, qe), (kv, ke) = _unpack_fp4(q, idim), _unpack_fp4(k, idim)
    isum = torch.einsum("hbd,tbd->htb", qv.reshape(heads, -1, 32), kv.reshape(n, -1, 32))  # exact integers
    field = (qe[:, None] + ke[None] + 125).clamp(0, 254)
    factor = torch.where(field > 0, torch.pow(2.0, (field - 127).double()), 0.0)
    terms = _ftz((isum.double() * factor).float())  # exact: |isum| < 2^13
    dot = terms[..., 0]
    for b in range(1, terms.shape[-1]):
        dot = _ftz(dot + terms[..., b])
    d = _bf16(dot)
    m = _bf16(_ftz(torch.where(d > 0, d, 0.0) * w.float()[:, None]))  # [heads, n]; relu
    total = torch.zeros(n)
    for g in range(0, heads, group):
        part = m[g]
        for h in range(g + 1, g + group):
            part = _ftz(part + m[h])
        total = _ftz(total + _bf16(part))
    return _bf16(total)


def _handle(layer: int) -> torch.Tensor:
    """What a store op leaves in the env under its cache name: the layer whose store a later op reads (the plan's
    dataflow: a layer that is not a source reads the latest tensor of the name, its source's)."""
    return torch.tensor([layer], dtype=torch.int64)


def _kv_compress(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    """The compressor, every row in order. C2 (compress.py:93-111, tilelang compress.py:213
    compress_and_update_state_decode_ref): each token's fp32 [score | latent] into the state by position; a token
    with pos % 2 == 1 ends a block, row = bf16(sum_j latent_j * softmax_j(score_j)). C1: the bf16 projection is the
    row. A completing row: RMSNorm by compressor.norm -> kv_c (post-norm, pre-RoPE, compress.py:131 out_stage
    "norm"), RoPE at compressed index * ratio, an E4M3 record with a UE8M0 scale per 32 lanes (SI_CPU_KV_FP4=1: the
    reference's FP4, `_kv_fp4`), stored at the compressed index. Device difference: v41_kv_compress_hopper.cuh reads a bf16 C2 projection (DeepInfer: fp32,
    attn.py make_projection use_fp32_output=not is_c1) and pools with its own exp/fma order."""
    ratio, hd = rt.shape().compress_ratios[op.layer], rt.cfg["head_dim"]
    proj = env["kv_proj"].float() if ratio > 1 else env["kv_proj"].to(torch.bfloat16).float()
    state = rt._c_state.setdefault((op.layer, slot), {}) if ratio > 1 else {}  # C1 keeps no state
    store = rt._c_rows.setdefault((op.layer, slot), {})
    kv_c = torch.zeros((proj.shape[0], hd), dtype=torch.float32)
    for t, p in enumerate(_positions(position, proj.shape[0])):
        if p % ratio != ratio - 1:
            if ratio > 1:
                state[p] = proj[t].clone()
            continue
        if ratio > 1:
            state[p] = proj[t].clone()
            block = torch.stack([state[q] for q in range(p - ratio + 1, p + 1)])  # [ratio, 2 * hd]
            score, latent = block[:, :hd], block[:, hd:]
            row = (latent * score.softmax(dim=0)).sum(dim=0).to(torch.bfloat16).float()[None]
        else:
            row = proj[t:t + 1]
        c = p // ratio
        row = _rmsnorm_rows(row, rt.weight(op, "compressor.norm.weight"), float(rt.cfg["rms_norm_eps"]))
        kv_c[t] = row[0]
        row = _rope_rows(row, torch.tensor([c * ratio]), rt._inv_freqs[op.layer])
        if KV_FP4:
            store[c] = _kv_fp4(row)[0].to(rt._dtype)
        else:
            codes, sf = _cast_pow2(row, 32)
            store[c] = (codes * sf.repeat_interleave(32, dim=-1))[0].to(rt._dtype)
    return {"kv_c": kv_c, "kv_cache_c": _handle(op.layer)}


# The release reference stores a compressed KV row as FP4 (model.py:761, fp4_act_quant(latent, 16, True,
# scale_dtype=float8_e4m3fn)); MPK keeps an E4M3 record with a UE8M0 scale per 32 lanes. SI_CPU_KV_FP4=1 stores the
# reference's values here, an experiment for the fidelity gap against the reference, not what the device computes.
KV_FP4 = os.environ.get("SI_CPU_KV_FP4") == "1"


def _kv_fp4(x: torch.Tensor) -> torch.Tensor:
    """[rows, n] -> bf16 values of fp4_quant_kernel's E4M3-scale mode dequantized (kernel.py:160-171), per 16 lanes:
    amax = max(|x|, 6 * 2^-9), s = fp32(e4m3(amax / 6)), bf16(fp32(e2m1(clamp(x / s, +-6))) * s); s is not a power of
    two, so x / s rounds in fp32, and E2M1 is round to nearest even."""
    rows, n = x.shape
    blocks = x.to(torch.bfloat16).float().reshape(rows, n // 16, 16)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=6 * 2.0 ** -9)
    s = (amax / 6).to(torch.float8_e4m3fn).float()
    v = (blocks / s).clamp(-6.0, 6.0)
    a = v.abs()
    code = sum((a > m) if i % 2 == 0 else (a >= m) for i, m in enumerate(_FP4_MIDS))  # ties to the even code
    y = torch.copysign(_FP4_TWICE[code].float() * 0.5, v) * s
    return y.reshape(rows, n).to(torch.bfloat16)


def _index_k_store(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    """The release reference's index K (model.py Indexer.forward): KProject(kv_c) through RMSNorm by indexer.k_norm,
    RoPE at compressed index * ratio, then FP4 (fp4_act_quant(k, 32)) as `_pack_fp4`'s bytes, stored at the compressed
    index, for a completing row only (as v41_index_k_store_hopper.cuh). k_scale is not written."""
    ratio = rt.shape().compress_ratios[op.layer]
    k_in = env["index_k_proj"].float()
    store = rt._index_k.setdefault((op.layer, slot), {})
    for t, p in enumerate(_positions(position, k_in.shape[0])):
        if (p + 1) % ratio:
            continue
        c = p // ratio
        row = _rmsnorm_rows(k_in[t:t + 1], rt.weight(op, "indexer.k_norm.weight"), float(rt.cfg["rms_norm_eps"]))
        row = _rope_rows(row, torch.tensor([c * ratio]), rt._inv_freqs[op.layer])
        store[c] = _pack_fp4(_bf16(row), row.shape[-1])[0]
    return {"k": _handle(op.layer), "k_scale": _handle(op.layer)}


def _index_q_prep(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    """The release reference's index query (model.py Indexer.forward): RoPE on each index head at the token's
    position, then FP4 (fp4_act_quant(q, 32)) as `_pack_fp4`'s bytes per head; the head weights
    bf16(weights_proj(x) * softmax_scale * heads^-0.5) (as v41_index_q_prep_hopper.cuh)."""
    heads, idim = op.outputs["q"][1:]
    q_in, w_in = env["index_q_bf16"].float(), env["index_w_bf16"].float()
    scale = torch.tensor(idim ** -0.5 * heads ** -0.5, dtype=torch.float32)
    qs = []
    for t, p in enumerate(_positions(position, q_in.shape[0])):
        rows = _rope_rows(q_in[t].reshape(heads, idim), torch.tensor([p]).expand(heads), rt._inv_freqs[op.layer])
        qs.append(_pack_fp4(rows, idim))
    return {"q": torch.stack(qs), "weights": _bf16(_bf16(w_in) * scale)}


def _index_logits(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    """Each row scores every index-K row it may see, as the release reference's Indexer.forward does in bf16 on FP4 q
    and k (model.py: einsum, relu, * weights, sum over a rank's heads, all_reduce): per head the exact dot of the E2M1
    values (block sums of integers times 2^(e_q + e_k), the 4 block terms added in fp32 in order) rounded to bf16, relu,
    times w_h rounded to bf16; the INDEX_REF_MP groups of heads each summed in fp32 in head order and rounded to bf16,
    then the group sums added in fp32 and rounded to bf16 (the reference's NCCL bf16 sum may differ by an ulp). Row t
    at p_t sees compressed rows c < (p_t + 1) / ratio (dspark-multirow.md, the per-row NUM_VALID). As
    v41_index_hopper.cuh, bit for bit."""
    shape = rt.shape()
    source = int(env["k"][0])
    ratio = shape.compress_ratios[source]
    store = rt._index_k.get((source, slot), {})
    q, w = env["q"], env["weights"].float()
    rows = w.shape[0]
    valid = [(p + 1) // ratio for p in _positions(position, rows)]
    width = max(valid)
    out = torch.full((rows, max(width, 1)), -math.inf, dtype=torch.float32)
    if width:
        keys = torch.stack([store[c] for c in range(width)])
        for t in range(rows):
            out[t, :valid[t]] = _fp4_scores(q[t], w[t], keys[:valid[t]])
    return {"out": out, "out_valid": torch.tensor(valid)}


def _index_topk(rt: CPURuntime, op: Any, env: _Env, slot: int, position: int) -> _Env:
    """Per row, the index_topk highest logits among its valid compressed rows, highest first, ties to the lower
    position (v41_index_hopper.cuh's order; DeepInfer's deep_select leaves ties unordered), -1 past the valid count."""
    k = rt.shape().index_topk
    logits, valid = env["out"], env["out_valid"]
    out = torch.full((logits.shape[0], k), -1, dtype=torch.int64)
    for t in range(logits.shape[0]):
        n = int(valid[t])
        positions = torch.arange(n)
        order = sorted(range(n), key=lambda i: (-float(logits[t, i]), i))[:k]
        out[t, :len(order)] = positions[order]
    return {"out": out}


_KERNELS: dict[str, _Fn] = {
    "embedding": _embedding,
    "rmsnorm_hopper": _rmsnorm,
    "linear_swapAB_hopper": _linear,
    "linear_swapAB_with_residual_hopper": _linear_residual,
    "silu_mul": _shared_act,
    "moe_silu_mul": _experts_act,
    "moe_w13_linear_sm90": _experts_linear,
    "moe_w2_linear_sm90": _experts_linear,
    "argmax_partial_sm100": _argmax_partial,
    "argmax_reduce": _argmax_reduce,
}
_GLUE: dict[str, _Fn] = {
    "engram_hash": _engram_hash,
    "engram_gather": _engram_gather,
    "engram_projection": _engram_projection,
    "engram_gate": _engram_gate,
    "router_topk": _router_topk,
    "moe_combine": _moe_combine,
    "swa_kv_store": _swa_kv_store,
    "kv_gather": _kv_gather,
    "kv_compress": _kv_compress,
    "index_k_store": _index_k_store,
    "index_q_prep": _index_q_prep,
    "index_logits": _index_logits,
    "index_topk": _index_topk,
    "attend_split": _attend_split,
    "attend_merge": _attend_merge,
    "attn_inverse_rope": _inverse_rope,
    "argmax_pack": _argmax_pack,
    "argmax_unpack": _argmax_unpack,
    "engram_ngram": _engram_ngram,
    "hc_expand": _hc_expand,
    "hc_pre_apply": _hc_pre_apply,
    "hc_prenorm": _hc_prenorm,
    "hc_split_mixes": _hc_split_mixes,
    "hc_sinkhorn": _hc_sinkhorn,
    "hc_post": _hc_post,
    "dspark_draft_scatter": _dspark_scatter,
}
# The ops that rotate by RoPE here, each at its layer's frequencies (`layer_inv_freq`).
_ROPE_OPS = ("swa_kv_store", "attend_split", "attn_inverse_rope", "kv_compress", "index_k_store", "index_q_prep")
# Plan inputs produced inside the CPU runtime rather than by a plan op.
_RUNTIME_INPUTS = {"tokens", "q_a", "residual"}
# Plan input names that read another op's output: index_topk's candidates are index_logits' out.
_ALIASES = {"candidates": "out"}


def unsupported_ops(plan: Any, receives: Sequence[str] = (), *, group: bool = False) -> list[tuple[Any, str]]:
    """(op, why) for every plan op the CPU runtime cannot execute, in plan order. `receives`: the names a plan
    shard gets from the rank before it, produced as far as its ops are concerned. `group`: the plan is one rank of a
    CPUGroupRuntime, which runs its allreduce ops."""
    refused, produced = [], set(receives)
    for op in plan.ops:
        if op.name in ALLREDUCE_OPS:
            if not group:
                refused.append((op, f"collective {op.name}: only a CPUGroupRuntime sums across ranks"))
        elif op.kernel is not None and op.kernel not in _KERNELS:
            refused.append((op, f"kernel {op.kernel} has no CPU implementation"))
        elif op.kernel is None and op.name not in _GLUE:
            missing = [k for k in op.inputs if _ALIASES.get(k, k) not in produced and k not in _RUNTIME_INPUTS]
            why = f"input {missing[0]} has no producer in the plan" if missing else "no CPU implementation"
            refused.append((op, f"glue op {op.name}: {why}"))
        elif op.name in _ROPE_OPS and rope_kind(plan, op.layer)[0]:
            refused.append((op, f"glue op {op.name}: {rope_kind(plan, op.layer)[0]}"))
        produced |= set(op.outputs)
    return refused

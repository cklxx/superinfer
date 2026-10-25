# OWNER: TOX (the toxicity-profiler lane, branch `tox`). Only TOX edits this file.
# Rule, set by the lead after three merge conflicts on this file: any other worker whose change moves a
# call site named by an `_v4(...)` / anchor string here does NOT edit this file. Let
# tests/server/bench/test_toxicity.py fail on your branch, and put the stale anchor and its replacement
# text in your report. The lead applies the anchor change in your merge commit on TOX's behalf. A branch
# that edits this file anyway is resolved to main's side at merge.
"""The per-token decode graph of a family, read from the source: one `Op` per kernel call site.

Torch-free. Every op carries its call site as an anchor string resolved against the tree at run time, so
a row's file:line follows the code instead of rotting in a table. Launch counts per call come from
reading the call site (a fused TileLang/DeepGEMM kernel is one launch); for the torch fallbacks they are
the count `device.py` measured on torch 2.10 and are replaced by the live count whenever a device run
happens. Byte counts are first-order: inputs read once, outputs written once, intermediates of the torch
fallbacks included. They are lower bounds on traffic, which is why the estimated time is a bound too.

Only `deepseek_v4_1` on the SM90 kernel profile is modelled: the role selections the graph encodes are
checked against `deepinfer.platform.build_profile`, so a kernel-table change fails loudly here.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
CHECKPOINTS = {"deepseek_v4_1": REPO / "tests/server/models/checkpoints/deepseek_v4_1/config.json"}
LAUNCH_US = 3.4  # per-launch overhead the brief prescribes for the estimate
TARGET_BW = {"h200": 4.8e12}  # HBM3e peak, bytes/s

# Role selections the SM90 graph below encodes (deepinfer/kernels.toml via build_profile).
SM90_ROLES = {
    "attention": "torch_sparse_attention",
    "gate": "bf16_gemm_nt+moe_topk_gate",
    "mhc": "tile_kernels.mhc",
    "index": "fp8_fp4_mqa_logits(non-MX)",
    "candidate_index": "torch_candidate_mqa_logits",
    "absorb_einsum": "fp8_einsum_bf16_out",
    "rope_cast": "rotary+per_token_cast",  # attn.rope_conj + attn.context_cast below
}
INDEX_TOPK_SM90 = "topk+convert_kv_index"  # index.topk + index.convert_kv_index below
MOE_SM90 = "m_grouped_fp8_fp4_gemm_nt_contiguous"
DECODE_INDEX_PAGED = "fp8_fp4_paged_mqa_logits"
DECODE_INDEX_TORCH = "torch_candidate_mqa_logits"
DECODE_INDEX_MODELLED = (DECODE_INDEX_PAGED, DECODE_INDEX_TORCH)  # the decode_index options the ops below cover

BF16, FP32, FP8, I32, I64 = 2, 4, 1, 4, 8
KV_RECORD = 528  # V4.1 FP8 KV record: 512 E4M3 + 16 UE8M0 exponents (attention_backend.py `_selected_cache_tokens`)
INDEX_RECORD = 132  # FP8 index K: 128 E4M3 + one FP32 scale (platform.CacheFormat.index_cache_bytes)
BLOCK_SIZE = 128  # tokens per KV block (model_metadata_utils.py `resolved_tokens_per_block`)


# --------------------------------------------------------------------------------------------- shapes


@dataclass(frozen=True, slots=True)
class Shape:
    """A decode shape: `decode-b<batch>` or `decode-b<batch>-q<tokens per sequence>` (MTP verify)."""

    name: str
    batch: int
    q_per_seq: int = 1

    @property
    def tokens(self) -> int:
        return self.batch * self.q_per_seq

    @classmethod
    def parse(cls, name: str) -> Shape:
        parts = name.split("-")
        try:
            assert parts[0] == "decode" and parts[1][0] == "b" and len(parts) in (2, 3)
            batch = int(parts[1][1:])
            q = int(parts[2][1:]) if len(parts) == 3 and parts[2][0] == "q" else (1 if len(parts) == 2 else None)
            assert q is not None and batch > 0 and q > 0
        except (AssertionError, IndexError, ValueError):
            raise ValueError(f"shape {name!r}: expected decode-b<batch> or decode-b<batch>-q<tokens per sequence>") from None
        return cls(name, batch, q)


@dataclass(frozen=True, slots=True)
class Dims:
    """Every dimension the graph uses, from the checkpoint config plus the run's decode shape."""

    hidden: int
    hc: int
    q_lora: int
    head_dim: int
    rope: int
    heads: int
    o_groups: int
    o_lora: int
    index_heads: int
    index_head_dim: int
    topk: int
    window: int
    experts: int
    experts_per_tok: int
    inter: int
    shared: int
    vocab: int
    candidate_blocks: int
    candidate_block_size: int
    engram_in: int
    tokens: int
    batch: int
    context: int
    max_model_len: int
    block_size: int = BLOCK_SIZE
    ep_size: int = 8
    n_splits: int = 16  # mhc_ops.py N_SPLITS_CUDA
    granularity: int = 128  # SM90 Precision.granularity

    @property
    def hc3(self) -> int:
        return self.hc * (2 + self.hc)

    @property
    def max_blocks(self) -> int:
        """block_tables width (worker/model_runner.py `max_num_blocks`)."""
        return ((self.max_model_len + self.block_size - 1) // self.block_size + 63) // 64 * 64

    @property
    def experts_touched(self) -> int:
        """Distinct local experts one EP rank runs per step when every rank decodes `tokens` tokens: the expected
        count for tokens*experts_per_tok uniform picks among the rank's experts (routing skew is not modelled)."""
        local = self.experts // self.ep_size
        return max(1, round(local * (1 - (1 - 1 / local) ** (self.tokens * self.experts_per_tok))))

    def klen(self, ratio: int) -> int:
        return self.context // ratio

    def sf(self, n: int) -> int:
        """FP32 scale bytes of a per-token FP8 cast of width n."""
        return n // self.granularity * FP32


def dims_from_config(text: Mapping[str, Any], shape: Shape, context: int, max_model_len: int) -> Dims:
    return Dims(
        hidden=text["hidden_size"], hc=text["hc_mult"], q_lora=text["q_lora_rank"], head_dim=text["head_dim"],
        rope=text["qk_rope_head_dim"], heads=text["num_attention_heads"], o_groups=text["o_groups"],
        o_lora=text["o_lora_rank"], index_heads=text["index_n_heads"], index_head_dim=text["index_head_dim"],
        topk=text["index_topk"], window=text["sliding_window"], experts=text["n_routed_experts"],
        experts_per_tok=text["num_experts_per_tok"], inter=text["moe_intermediate_size"],
        shared=text["n_shared_experts"], vocab=text["vocab_size"],
        candidate_blocks=text["candidate_topk_blocks"], candidate_block_size=text["candidate_block_size"],
        engram_in=(text["engram_max_ngram_size"] - 1) * text["engram_n_heads"] * text["engram_head_dim"],
        tokens=shape.tokens, batch=shape.batch, context=context, max_model_len=max_model_len,
    )


# ------------------------------------------------------------------------------------------- topology


@dataclass(frozen=True, slots=True)
class Layer:
    """What one decoder layer runs in decode (hugging_face/config.py + cross_layer.SharedLayerTopology)."""

    idx: int
    ratio: int  # compress ratio; 0 = sliding-window only
    kv_source: bool
    index_source: bool
    index_k_source: bool
    candidate_source: bool
    candidate_consumer: bool
    engram: bool
    yoco_consumer: bool

    @property
    def sparse(self) -> bool:
        return self.ratio > 0

    @property
    def index_page(self) -> int:
        return BLOCK_SIZE // self.ratio  # cache_engine.py: index cache [blocks, block_size // ratio, ...]

    @property
    def kind(self) -> str:
        """Layers sharing a kind run the same op list at the same shapes."""
        flags = [f"c{self.ratio}" if self.ratio else "swa"]
        flags += [name for name, on in (("kv", self.kv_source), ("idx", self.index_source), ("idxk", self.index_k_source),
                                        ("cand-src", self.candidate_source), ("cand", self.candidate_consumer),
                                        ("engram", self.engram), ("yoco", self.yoco_consumer)) if on]
        return "+".join(flags)


def _source_map(ids: list[int], n_layer: int) -> dict[int, int]:
    ids = sorted(ids)
    return {layer: max(s for s in ids if s <= layer) for layer in range(ids[0], n_layer)}


def layers_from_config(text: Mapping[str, Any]) -> tuple[Layer, ...]:
    n = text["num_hidden_layers"]
    ratios = text["compress_ratios"][:n]
    kv = _source_map(text["kv_source_layer_ids"], n)
    index = _source_map(text["index_source_layer_ids"], n)
    index_k = _source_map(text.get("index_k_source_layer_ids", text["kv_source_layer_ids"]), n)
    cand = text.get("candidate_source_layer_id")
    n_prefill = next(i for i, r in enumerate(text["compress_ratios"]) if r == 1)
    engram = set(text.get("engram_layer_ids") or ())
    return tuple(
        Layer(
            idx=i, ratio=ratios[i],
            kv_source=ratios[i] > 0 and kv.get(i) == i,
            index_source=ratios[i] > 0 and index.get(i) == i,
            index_k_source=ratios[i] > 0 and index.get(i) == i and index_k.get(i) == i,
            candidate_source=cand is not None and i == cand and index.get(i) == i,
            candidate_consumer=cand is not None and i > cand and index.get(i) == i,
            engram=i in engram,
            yoco_consumer=n_prefill <= i < n,
        )
        for i in range(n)
    )


# -------------------------------------------------------------------------------------------- sites


@dataclass(frozen=True, slots=True)
class Site:
    """A call site: the first line containing `anchor` after the first line containing `after`."""

    path: str
    anchor: str
    after: str | None = None

    def line(self) -> int:
        return _resolve(self.path, self.anchor, self.after)

    def __str__(self) -> str:
        return f"{self.path}:{self.line()}"


@cache
def _resolve(path: str, anchor: str, after: str | None) -> int:
    lines = (REPO / path).read_text().splitlines()
    start = 0
    if after is not None:
        hits = [i for i, text in enumerate(lines) if after in text]
        if len(hits) != 1:
            raise LookupError(f"{path}: scope anchor {after!r} matches {len(hits)} lines")
        start = hits[0]
    hits = [i for i, text in enumerate(lines[start:], start) if anchor in text]
    if not hits or (after is None and len(hits) != 1):
        raise LookupError(f"{path}: anchor {anchor!r} matches {len(hits)} lines" + (f" after {after!r}" if after else ""))
    return hits[0] + 1


V4 = "deepinfer/model_executor/models/v4_modules"
LAYERS = "deepinfer/model_executor/layers"


def _v4(file: str, anchor: str, after: str | None = None) -> Site:
    return Site(f"{V4}/{file}", anchor, after)


# ---------------------------------------------------------------------------------------------- ops


Count = Callable[[Layer], int]
Bytes = Callable[[Dims, Layer | None], int]


@dataclass(frozen=True, slots=True)
class Op:
    key: str
    kernel: str  # the callee as written at the call site
    kind: str  # small | gemm | attention | indexer | comm
    site: Site
    launches: int  # per call; 0 marks a torch fallback whose count lives in TORCH_LAUNCHES
    count: Count | None  # calls per layer; None = once per step
    bytes: Bytes  # per call
    fused: str = "none"  # an in-tree kernel that already covers this op, and where it is
    graph: str = "ok"  # static reading of CUDA-graph safety; a device run replaces it with the capture result
    torch_fallback: bool = False  # the call site runs eager torch, not one kernel
    surrogate: str = "stream"  # how device.py reproduces it: stream | gemm | topk | real (the in-tree torch code)
    note: str = ""
    gemm: Callable[[Dims, Layer | None], tuple[int, int, int, str]] | None = None  # (n, k, rows, dtype) of a GEMM call

    def calls(self, layers: tuple[Layer, ...]) -> int:
        return 1 if self.count is None else sum(self.count(layer) for layer in layers)


def _every(layer: Layer) -> int:
    return 1


def _norm_cast(d: Dims, width: int, bf16_copy: bool) -> int:
    """norm.py `norm`: read bf16 rows + weight, write FP8 + scales (+ a bf16 copy when return_bf16 with a cast)."""
    return d.tokens * width * (BF16 + FP8 + (BF16 if bf16_copy else 0)) + width * BF16 + d.tokens * d.sf(width)


def _fp8_gemm(d: Dims, n: int, k: int, rows: int | None = None) -> int:
    rows = d.tokens if rows is None else rows
    return n * k * FP8 + (n // 128) * (k // 128) * FP32 + rows * (k * FP8 + d.sf(k)) + rows * n * BF16


def _bf16_gemm(d: Dims, n: int, k: int, out: int = BF16) -> int:
    return n * k * BF16 + d.tokens * k * BF16 + d.tokens * n * out


def _q_b_rows(d: Dims, layer: Layer) -> int:
    return d.heads * d.head_dim + (d.index_heads * d.index_head_dim if layer.index_source else 0)


def _kv_proj_rows(d: Dims, layer: Layer) -> int:
    """Compressed-KV projection rows: C2 adds a gate half (attn.py `_init_compressor_and_indexer`)."""
    return d.head_dim * (1 if layer.ratio == 1 else 2)


def _current_rows(d: Dims, layer: Layer) -> int:
    """current_hidden_proj rows: own compressed-KV projection (non-YOCO KV sources) + indexer weights_proj."""
    kv = _kv_proj_rows(d, layer) if layer.kv_source and not layer.yoco_consumer else 0
    return kv + (d.index_heads if layer.index_source else 0)


def _attn_keys(d: Dims, layer: Layer) -> int:
    return d.window + (d.topk if layer.sparse else 0)


def _torch_sparse_bytes(d: Dims, layer: Layer | None) -> int:
    """torch_sparse_decode per layer: gather 528 B records, fp32-dequantize (values, exponents, repeated scales,
    product, cat), two fp32 einsums over [keys, 512]; query upcast. A first-order bound, not a trace."""
    keys = _attn_keys(d, layer)
    per_key = 2 * KV_RECORD + 2 * 512 + 8 * 512 * FP32
    return d.tokens * (keys * per_key + d.heads * d.head_dim * (BF16 + 2 * FP32 + BF16) + 8 * d.heads * keys * FP32)


def _torch_candidate_width(d: Dims, layer: Layer) -> int:
    """Logit columns of torch_candidate_mqa_logits: every block-table token on the dense fallback, or the
    candidate blocks expanded to tokens (index_attn.py `_compute_decode_p_sum`)."""
    if layer.candidate_consumer:
        return d.candidate_blocks * d.candidate_block_size // layer.ratio
    return d.max_blocks * d.block_size // layer.ratio


def _torch_candidate_bytes(d: Dims, layer: Layer | None) -> int:
    """Per column: int64 index arithmetic, page gather, uint8 key gather + fp32 upcast + scale, fp32 einsum
    read, [heads, column] relu/scale/sum passes, mask and the -inf-filled output."""
    width = _torch_candidate_width(d, layer)
    per_col = 8 * I64 + 2 * d.index_head_dim + 3 * d.index_head_dim * FP32 + 5 * d.index_heads * FP32 + 3 * FP32
    return d.tokens * width * per_col


def _topk_width(d: Dims, layer: Layer) -> int:
    """Live logits columns the top-k scans (`end=topk_lens`): the context, or the candidate tokens."""
    return min(d.klen(layer.ratio), _torch_candidate_width(d, layer)) if layer.candidate_consumer else d.klen(layer.ratio)


@cache
def sm90_kernels(family: str = "deepseek_v4_1"):
    """The kernel table the SM90 profile resolves for the family's checkpoint (static: platform-row capabilities)."""
    from deepinfer.platform import build_profile

    return build_profile("sm90", checkpoint=checkpoint_config(family)).kernels


def _decode_index(layer: Layer) -> str:
    """kernels.toml decode_index on SM90 at this layer's index page size and candidate input, as index_attn.py
    `_compute_decode_p_sum` selects it."""
    return sm90_kernels().select("decode_index", page_size=layer.index_page, candidates=layer.candidate_consumer)


def _psum_width(d: Dims, layer: Layer) -> int:
    """Columns of the candidate source's logits (the `p_sum` the block max reads)."""
    if _decode_index(layer) == DECODE_INDEX_TORCH:
        return _torch_candidate_width(d, layer)
    return d.max_model_len // layer.ratio  # deep_gemm paged logits are allocated at max_kv_len


MEGA_MHC = _v4("hc.py", "deep_gemm.mega_mhc(")
PRE_BIG_FUSE = _v4("mhc_modeling.py", "mhc_pre_big_fuse_fwd(", "def mhc_pre_big_fuse(")
FUSED_ATTN = Site(f"{LAYERS}/attention_backend.py", "output_fp8, output_sf, lse = fused_norm_rope_attn_rope_cast.decode(")
MEGA_MOE = _v4("mlp.py", "self.mega_moe_func(")
MEGA_GATE = _v4("mlp.py", "topk_idx, topk_weights = deep_gemm.bf16_mega_gate(")


def _mhc_fused() -> str:
    return f"deep_gemm.mega_mhc ({MEGA_MHC}, SM100-only) fuses post+pre+norm+cast"


def v41_ops() -> tuple[Op, ...]:
    """The SM90 decode ops of one DeepSeek-V4.1 step, in execution order."""
    t = lambda d: d.tokens  # noqa: E731
    sublayers = lambda layer: 2  # noqa: E731
    return (
        # ---- once per step, before the layers
        Op("step.embed", "embed_tokens", "small", Site("deepinfer/model_executor/models/deepseek.py",
           "hidden_states = self.embed_tokens(input_metadata.input_ids)"), 1, None,
           lambda d, _: t(d) * (I32 + 2 * d.hidden * BF16)),
        Op("step.engram_hash", "tile_kernels.engram.engram_hash", "small", Site("deepinfer/model_executor/models/deepseek.py",
           "hashes = tile_kernels.engram.engram_hash("), 1, None, lambda d, _: t(d) * 64),
        Op("step.engram_fetch", "engram_runtime.fetch (DeepEP engram gather)", "comm", Site(
           "deepinfer/model_executor/models/deepseek.py", "ngram_embed_hooks = self.engram_runtime.fetch(hashes)"), 1, None,
           lambda d, _: 2 * t(d) * d.engram_in * (FP8 + 1), note="cross-rank latency not modelled"),
        Op("step.expand_to_mhc", "tile_kernels.mhc.expand_to_mhc_fwd", "small",
           _v4("hc.py", "next_residual = expand_to_mhc(prev_layer_out, self.hc_mult)"), 1, None,
           lambda d, _: t(d) * d.hidden * BF16 * (1 + d.hc), fused=_mhc_fused()),
        Op("step.paged_logits_meta", "deep_gemm.get_paged_mqa_logits_metadata", "small",
           _v4("index_attn.py", "dense_cache[self.ratio_key] = deep_gemm.get_paged_mqa_logits_metadata("), 1, None,
           lambda d, _: d.batch * 4 + 132 * 8 * 4, note="once per ratio with a paged layer (C2 only on SM90)"),
        # ---- mHC around every sub-layer (hc_shifted=True: config.py default, the non-mega branch of hc.py)
        Op("mhc.post", "tile_kernels.mhc.mhc_post_fwd", "small",
           _v4("hc.py", "next_residual = self.hc_post(prev_layer_out, prev_lazy_data)"), 1,
           lambda layer: 1 if layer.idx == 0 else 2,
           lambda d, _: t(d) * (d.hidden * BF16 * (1 + 2 * d.hc) + (d.hc + d.hc * d.hc) * FP32), fused=_mhc_fused()),
        Op("mhc.apply_mix", "tile_kernels.mhc.mhc_pre_apply_mix_fwd", "small",
           _v4("hc.py", "layer_input = mhc_pre_apply_mix(residual, prev_pre_layer_mix)"), 1, sublayers,
           lambda d, _: t(d) * (d.hc * d.hidden * BF16 + d.hc * FP32 + d.hidden * BF16), fused=_mhc_fused()),
        Op("mhc.prenorm_gemm", "deep_gemm.tf32_hc_prenorm_gemm", "small",
           _v4("mhc_ops.py", "tf32_hc_prenorm_gemm(x_flat, fn, out_mul.view(n_splits, -1, mhc_mult3)"), 1, sublayers,
           lambda d, _: d.hc3 * d.hc * d.hidden * FP32 + t(d) * (d.hc * d.hidden * BF16 + d.n_splits * (d.hc3 + 1) * FP32),
           fused=_mhc_fused()),
        Op("mhc.reduce_rmsnorm", "tile_kernels.mhc.mhc_reduce_partials_and_rmsnorm_fwd", "small",
           _v4("mhc_ops.py", "mhc_reduce_partials_and_rmsnorm_fwd("), 1, sublayers,
           lambda d, _: t(d) * (d.n_splits + 3) * (d.hc3 + 1) * FP32,
           fused=f"{_mhc_fused()}; tile_kernels mhc_pre_big_fuse ({PRE_BIG_FUSE}) fuses reduce+split+sinkhorn+apply, hc_shifted=False only"),
        Op("mhc.split_mixes", "tile_kernels.mhc.mhc_pre_split_mixes_fwd", "small",
           _v4("hc.py", "pre_layer_mix, post_layer_mix, comb_res_mix = mhc_pre_split_mixes("), 1, sublayers,
           lambda d, _: t(d) * 2 * d.hc3 * FP32 + 2 * d.hc3 * FP32,
           fused=f"{_mhc_fused()}; mhc_pre_big_fuse ({PRE_BIG_FUSE}), hc_shifted=False only"),
        Op("mhc.sinkhorn", "tile_kernels.mhc.mhc_sinkhorn_fwd", "small",
           _v4("hc.py", "comb_res_mix = sinkhorn_normalize(comb_res_mix, repeat=self.hc_sinkhorn_repeat"), 1, sublayers,
           lambda d, _: t(d) * 2 * d.hc * d.hc * FP32,
           fused=f"{_mhc_fused()}; mhc_pre_big_fuse ({PRE_BIG_FUSE}), hc_shifted=False only",
           note="20 serial Sinkhorn iterations; the stream surrogate does not reproduce that latency"),
        Op("norm.sublayer", "norm.norm_tl (RMSNorm + FP8 cast, return_bf16)", "small",
           _v4("hc.py", "normalized_input_fp8, normalized_input_bf16 = hc_modules.layer_norm("), 1, sublayers,
           lambda d, _: _norm_cast(d, d.hidden, bf16_copy=True), fused=_mhc_fused()),
        # ---- Engram (layers 1 and 14): after post, before pre
        Op("engram.kv_proj", "fused_kv_projection (FP8 GEMM)", "gemm", _v4("engram.py", "kv = self.fused_kv_projection(embed_hook())"),
           1, lambda layer: int(layer.engram), lambda d, _: _fp8_gemm(d, d.hidden * (d.hc + 1), d.engram_in), surrogate="gemm",
           gemm=lambda d, _: (d.hidden * (d.hc + 1), d.engram_in, d.tokens, "fp8")),
        Op("engram.gate", "tile_kernels.engram.engram_gate_fwd", "small",
           _v4("engram.py", "gated, *_ = tile_kernels.engram.engram_gate_fwd("), 1, lambda layer: int(layer.engram),
           lambda d, _: t(d) * d.hidden * BF16 * (2 * d.hc + d.hc + 1)),
        # ---- attention: projections
        Op("attn.current_hidden_proj", "current_hidden_proj (BF16 GEMM, FP32 out on C2)", "gemm",
           _v4("attn.py", "current_hidden_output = self.current_hidden_proj(hidden_states_bf16)"), 1,
           lambda layer: int((layer.kv_source and not layer.yoco_consumer) or layer.index_source),
           lambda d, layer: _bf16_gemm(d, _current_rows(d, layer), d.hidden,
                                       FP32 if layer.ratio == 2 else BF16), surrogate="gemm",
           gemm=lambda d, layer: (_current_rows(d, layer), d.hidden, d.tokens, "bf16")),
        Op("attn.shared_hidden_kv_proj", "shared_hidden_kv_proj (BF16 GEMM)", "gemm",
           _v4("attn.py", "projected_kv = self.shared_hidden_kv_proj(shared_hidden_bf16)"), 1,
           lambda layer: int(layer.kv_source and layer.yoco_consumer),
           lambda d, layer: _bf16_gemm(d, _kv_proj_rows(d, layer), d.hidden), surrogate="gemm",
           gemm=lambda d, layer: (_kv_proj_rows(d, layer), d.hidden, d.tokens, "bf16")),
        Op("attn.index_weights_cast", "index_weights.bfloat16()", "small",
           _v4("attn.py", "index_weights = index_weights.bfloat16()"), 1,
           lambda layer: int(layer.index_source and layer.ratio == 2),
           lambda d, _: t(d) * d.index_heads * (FP32 + BF16), surrogate="real",
           note="FP32 GEMM output cast to bf16, then upcast again by non_mx_index_query"),
        Op("attn.q_a_kv_swa_proj", "q_a_kv_swa_proj (FP8 GEMM)", "gemm",
           _v4("attn.py", "q_a_kv_swa = self.q_a_kv_swa_proj(hidden_states)"), 1, _every,
           lambda d, _: _fp8_gemm(d, d.q_lora + d.head_dim, d.hidden), surrogate="gemm",
           gemm=lambda d, _: (d.q_lora + d.head_dim, d.hidden, d.tokens, "fp8")),
        Op("attn.kv_swa_store", "fused_norm_rope_hadamard_cast_store_kvcache (SWA KV)", "small",
           _v4("attn.py", "result = fused_norm_rope_hadamard_cast_store_kvcache(", "def _prepare_swa_kv("), 1, _every,
           lambda d, _: t(d) * (d.head_dim * BF16 + d.rope * FP32 + KV_RECORD + I64),
           fused="already fused: norm+rope+cast+store"),
        Op("attn.q_a_norm", "norm.norm_tl (q_a RMSNorm + FP8 cast)", "small",
           _v4("attn.py", "q_b = self.q_b_proj(self.q_a_norm(q_a))"), 1, _every,
           lambda d, _: _norm_cast(d, d.q_lora, bf16_copy=False)),
        Op("attn.q_b_proj", "q_b_proj (FP8 GEMM)", "gemm", _v4("attn.py", "q_b = self.q_b_proj(self.q_a_norm(q_a))"), 1, _every,
           lambda d, layer: _fp8_gemm(d, _q_b_rows(d, layer), d.q_lora), surrogate="gemm",
           gemm=lambda d, layer: (_q_b_rows(d, layer), d.q_lora, d.tokens, "fp8")),
        Op("attn.q_b_norm_rope", "fused_norm_rope_hadamard_cast_store_kvcache (q norm+rope)", "small",
           _v4("attn.py", "result = fused_norm_rope_hadamard_cast_store_kvcache(", "def _q_b_norm_rope("), 1, _every,
           lambda d, _: 2 * t(d) * d.heads * d.head_dim * BF16 + t(d) * d.rope * FP32,
           fused=f"fused_norm_rope_attn_rope_cast.decode ({FUSED_ATTN}, SM100-only) absorbs it into attention"),
        # ---- compressor (KV source layers)
        Op("compress.decode", "compress_and_update_state_decode", "small",
           _v4("compress.py", "kv_compressed = compress_and_update_state_decode("), 1,
           lambda layer: int(layer.kv_source and layer.ratio == 2),
           lambda d, _: t(d) * 2 * d.head_dim * FP32 + d.batch * 2 * 2 * d.head_dim * FP32 * 2 + t(d) * d.head_dim * FP32),
        Op("compress.store", "fused_norm_rope_hadamard_cast_store_kvcache (compressed KV)", "small",
           _v4("compress.py", "fused_norm_rope_hadamard_cast_store_kvcache(", "def forward_store_kv_cache("), 1,
           lambda layer: int(layer.kv_source),
           lambda d, layer: t(d) * (d.head_dim * (FP32 if layer.ratio == 2 else BF16) + KV_RECORD + d.head_dim * BF16),
           fused="already fused: norm+rope+cast+store"),
        # ---- indexer (index source layers)
        Op("index.q_rope_cast", "fused_norm_rope_hadamard_cast_store_kvcache (index q rope+cast)", "small",
           _v4("index_attn.py", "result = fused_norm_rope_hadamard_cast_store_kvcache(", "def _quantize_q("), 1,
           lambda layer: int(layer.index_source),
           lambda d, _: t(d) * d.index_heads * (d.index_head_dim * (BF16 + FP8) + FP32)),
        Op("index.non_mx_query", "non_mx_index_query: weights.float() * q_scale", "small",
           _v4("index_attn.py", "return (q, None), weights.float() * q_scale.reshape(weights.shape).float()"), 2,
           lambda layer: int(layer.index_source),
           lambda d, _: t(d) * d.index_heads * (BF16 + FP32 + 3 * FP32), surrogate="real", torch_fallback=True,
           note="two eager torch kernels (upcast, multiply) on 32 floats per token"),
        Op("index.kproj", "KProject.linear (per_token_cast + FP8 GEMM)", "small",
           _v4("index_attn.py", "index_k = self.index_k_module.forward_pre_norm(index_k_input)"), 2,
           lambda layer: int(layer.index_k_source),
           lambda d, _: t(d) * d.head_dim * (BF16 + FP8) + _fp8_gemm(d, d.index_head_dim, d.head_dim), surrogate="gemm",
           gemm=lambda d, _: (d.index_head_dim, d.head_dim, d.tokens, "fp8")),
        Op("index.k_store", "fused_norm_rope_hadamard_cast_store_kvcache (index K)", "small",
           _v4("index_attn.py", "fused_norm_rope_hadamard_cast_store_kvcache(", "def store_index_kv("), 1,
           lambda layer: int(layer.index_k_source),
           lambda d, _: t(d) * (d.index_head_dim * BF16 + INDEX_RECORD + I64), fused="already fused: norm+rope+cast+store"),
        Op("index.candidate_init", "torch.full(block_candidate_idxs, -1)", "small",
           _v4("index_attn.py", "cross_layer_runtime.block_candidate_idxs = torch.full("), 1,
           lambda layer: int(layer.candidate_source), lambda d, _: t(d) * d.candidate_blocks * I32, surrogate="real"),
        Op("index.paged_logits", "deep_gemm.fp8_fp4_paged_mqa_logits", "indexer",
           _v4("index_attn.py", "dense = deep_gemm.fp8_fp4_paged_mqa_logits("), 1,
           lambda layer: int(layer.index_source and _decode_index(layer) == DECODE_INDEX_PAGED),
           lambda d, layer: d.klen(layer.ratio) * INDEX_RECORD * d.batch + t(d) * d.klen(layer.ratio) * FP32
           + t(d) * d.index_heads * (d.index_head_dim + FP32)),
        Op("index.torch_logits_dense", "torch_candidate_mqa_logits (all block-table pages)", "indexer",
           _v4("index_attn.py", "return paged_logits(", "def _compute_decode_p_sum("), 0,
           lambda layer: int(layer.index_source and not layer.candidate_consumer and _decode_index(layer) == DECODE_INDEX_TORCH),
           _torch_candidate_bytes, torch_fallback=True, surrogate="real",
           note="SM90 decode_index needs page 64; C1 index pages are block_size/1 = 128, so it falls back over max_model_len"),
        Op("index.torch_logits_candidate", "torch_candidate_mqa_logits (candidate blocks)", "indexer",
           _v4("index_attn.py", "return paged_logits(", "def _compute_decode_p_sum("), 0,
           lambda layer: int(layer.candidate_consumer and _decode_index(layer) == DECODE_INDEX_TORCH), _torch_candidate_bytes, torch_fallback=True, surrogate="real"),
        Op("index.psum_to_bf16", "p_sum.to(torch.bfloat16)", "small",
           _v4("index_attn.py", "block_scores, valid_blocks = candidate_block_max(p_sum.to(torch.bfloat16), k_len, block_size)"), 1,
           lambda layer: int(layer.candidate_source), lambda d, layer: t(d) * _psum_width(d, layer) * (FP32 + BF16),
           surrogate="real", note="casts the full logits row width, not the live context"),
        Op("index.candidate_block_max", "candidate_block_max", "small",
           _v4("index_attn.py", "block_scores, valid_blocks = candidate_block_max(p_sum.to(torch.bfloat16), k_len, block_size)"), 1,
           lambda layer: int(layer.candidate_source),
           lambda d, layer: t(d) * (d.klen(layer.ratio) * BF16 + d.klen(layer.ratio) // d.candidate_block_size * (BF16 + I32))),
        Op("index.block_topk", "deep_select.topk (candidate blocks)", "small", _v4("index_attn.py", "topk(", "def _topk_candidate_block("), 1,
           lambda layer: int(layer.candidate_source),
           lambda d, layer: t(d) * (d.klen(layer.ratio) // d.candidate_block_size * BF16 + d.candidate_blocks * I32),
           surrogate="topk"),
        Op("index.topk", "deep_select.topk", "small", _v4("index_attn.py", "topk_index = topk("), 1,
           lambda layer: int(layer.index_source), lambda d, layer: t(d) * (_topk_width(d, layer) * FP32 + d.topk * I32),
           surrogate="topk"),
        Op("index.restore_candidates", "restore_candidate_indices_inplace", "small",
           _v4("index_attn.py", "restore_candidate_indices_inplace(topk_index, candidate_blocks, candidate_block_size)"), 1,
           lambda layer: int(layer.candidate_consumer), lambda d, _: t(d) * (2 * d.topk * I32 + d.candidate_blocks * I32)),
        Op("index.convert_kv_index", "convert_kv_index", "small", _v4("index_attn.py", "convert_kv_index("), 1,
           lambda layer: int(layer.index_source), lambda d, _: t(d) * (2 * d.topk * I32 + d.max_blocks * I32)),
        # ---- attention core (the SM90 profile's torch path; FlashInfer is eager-only, attention_backend.py)
        Op("attn.torch_sparse_decode", "torch_sparse_decode", "attention",
           Site(f"{LAYERS}/attention_backend.py", "def torch_sparse_decode("), 0, _every, _torch_sparse_bytes,
           torch_fallback=True, surrogate="real",
           fused=f"fused_norm_rope_attn_rope_cast.decode ({FUSED_ATTN}, SM100-only); flashinfer_sparse_decode is eager-only",
           note="captured decode keeps the torch path because FlashInfer plans on the host"),
        Op("attn.rope_conj", "apply_rotary (conjugate, in place)", "small",
           _v4("attn.py", "self.rotary_emb(positions, context[..., -self.qk_rope_head_dim :], conjugate=True)"), 1, _every,
           lambda d, _: 2 * t(d) * d.heads * d.rope * BF16 + t(d) * d.rope * FP32,
           fused=f"fused_norm_rope_attn_rope_cast.decode ({FUSED_ATTN}, SM100-only)"),
        Op("attn.context_cast", "tile_kernels.quant.per_token_cast (context)", "small",
           _v4("attn.py", "context_fp8, context_sf = tile_kernels.quant.per_token_cast(context.view(total_q, -1)"), 1, _every,
           lambda d, _: t(d) * d.heads * d.head_dim * (BF16 + FP8) + t(d) * d.sf(d.heads * d.head_dim),
           fused=f"fused_norm_rope_attn_rope_cast.decode ({FUSED_ATTN}, SM100-only) emits FP8 directly"),
        Op("attn.wv_einsum", "deep_gemm.fp8_einsum bhr,hdr->bhd", "gemm", _v4("attn.py", "deep_gemm.fp8_einsum("), 1, _every,
           lambda d, _: _fp8_gemm(d, d.o_groups * d.o_lora, d.heads // d.o_groups * d.head_dim), surrogate="gemm",
           gemm=lambda d, _: (d.o_groups * d.o_lora, d.heads // d.o_groups * d.head_dim, d.tokens, "fp8")),
        Op("attn.out_cast", "tile_kernels.quant.per_token_cast (out_proj input)", "small",
           Site(f"{LAYERS}/linear.py", "x = tile_kernels.quant.per_token_cast(x, **get_fp8_cast_params())"), 1, _every,
           lambda d, _: t(d) * d.o_groups * d.o_lora * (BF16 + FP8) + t(d) * d.sf(d.o_groups * d.o_lora),
           fused="fp8_einsum_fp8_out emits FP8 directly (SM100-only, kernels.toml absorb_einsum)"),
        Op("attn.out_proj", "out_proj (FP8 GEMM)", "gemm", _v4("attn.py", "return self.out_proj(wv)"), 1, _every,
           lambda d, _: _fp8_gemm(d, d.hidden, d.o_groups * d.o_lora), surrogate="gemm",
           gemm=lambda d, _: (d.hidden, d.o_groups * d.o_lora, d.tokens, "fp8")),
        # ---- MoE (bf16_gemm_nt + moe_topk_gate, DeepEP, grouped FP8 GEMM)
        Op("moe.gate_gemm", "gate (BF16 GEMM, FP32 out)", "gemm",
           _v4("mlp.py", "topk_idx, topk_weights = moe_topk_gate(self.gate(hidden_states), **gate_kwargs)"), 1, _every,
           lambda d, _: _bf16_gemm(d, d.experts, d.hidden, FP32), surrogate="gemm",
           gemm=lambda d, _: (d.experts, d.hidden, d.tokens, "bf16"),
           fused=f"deep_gemm.bf16_mega_gate ({MEGA_GATE}, SM100-only)"),
        Op("moe.topk_gate", "tile_kernels.moe.moe_topk_gate", "small",
           _v4("mlp.py", "topk_idx, topk_weights = moe_topk_gate(self.gate(hidden_states), **gate_kwargs)"), 1, _every,
           lambda d, _: t(d) * (d.experts * FP32 + d.experts_per_tok * (I64 + FP32)) + d.experts * (FP32 + I32),
           fused=f"deep_gemm.bf16_mega_gate ({MEGA_GATE}, SM100-only)"),
        Op("moe.dispatch", "DeepEP dispatch", "comm", _v4("mlp.py", "event_overlap = self.ep_buffer.dispatch("), 1, _every,
           lambda d, _: t(d) * d.experts_per_tok * (d.hidden * FP8 + d.sf(d.hidden)),
           fused=f"fp8_fp4_mega_moe ({MEGA_MOE}, SM100-only)", note="NVLink latency not modelled; one launch is a lower bound"),
        Op("moe.up", "m_grouped_fp8_fp4_gemm_nt_contiguous (gate_up)", "gemm",
           _v4("mlp.py", "_grouped_gemm(", "def routed_experts_forward("), 1, _every,
           lambda d, _: _fp8_gemm(d, d.experts_touched * 2 * d.inter, d.hidden, d.tokens * d.experts_per_tok), surrogate="gemm",
           gemm=lambda d, _: (d.experts_touched * 2 * d.inter, d.hidden, d.tokens * d.experts_per_tok, "fp8")),
        Op("moe.swiglu_cast", "swiglu_forward_and_per_token_cast (routed)", "small",
           _v4("mlp.py", "down_in_hidden = swiglu_forward_and_per_token_cast(", "def routed_experts_forward("), 1, _every,
           lambda d, _: d.tokens * d.experts_per_tok * (2 * d.inter * BF16 + d.inter * FP8 + d.sf(d.inter) + FP32),
           fused="already fused: swiglu+weight+cast"),
        Op("moe.down", "m_grouped_fp8_fp4_gemm_nt_contiguous (down)", "gemm",
           _v4("mlp.py", "_grouped_gemm(", "(num_expanded_tokens, self.down_proj_weight.shape[1]),"), 1, _every,
           lambda d, _: _fp8_gemm(d, d.experts_touched * d.hidden, d.inter, d.tokens * d.experts_per_tok), surrogate="gemm",
           gemm=lambda d, _: (d.experts_touched * d.hidden, d.inter, d.tokens * d.experts_per_tok, "fp8")),
        Op("moe.shared_up", "shared_gate_up_proj (FP8 GEMM)", "gemm",
           _v4("mlp.py", "hidden_states = self.shared_gate_up_proj(hidden_states)"), 1, _every,
           lambda d, _: _fp8_gemm(d, 2 * d.shared * d.inter, d.hidden), surrogate="gemm",
           gemm=lambda d, _: (2 * d.shared * d.inter, d.hidden, d.tokens, "fp8")),
        Op("moe.shared_swiglu_cast", "swiglu_forward_and_per_token_cast (shared)", "small",
           _v4("mlp.py", "swiglu_forward_and_per_token_cast(", "def shared_forward("), 1, _every,
           lambda d, _: d.tokens * (2 * d.inter * BF16 + d.inter * FP8 + d.sf(d.inter)), fused="already fused: swiglu+cast"),
        Op("moe.shared_down", "shared_down_proj (FP8 GEMM)", "gemm",
           _v4("mlp.py", "return self.shared_down_proj(down_in_hidden, out_acc=out_acc)"), 1, _every,
           lambda d, _: _fp8_gemm(d, d.hidden, d.shared * d.inter), surrogate="gemm",
           gemm=lambda d, _: (d.hidden, d.shared * d.inter, d.tokens, "fp8")),
        Op("moe.combine", "DeepEP combine (+ shared as bias)", "comm", _v4("mlp.py", "event_overlap = self.ep_buffer.combine("), 1,
           _every, lambda d, _: d.tokens * d.experts_per_tok * d.hidden * BF16 + 2 * d.tokens * d.hidden * BF16,
           fused=f"fp8_fp4_mega_moe ({MEGA_MOE}, SM100-only)", note="NVLink latency not modelled"),
        # ---- once per step, after the layers
        Op("step.candidate_compact_lens", "get_candidate_compact_lens", "small",
           _v4("index_attn.py", "cross_layer_runtime.candidate_mqa_lens = get_candidate_compact_lens("), 1, None,
           lambda d, _: d.tokens * (d.candidate_blocks * I32 + 2 * I32), note="first candidate consumer computes it"),
        Op("step.final_post", "tile_kernels.mhc.mhc_post_fwd (final)", "small", Site(
           "deepinfer/model_executor/models/deepseek.py", "hidden_states = HCLayerMixin.hc_post(hidden_states, residual)"), 1, None,
           lambda d, _: d.tokens * (d.hidden * BF16 * (1 + 2 * d.hc) + (d.hc + d.hc * d.hc) * FP32)),
        Op("step.final_apply_mix", "tile_kernels.mhc.mhc_pre_apply_mix_fwd (final)", "small", Site(
           "deepinfer/model_executor/models/deepseek.py", "hidden_states = mhc_pre_apply_mix(hidden_states, residual.pre_layer_mix)"),
           1, None, lambda d, _: d.tokens * (d.hc * d.hidden * BF16 + d.hc * FP32 + d.hidden * BF16)),
        Op("step.output_norm", "norm.norm_tl (output RMSNorm)", "small", Site(
           "deepinfer/model_executor/models/deepseek.py", "hidden_states = self.output_norm(hidden_states)"), 1, None,
           lambda d, _: d.tokens * d.hidden * 2 * BF16 + d.hidden * BF16),
        Op("step.lm_head", "lm head (BF16 GEMM)", "gemm", _v4("heads.py",
           "self.head = ReplicatedLinear(cfg.hidden_size, cfg.vocab_size, bias=False, use_fp8_gemm=False)"), 1, None,
           lambda d, _: _bf16_gemm(d, d.vocab, d.hidden, FP32), surrogate="gemm",
           gemm=lambda d, _: (d.vocab, d.hidden, d.tokens, "bf16")),
    )


# Launches per call of the torch fallbacks, counted by device.py at decode-b1 on torch 2.10 + CUDA 12.8 and
# scaled by the fallback's row chunks (a device run replaces them with the live count; torch picks other
# kernels at other shapes): torch_sparse_decode is 42 kernels per 16-row chunk over the SWA cache alone and
# 63 with the compressed cache; torch_candidate_mqa_logits is 31 per 8-row chunk.
TORCH_LAUNCHES: dict[str, Callable[[Dims, Layer], int]] = {
    "attn.torch_sparse_decode": lambda d, layer: -(-d.tokens // 16) * (63 if layer.sparse else 42),
    "index.torch_logits_dense": lambda d, layer: -(-d.tokens // 8) * 31,
    "index.torch_logits_candidate": lambda d, layer: -(-d.tokens // 8) * 31,
}


@dataclass(frozen=True, slots=True)
class Graph:
    family: str
    platform: str
    dims: Dims
    layers: tuple[Layer, ...]
    ops: tuple[Op, ...]
    roles: dict[str, str] = field(default_factory=dict)

    def launches(self, op: Op, layer: Layer | None) -> int:
        return TORCH_LAUNCHES[op.key](self.dims, layer) if op.launches == 0 else op.launches


def checkpoint_config(family: str) -> dict[str, Any]:
    if family not in CHECKPOINTS:
        raise ValueError(f"family {family!r}: only {sorted(CHECKPOINTS)} has a modelled decode graph; the GLM-5.3 and "
                         "Kimi-K3 ops (kpool_compress, causal_conv1d, situ_and_mul) have no kernel in this tree yet")
    return json.loads(CHECKPOINTS[family].read_text())


def check_roles(family: str, layers: tuple[Layer, ...]) -> dict[str, str]:
    """The SM90 role selections of the kernel table, failing if they drifted from what the graph models."""
    kernels = sm90_kernels(family)
    roles = kernels.names()
    drift = {role: (want, roles.get(role)) for role, want in SM90_ROLES.items() if roles.get(role) != want}
    moe = kernels.select("moe", mma="fp8xfp8", within_nvl=True)
    if moe != MOE_SM90:
        drift["moe"] = (MOE_SM90, moe)
    index_topk = kernels.select("index_topk", candidates=False)
    if index_topk != INDEX_TOPK_SM90:
        drift["index_topk"] = (INDEX_TOPK_SM90, index_topk)
    decode_index = {f"decode_index(layer={layer.idx})": _decode_index(layer) for layer in layers if layer.index_source}
    drift |= {key: (DECODE_INDEX_MODELLED, got) for key, got in decode_index.items() if got not in DECODE_INDEX_MODELLED}
    if drift:
        raise RuntimeError(f"kernel table drifted from the modelled SM90 graph (want, got): {drift}")
    return {**roles, "moe": moe, "index_topk": index_topk, **decode_index}


def build_graph(family: str, shape: Shape, context: int, max_model_len: int, num_layers: int | None = None) -> Graph:
    """The decode graph; `num_layers` keeps only the first layers (a truncated fixture for a small device)."""
    checkpoint = checkpoint_config(family)
    text = checkpoint["text_config"]
    if checkpoint["text_config"].get("hc_shifted", True) is not True:
        raise ValueError("the modelled mHC chain is the hc_shifted=True branch of hc.py")
    if context > max_model_len:
        raise ValueError(f"context {context} exceeds max_model_len {max_model_len}")
    layers = layers_from_config(text)
    if num_layers is not None:
        if not 0 < num_layers <= len(layers):
            raise ValueError(f"--layers {num_layers}: the checkpoint has {len(layers)} layers")
        layers = layers[:num_layers]
    return Graph(family, "sm90", dims_from_config(text, shape, context, max_model_len), layers, v41_ops(), check_roles(family, layers))


# --------------------------------------------------------------------------------------------- rows


def estimate_rows(graph: Graph, target_bw: float) -> list[dict[str, Any]]:
    """One row per op: calls, launches and bytes per step, and the bounded time on the target device."""
    rows = []
    d = graph.dims
    for op in graph.ops:
        if op.count is None:
            calls, total_bytes, launches = 1, op.bytes(d, None), graph.launches(op, None)
        else:
            active = [(layer, op.count(layer)) for layer in graph.layers if op.count(layer)]
            calls = sum(n for _, n in active)
            total_bytes = sum(n * op.bytes(d, layer) for layer, n in active)
            launches = sum(n * graph.launches(op, layer) for layer, n in active)
        if not calls:
            continue
        launch_ms = launches * LAUNCH_US / 1e3
        rows.append({
            "key": op.key, "kernel": op.kernel, "kind": op.kind, "site": str(op.site), "calls": calls,
            "launches": launches, "launches_source": "measured" if op.launches == 0 else "source",
            "bytes": total_bytes, "launch_ms": launch_ms, "bw_ms": total_bytes / target_bw * 1e3,
            "est_ms": launch_ms + total_bytes / target_bw * 1e3, "graph": op.graph, "graph_source": "source",
            "fused": op.fused, "torch_fallback": op.torch_fallback, "surrogate": op.surrogate, "note": op.note,
        })
    total = sum(row["est_ms"] for row in rows)
    for row in rows:
        row["est_share"] = row["est_ms"] / total
    return rows

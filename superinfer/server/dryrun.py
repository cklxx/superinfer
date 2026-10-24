"""`python -m superinfer.server --engine deepinfer --dry-run --model <dir>`: preflight a checkpoint.

Validates config, family, precision, kernel roles and a per-GPU memory estimate, then names every
missing serving prerequisite. It never imports torch, CUDA, triton or a native kernel package and
never opens a weight file: package presence is `importlib.util.find_spec` on top-level names and
weight presence is a directory listing. Exit 0 = config OK and nothing missing; 2 = config OK,
prerequisites missing; 1 = config FAIL.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from superinfer.models.registry import ModelFamily, ModelSpec, resolve_family, spec_for
from superinfer.server.args import ServerArgs, build_parser, parse_args

PLATFORMS = ("sm90", "sm100")
HBM_GB = {"sm90": 141.0}  # H200, docs/facts-h200.md line 3. No SM100 capacity fact is recorded in docs/.
GB = 1e9
# Top-level packages the DeepInfer serving path imports (deepinfer/model_executor/...).
KERNEL_PACKAGES = ("torch", "deep_gemm", "flash_mla", "deep_ep", "tile_kernels", "tilelang", "deep_select")
DEEPINFER_DEFAULT_MAX_MODEL_LEN = 4096  # deepinfer/config.py ModelConfig: max_model_len=None -> 4096
_DTYPE_BYTES = {"fp4": 0.5, "fp8": 1.0, "bf16": 2.0, "bfloat16": 2.0, "fp32": 4.0}


# --------------------------------------------------------------------------- memory arithmetic


@dataclass(frozen=True, slots=True)
class Layout:
    """DeepInfer parallel axes: GPUs = dp * cp; routed experts split over ep; Engram over all GPUs."""

    dp: int
    ep: int
    cp: int
    nnodes: int = 1

    @property
    def gpus(self) -> int:
        return self.dp * self.cp


@dataclass(frozen=True, slots=True)
class Component:
    name: str
    bytes_per_gpu: float
    detail: str
    in_hbm: bool = True


@dataclass(frozen=True, slots=True)
class MemoryEstimate:
    components: tuple[Component, ...]
    kv_bytes_per_gpu: float
    kv_detail: str
    budget_bytes: float | None  # None: no HBM capacity fact for the platform
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def weight_bytes_per_gpu(self) -> float:
        return sum(c.bytes_per_gpu for c in self.components if c.in_hbm)

    @property
    def fits(self) -> bool | None:
        if self.budget_bytes is None:
            return None
        return self.weight_bytes_per_gpu + self.kv_bytes_per_gpu <= self.budget_bytes


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _stored_expert(precision: Any) -> tuple[str, float]:
    """(stored dtype, scale bytes per weight element) for routed experts.

    Dequant-on-load stores the resolved expert dtype (SM90 V4.1: FP4 -> FP8, 2x the checkpoint);
    otherwise the checkpoint's packed dtype is kept (SM100 FP4, Kimi MXFP4 under Marlin W4A16).
    """
    dtype = precision.expert_dtype if precision.dequant_on_load else precision.source_expert_dtype
    if dtype == "fp4":
        return dtype, 1 / 32  # one E8M0/UE8M0 byte per 32 elements (V4.1 packed UE8M0; Kimi uint8 E8M0)
    if dtype == "fp8":
        rows, cols = precision.weight_block
        return dtype, 4 / (rows * cols)  # one FP32 scale per weight block
    return dtype, 0.0


def _fp8_dense(params: float, granularity: int) -> float:
    """FP8 dense weight plus one FP32 scale per granularity x granularity block."""
    return params * (1 + 4 / (granularity * granularity))


def _expert_count(logical: int, ep: int, extra: int) -> int:
    """Physical experts: logical + redundant, padded so EP divides it (deepinfer eplb.resolve_num_extra_experts)."""
    return logical + extra + (-(logical + extra) % ep)


def v41_memory(
    hf: Mapping[str, Any],
    precision: Any,
    main_kv: str,
    layout: Layout,
    *,
    max_num_seqs: int,
    max_model_len: int | None,
    gpu_memory_utilization: float,
    hbm_gb: float | None,
    env: Mapping[str, str] | None = None,
) -> MemoryEstimate:
    """Per-GPU bytes for DeepSeek-V4.1 from config.json fields only.

    Mirrors the V4.1 parameter containers (deepinfer/model_executor/models/v4_modules/{mla_attn,
    moe,hc_blocks,heads,containers,engram_parameters}.py) and the cache layout in
    deepinfer/worker/cache_engine.py. Routed experts are split over EP; Engram tables over the
    engram group (dp*cp ranks, deepinfer/config.py ParallelConfig); everything else is a full
    replica on every GPU. MTP embedding and head share the backbone storage (deepseek.py tied alias).
    """
    env = os.environ if env is None else env
    t = hf["text_config"]
    h, n_layer, vocab = t["hidden_size"], t["num_hidden_layers"], t["vocab_size"]
    nextn = t.get("num_nextn_predict_layers", 0)
    inter = t["moe_intermediate_size"]
    heads, head_dim, rope = t["num_attention_heads"], t["head_dim"], t["qk_rope_head_dim"]
    q_rank, o_rank, o_groups = t["q_lora_rank"], t["o_lora_rank"], t["o_groups"]
    m = t["hc_mult"]
    gran = precision.granularity
    ratios = t["compress_ratios"][:n_layer]
    extra = int(env.get("DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS") or 0)
    parts: list[Component] = []

    # Routed experts: linear1 [2I x h] + linear2 [h x I] per expert, EP-sharded.
    stored, scale = _stored_expert(precision)
    per_expert = 3 * h * inter
    main_local = _expert_count(t["n_routed_experts"], layout.ep, extra) // layout.ep
    expand = " (dequant-on-load from " + precision.source_expert_dtype + ")" if precision.dequant_on_load else ""
    parts.append(Component(
        "routed experts", n_layer * main_local * per_expert * (_DTYPE_BYTES[stored] + scale),
        f"{n_layer} layers x {main_local}/{t['n_routed_experts']} experts x 3x{h}x{inter}, {stored}{expand}"))
    if nextn:
        draft_local = _expert_count(t["dspark_n_routed_experts"], layout.ep, extra) // layout.ep
        parts.append(Component(
            "MTP/dspark routed experts", nextn * draft_local * per_expert * (_DTYPE_BYTES[stored] + scale),
            f"{nextn} layers x {draft_local}/{t['dspark_n_routed_experts']} experts, {stored}"))

    # Shared experts (FP8 dense, replicated) and BF16 router + two FP32 bias vectors.
    blocks = n_layer + nextn
    parts.append(Component(
        "shared experts", blocks * t["n_shared_experts"] * _fp8_dense(per_expert, gran),
        f"{blocks} layers x {t['n_shared_experts']} x 3x{h}x{inter}, fp8"))
    gate = n_layer * (t["n_routed_experts"] * h * 2 + 2 * t["n_routed_experts"] * 4)
    if nextn:
        gate += nextn * (t["dspark_n_routed_experts"] * h * 2 + 2 * t["dspark_n_routed_experts"] * 4)
    parts.append(Component("router gates", gate, "bf16 Wgate + fp32 biases"))

    # Attention, FP8 with block scales: Wq.A, Wq.B, Wkv.A, Wv (grouped), out_proj.
    wv_in = head_dim * (heads // o_groups)
    fp8_attn = h * q_rank + q_rank * heads * head_dim + h * head_dim + wv_in * o_groups * o_rank + o_groups * o_rank * h
    attn = blocks * (_fp8_dense(fp8_attn, gran) + (q_rank + head_dim) * 2 + heads * 4)
    kv_src = set(t["kv_source_layer_ids"])
    index_src = set(t["index_source_layer_ids"])
    index_k_src = set(t.get("index_k_source_layer_ids", t["kv_source_layer_ids"]))
    compressed = [i for i, r in enumerate(ratios) if r > 0]
    for i in compressed:
        if i in kv_src:  # compressor PackedWkv: bf16 A (+ Gate unless ratio 1) + norm
            attn += (h * head_dim * (2 if ratios[i] != 1 else 1) + head_dim) * 2
        if i in index_src:  # indexer: fp8 q_B, bf16 weights_proj; bf16 k_proj/k_norm on index-K owners
            attn += _fp8_dense(q_rank * t["index_n_heads"] * t["index_head_dim"], gran) + h * t["index_n_heads"] * 2
            if i in index_k_src:
                attn += (head_dim * t["index_head_dim"] + t["index_head_dim"]) * 2
    parts.append(Component("attention", attn, f"{blocks} layers, fp8 projections + bf16 compressor/indexer"))

    # Per-block norms and mHC mixing (fp32 fn matrices dominate).
    channels = (2 + m) * m
    hc = 2 * channels * m * h + 2 * (2 * m + m * m) + 6
    parts.append(Component("norms + mHC", blocks * (2 * h * 2 + hc * 4), f"{blocks} blocks, hc_mult={m}"))

    # Embedding / head (bf16, MTP tied), image params, final norm, MTP extras.
    rank = t.get("dspark_markov_rank", 0)
    embed = (2 * vocab * h + 3 * h + h) * 2
    if nextn:
        targets = len(t["dspark_target_layer_ids"])
        embed += _fp8_dense(targets * h * h, gran) + h * 2  # main_proj + main_norm (first shift)
        embed += (2 * vocab * rank + (h + rank) + h) * 2  # markov head, confidence head, norm (last shift)
    parts.append(Component("embeddings + heads", embed, f"vocab {vocab} x {h} embed + head, bf16; MTP tied"))

    # Engram: FP8 n-gram tables split over the engram group; per-row FP32 scales are materialized
    # on the GPU (containers.materialize_hf_parameter); the tables themselves live in host RDMA
    # storage unless DEEPINFER_ENGRAM_FORCE_GPU_STORAGE is set (deepseek.py, userbuffer.allocate_engram).
    layers = t.get("engram_layer_ids") or []
    if layers:
        enp = layout.gpus
        dim = t["engram_head_dim"]
        align = math.lcm(256, enp)
        rows = [_ceil_div(_ceil_div(n, align) * align, enp) for n in t["engram_num_embeddings"]]
        on_gpu = str(env.get("DEEPINFER_ENGRAM_FORCE_GPU_STORAGE", "")).lower() not in ("", "0", "false")
        where = "HBM (DEEPINFER_ENGRAM_FORCE_GPU_STORAGE set)" if on_gpu else "host RDMA storage, not HBM"
        parts.append(Component(
            "Engram tables", sum(rows) * dim,
            f"{len(layers)} layers x ~{rows[0]:,} rows/GPU x {dim} fp8 over {enp} ranks; {where}", in_hbm=on_gpu))
        parts.append(Component("Engram scales", sum(rows) * dim // 32 * 4, "fp32, one per 32 elements, on GPU"))
        n_proj = (t["engram_max_ngram_size"] - 1) * t["engram_n_heads"] * dim
        parts.append(Component(
            "Engram projections", len(layers) * (_fp8_dense(n_proj * h * (m + 1), gran) + 2 * m * h * 2),
            f"fp8 {n_proj}x{h * (m + 1)} per layer"))

    vision = hf.get("vision_config")
    if vision:
        vh, vi, vl, ps = vision["hidden_size"], vision["intermediate_size"], vision["num_hidden_layers"], vision["patch_size"]
        block = vh * 3 * vh + 3 * vh + vh * vh + vh + vh * 2 * vi + vi * vh + 2 * vh  # qkv, proj, SwiGLU, norms
        down = vh * vision["downsample_ratio"] ** 2
        projector = down * h + h + h * h + h
        params = vl * block + 3 * ps * ps * vh + vh + vh + projector
        parts.append(Component("vision tower + projector", params * 2, f"{vl} ViT blocks, bf16"))

    # KV: paged compressed main KV (+ indexer K) on owner layers, per token; SWA ring and
    # compression state per state slot (cache_engine.StateBlock).
    limit = t["max_position_embeddings"]
    seq_len = min(max_model_len or DEEPINFER_DEFAULT_MAX_MODEL_LEN, limit)
    main_bytes = 288 if main_kv == "fp4" else 528  # V41_FP4_FORMAT / V41_FORMAT bytes_per_token
    idx_dim = t["index_head_dim"]
    idx_bytes = idx_dim // 2 + idx_dim // 32 if precision.index_dtype == "fp4" else idx_dim + 4
    per_token = sum((main_bytes if i in kv_src else 0) / ratios[i] + (idx_bytes if i in index_k_src else 0) / ratios[i]
                    for i in compressed)
    nextn_decode = int(env.get("DEEPINFER_USE_NEXTN_DECODE") or 5)
    backtrack = max(int(env.get("DEEPINFER_MAX_BACKTRACKING_TOKENS") or 0), nextn_decode + 1)
    swa = (n_layer + nextn) * _ceil_div((t["sliding_window"] + backtrack) * 528, 32) * 32
    ring = sum((ratios[i] + max(0, backtrack - 1)) * 2 * head_dim * 4 for i in compressed if i in kv_src and ratios[i] > 1)
    slots = int(max_num_seqs * float(env.get("DEEPINFER_NUM_STATE_SLOTS_RATIO") or 1.2)) + 1
    kv = max_num_seqs * seq_len * per_token / layout.cp + slots * (swa + ring)
    kv_detail = (f"{max_num_seqs} seqs x {seq_len} tokens x {per_token:g} B/token ({main_kv} main KV)"
                 f"{f' / cp {layout.cp}' if layout.cp > 1 else ''} + {slots} state slots x {(swa + ring) / 1e6:.2f} MB")
    budget = None if hbm_gb is None else gpu_memory_utilization * hbm_gb * GB
    notes = ("activations, CUDA graphs and DeepEP/Engram communication buffers are not modelled",)
    return MemoryEstimate(tuple(parts), kv, kv_detail, budget, notes)


def port_memory(
    family: ModelFamily,
    hf: Mapping[str, Any],
    precision: Any,
    kv_dtype: str,
    max_context: int,
    layout: Layout,
    *,
    max_num_seqs: int,
    max_model_len: int | None,
    gpu_memory_utilization: float,
    hbm_gb: float | None,
) -> MemoryEstimate:
    """Per-GPU bytes for the GLM-5.3 / Kimi-K3 ports, from the port's ModelPlan over config.json.

    There is no port runtime yet, so this follows the checkpoint's own tensor list: GLM keeps FP8
    for MLA q/kv_a/o, dense and expert MLPs (modules_to_not_convert holds the BF16 rest); Kimi is
    BF16 except MXFP4 routed experts. Routed experts are split over EP, the rest is replicated.
    KDA recurrent + conv state is per sequence at the deployment KV dtype.
    """
    from superinfer.models.ports import glm53, kimi_k3
    from superinfer.models.ports.plan import Attention

    plan = (glm53 if family == ModelFamily.GLM_5_3 else kimi_k3).build_plan(dict(hf))
    t = hf.get("text_config", hf)
    h, vocab, ex, kda, mla = plan.hidden_size, plan.vocab_size, plan.experts, plan.kda, plan.mla
    glm = family == ModelFamily.GLM_5_3
    bf16 = 2.0

    def fp8(params: float) -> float:
        return _fp8_dense(params, 128) if glm else params * bf16

    n_kda = len(plan.kda_layers)
    n_mla = len(plan.mla_layers) + plan.mtp_layers  # GLM's MTP layer is a sparse-MLA + MoE layer
    n_moe = len(plan.layers) - len(plan.dense_layers) + plan.mtp_layers
    hd = kda.heads * kda.head_dim
    parts: list[Component] = []

    stored, scale = _stored_expert(precision)
    local = _ceil_div(ex.routed, layout.ep)
    parts.append(Component(
        "routed experts", n_moe * local * 3 * ex.latent_size * ex.intermediate * (_DTYPE_BYTES[stored] + scale),
        f"{n_moe} layers x {local}/{ex.routed} experts x 3x{ex.latent_size}x{ex.intermediate}, {stored}"))
    shared = n_moe * ex.shared * 3 * h * ex.intermediate
    router = n_moe * (ex.routed * h * bf16 + ex.routed * 4)
    latent = n_moe * (2 * h * ex.latent_size + ex.latent_size) * bf16 if ex.latent_size != h else 0
    parts.append(Component("shared experts + routers", fp8(shared) + router + latent,
                           f"{n_moe} layers x {ex.shared} shared" + (", latent down/up" if latent else "")))
    parts.append(Component("dense MLP", len(plan.dense_layers) * fp8(3 * h * ex.dense_intermediate),
                           f"{len(plan.dense_layers)} layers x 3x{h}x{ex.dense_intermediate}"))

    gate = h * hd if kda.full_rank_gate else h * kda.head_dim + kda.head_dim * hd
    kda_params = 3 * h * hd + hd * h + (h * kda.head_dim + kda.head_dim * hd) + gate + h * kda.heads \
        + 3 * hd * kda.conv_width + kda.heads + hd + kda.head_dim
    parts.append(Component("KDA attention", n_kda * kda_params * bf16, f"{n_kda} layers, {kda.heads}x{kda.head_dim}, bf16"))
    qk = mla.nope_dim + mla.unrotated_dim
    fp8_mla = h * mla.q_rank + mla.q_rank * mla.heads * qk + h * (mla.kv_rank + mla.unrotated_dim) + mla.heads * mla.value_dim * h
    mla_bf16 = mla.kv_rank * mla.heads * (mla.nope_dim + mla.value_dim) + mla.q_rank + mla.kv_rank
    if mla.output_gate:
        mla_bf16 += h * mla.heads * mla.value_dim
    if plan.indexer is not None:
        ix = plan.indexer
        mla_bf16 += mla.q_rank * ix.heads * ix.head_dim + h * ix.head_dim + h * ix.heads
    parts.append(Component("MLA attention", n_mla * (fp8(fp8_mla) + mla_bf16 * bf16),
                           f"{n_mla} layers" + (" incl. MTP, + indexer" if plan.indexer is not None else "")))

    blocks = len(plan.layers) + plan.mtp_layers
    if plan.residual.kind == "mhc":
        s = plan.residual.streams
        residual = 2 * (2 + s) * s * s * h * 4 + (2 * (2 * s + s * s) + 6) * 4
    else:  # attention residuals: two Linear(h, 1) projections + two RMSNorms per layer
        residual = 4 * h * bf16
    parts.append(Component("norms + residual mixing", blocks * (2 * h * bf16 + residual), f"{blocks} blocks, {plan.residual.kind}"))
    mtp = plan.mtp_layers * (2 * h * h + 3 * h) * bf16  # eh_proj + enorm/hnorm/norm; embed and head shared
    parts.append(Component("embeddings + heads", (2 * vocab * h + h) * bf16 + mtp, f"vocab {vocab} x {h}, bf16"))
    vision = hf.get("vision_config")
    if vision and spec_for(family).supports_images:
        vh, vi, vl = vision["vt_hidden_size"], vision["vt_intermediate_size"], vision["vt_num_hidden_layers"]
        qkv = vision["qkv_hidden_size"]
        merged = vision["mm_hidden_size"] * math.prod(vision["merge_kernel_size"])
        params = vl * (vh * 3 * qkv + qkv * vh + 2 * vh * vi + 2 * vh) + merged * merged + merged * vision["text_hidden_size"]
        parts.append(Component("vision tower + projector", params * bf16, f"{vl} blocks, bf16 (approximate)"))

    limit = min(plan.checkpoint_context, max_context)
    seq_len = min(max_model_len or DEEPINFER_DEFAULT_MAX_MODEL_LEN, limit)
    kv_bytes = _DTYPE_BYTES[kv_dtype]
    per_token = n_mla * mla.cache_width * kv_bytes
    if plan.indexer is not None:  # FP8 index K + FP32 scale per token, pooled by index_kpool
        ix = plan.indexer
        per_token += n_mla * (ix.head_dim + 4) / (ix.pool_size if ix.compress else 1)
    state = n_kda * (kda.state_elements + kda.conv_state_elements) * kv_bytes
    kv = max_num_seqs * seq_len * per_token / layout.cp + max_num_seqs * state
    kv_detail = (f"{max_num_seqs} seqs x {seq_len} tokens x {per_token:g} B/token ({kv_dtype} MLA KV)"
                 f" + {max_num_seqs} x {state / 1e6:.1f} MB KDA state")
    budget = None if hbm_gb is None else gpu_memory_utilization * hbm_gb * GB
    notes = ("port estimate: no runtime factory yet; activations and communication buffers are not modelled",)
    if vision and not spec_for(family).supports_images:
        notes += ("vision tower excluded: the port is text-only",)
    return MemoryEstimate(tuple(parts), kv, kv_detail, budget, notes)


EP_CANDIDATES = (1, 2, 4, 8, 16, 32, 64)


def smallest_fitting_ep(estimate: Callable[[Layout], MemoryEstimate], layout: Layout) -> int | None:
    """Smallest power-of-two EP (dp = ep // cp, as the server defaults) whose estimate fits, or None."""
    for ep in EP_CANDIDATES:
        if ep % layout.cp == 0 and estimate(Layout(ep // layout.cp, ep, layout.cp, layout.nnodes)).fits:
            return ep
    return None


# --------------------------------------------------------------------------- checks


class _Report:
    def __init__(self, out: Callable[[str], None]) -> None:
        self.out = out
        self.first_failure: str | None = None
        self.missing: list[str] = []

    def check(self, name: str, ok: bool, detail: str) -> None:
        self.out(f"{'OK' if ok else 'FAIL'} {name}: {detail}")
        if not ok and self.first_failure is None:
            self.first_failure = name


def _gb(value: float) -> str:
    return f"{value / GB:.2f}"


def _kernel_line(kernels: Any, facts: Mapping[str, object]) -> str:
    """One `role=kernel` per role; roles whose facts are only known at runtime list their options."""
    chosen = []
    for role, declared, options in kernels.roles:
        if all(name in facts for name in declared):
            kernel = kernels.select(role, **{name: facts[name] for name in declared})
        else:
            kernel = "|".join(option.kernel for option in options)
        chosen.append(f"{role}={kernel}")
    return f"{len(kernels.roles)} roles: " + ", ".join(chosen)


def _print_memory(report: _Report, memory: MemoryEstimate, util: float, hbm_gb: float | None, layout: Layout) -> None:
    for c in memory.components:
        suffix = "" if c.in_hbm else " [not in HBM total]"
        report.out(f"  {c.name}: {_gb(c.bytes_per_gpu)} GB/GPU — {c.detail}{suffix}")
    report.out(f"  KV + state: {_gb(memory.kv_bytes_per_gpu)} GB/GPU — {memory.kv_detail}")
    for note in memory.notes:
        report.out(f"  note: {note}")
    weights, kv = _gb(memory.weight_bytes_per_gpu), _gb(memory.kv_bytes_per_gpu)
    if memory.budget_bytes is None:
        report.out(f"MEMORY: unknown — weights {weights} GB/GPU, kv {kv} GB/GPU, budget unknown (no HBM fact for this platform)")
        return
    verdict = "fits" if memory.fits else "exceeds"
    report.out(f"MEMORY: {verdict} — weights {weights} GB/GPU, kv {kv} GB/GPU, budget {_gb(memory.budget_bytes)} GB/GPU "
               f"({util:g} × {hbm_gb:g} GB, {layout.gpus} GPUs)")


def run(args: ServerArgs, platform: str, out: Callable[[str], None] = print) -> int:
    report = _Report(out)
    directory = Path(args.model or "").expanduser()
    dp = args.dp if args.dp is not None else max(1, args.ep // args.cp)
    layout = Layout(dp, args.ep, args.cp, args.nnodes)
    hbm_gb = HBM_GB.get(platform)
    hf: dict[str, Any] | None = None
    spec: ModelSpec | None = None
    min_gpus: int | None = None

    # 1. config
    config_path = directory / "config.json"
    try:
        raw = config_path.read_bytes()
        hf = json.loads(raw)
        if not isinstance(hf, dict):
            raise ValueError("top level is not an object")
        report.check("config", True, f"{config_path} sha256={hashlib.sha256(raw).hexdigest()}")
    except (OSError, ValueError) as exc:
        report.check("config", False, f"{config_path}: {exc}")

    # 2. family
    if hf is not None:
        architectures = hf.get("architectures")
        architecture = architectures[0] if isinstance(architectures, list) and architectures else None
        try:
            if args.model_family:
                spec = spec_for(ModelFamily(args.model_family))
                if architecture not in spec.hf_architectures:
                    raise ValueError(f"--model-family {spec.family} expects {spec.hf_architectures}, config has {architecture!r}")
            else:
                spec = resolve_family(hf)
            report.check("family", True, f"{spec.family} (architecture {architecture})")
        except ValueError as exc:
            spec = None
            report.check("family", False, str(exc))
    else:
        report.check("family", False, "skipped: config did not parse")

    # 3-5. precision, kernels, memory
    if spec is not None and hf is not None:
        min_gpus = _model_checks(report, spec, hf, args, platform, layout, hbm_gb)
    else:
        for name in ("precision", "kernels", "memory"):
            report.check(name, False, "skipped: family unresolved")

    # 6. prerequisites (independent of the config verdict)
    _prerequisites(report, directory, spec, layout, min_gpus)
    report.check("prerequisites", not report.missing, f"{len(report.missing)} missing" if report.missing else "all present")
    out("MISSING: " + ("; ".join(report.missing) if report.missing else "none"))
    if report.first_failure is not None and report.first_failure != "prerequisites":
        out(f"DRY-RUN: CONFIG FAIL — {report.first_failure}")
        return 1
    out("DRY-RUN: CONFIG OK")
    return 2 if report.missing else 0


def _model_checks(
    report: _Report, spec: ModelSpec, hf: dict, args: ServerArgs, platform: str, layout: Layout, hbm_gb: float | None
) -> int | None:
    """Precision, kernels and memory. Returns the GPU count this model needs, when known."""
    from deepinfer.platform import platform_facts, resolve_cache, resolve_kernels, resolve_precision

    common = dict(max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_memory_utilization, hbm_gb=hbm_gb)
    if spec.family == ModelFamily.DEEPSEEK_V4_1:
        from deepinfer.platform import build_profile

        facts = platform_facts(platform)
        expert_dtype = None if facts.has("fp4_mma") else os.environ.get("DEEPINFER_SM90_EXPERT_DTYPE")
        try:
            profile = build_profile(platform, spec.family.value, hf, expert_dtype=expert_dtype)
            precision, cache = profile.precision, profile.cache
            report.check("precision", True, _describe(precision) + f", main_kv={cache.main_kv}")
            source = ""
        except ValueError as exc:  # includes MissingCapability
            report.check("precision", False, f"{type(exc).__name__}: {exc}")
            precision = resolve_precision(facts, spec.family.value, None, expert_dtype=expert_dtype)
            cache = resolve_cache(facts, spec.family.value, hf, precision)
            source = " [platform-default precision; checkpoint precision failed]"
        try:
            kernels = resolve_kernels(facts, spec.family.value, precision)
            per_node = max(1, layout.gpus // layout.nnodes)
            line = _kernel_line(kernels, {"mma": precision.mma, "within_nvl": layout.ep <= per_node})
            report.check("kernels", True, line + source)
        except ValueError as exc:
            report.check("kernels", False, f"{type(exc).__name__}: {exc}")

        def estimate(lay: Layout) -> MemoryEstimate:
            return v41_memory(hf, precision, cache.main_kv, lay, **common)
    else:
        from superinfer.models.ports.h200 import precision_for, profile_for

        try:
            precision = precision_for(spec.family, hf, platform)
            report.check("precision", True, _describe(precision))
        except ValueError as exc:
            report.check("precision", False, f"{type(exc).__name__}: {exc}")
            for name in ("kernels", "memory"):
                report.check(name, False, "skipped: precision unresolved")
            return None
        try:
            profile = profile_for(spec.family, expert_parallel=layout.ep > 1)
            facts = platform_facts(platform)
            resolve_kernels(facts, spec.family.value, None)  # every role must survive static filtering
            roles = ", ".join(f"{c.probe_key}={c.implementation}" + (f"|{c.fallback}" if c.fallback else "") for c in profile.kernels)
            report.check("kernels", True, f"{len(profile.kernels)} roles: {roles}")
        except ValueError as exc:
            report.check("kernels", False, f"{type(exc).__name__}: {exc}")
            return None

        def estimate(lay: Layout) -> MemoryEstimate:
            return port_memory(spec.family, hf, precision, profile.kv_dtype, profile.max_context, lay, **common)

    try:
        memory = estimate(layout)
    except (KeyError, TypeError, ValueError) as exc:
        report.check("memory", False, f"config field {exc} unusable for the estimate")
        return None
    report.check("memory", True, f"estimated from config fields for dp={layout.dp} ep={layout.ep} cp={layout.cp} "
                                 f"({layout.gpus} GPUs, max_num_seqs={args.max_num_seqs})")
    _print_memory(report, memory, args.gpu_memory_utilization, hbm_gb, layout)
    if memory.fits is None:
        report.missing.append(f"HBM capacity fact for {platform} (docs/ records H200 only)")
        return None
    needed = None
    if not memory.fits:
        ep = smallest_fitting_ep(estimate, layout)
        needed = ep
        if ep:
            hint = f"smallest fitting --ep is {ep}"
        else:
            widest = estimate(Layout(EP_CANDIDATES[-1] // layout.cp, EP_CANDIDATES[-1], layout.cp, layout.nnodes))
            hint = (f"no --ep up to {EP_CANDIDATES[-1]} fits: at ep {EP_CANDIDATES[-1]} weights alone are "
                    f"{_gb(widest.weight_bytes_per_gpu)} GB/GPU, replicated on every DP rank")
        report.missing.append(f"HBM: {_gb(memory.weight_bytes_per_gpu + memory.kv_bytes_per_gpu)} GB/GPU exceeds "
                              f"{_gb(memory.budget_bytes)} GB/GPU at {layout.gpus} GPUs ({hint})")
    if spec.family != ModelFamily.DEEPSEEK_V4_1:
        needed = max(needed or 0, profile.min_gpus)
    return needed


def _describe(precision: Any) -> str:
    load = f"dequant-on-load from {precision.source_expert_dtype}" if precision.dequant_on_load else f"stored {precision.source_expert_dtype}"
    return (f"experts={precision.expert_dtype} ({load}), block={precision.weight_block[0]}x{precision.weight_block[1]}, "
            f"granularity={precision.granularity}, scales={precision.source_scale}"
            f"{' packed' if precision.packed_scales else ''}, index={precision.index_dtype}, mma={precision.mma}")


def _prerequisites(report: _Report, directory: Path, spec: ModelSpec | None, layout: Layout, needed: int | None) -> None:
    """Everything else needed to serve, checked by listing files and finding (never importing) packages."""
    try:
        names = {entry.name for entry in directory.iterdir()} if directory.is_dir() else set()
    except OSError:
        names = set()
    if not any(name.endswith(".safetensors") for name in names):
        report.missing.append(f"*.safetensors in {directory}")
    if "model.safetensors.index.json" not in names:
        report.missing.append("model.safetensors.index.json")
    if "tokenizer.json" not in names:
        report.missing.append("tokenizer.json")
    for package in KERNEL_PACKAGES:
        try:
            found = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            report.missing.append(f"python package {package}")
    if spec is not None and spec.engine_architecture is None:
        report.missing.append(f"{spec.family} runtime factory (superinfer/models/ports/worker.py; engine_architecture is None)")
    if needed is not None and layout.gpus < needed:
        report.missing.append(f"GPUs: layout has {layout.gpus}, {spec.family if spec else 'model'} needs ≥ {needed}")


def main(argv: Sequence[str] | None = None, out: Callable[[str], None] = print) -> int:
    """Parse the server's own flags (`--dry-run` implied) and run the dry-run; returns the exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    ns = parser.parse_args(argv)
    args = parse_args(argv)
    if args.engine != "deepinfer":
        parser.error("--dry-run is only valid with --engine deepinfer")
    return run(args, ns.platform, out)

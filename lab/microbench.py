"""Which implementation of a V4.1 kernel role is fastest on H200: `lab/microbench.py --role <role>`.

    lab/microbench.py --role attention --impl flashinfer,flashmla,current      # on the node (SM90)
    lab/microbench.py --role attention --impl current --dry-run                # no device: every number is `-`

Every implementation of a role runs on the same inputs over the role's shape grid from `superinfer.bench.shapes`
(derived from `--model DIR/config.json`; nothing here invents a dimension). Per (shape, implementation):

- p50 / p95 latency in µs: CUDA events around each eager call after `--warmup` calls (host launch cost included);
- achieved HBM bandwidth as a fraction of the H200 peak (`H200_HBM_BYTES_S`), from the bytes the math must move
  (the role's `bytes` formula below; a lower bound on real traffic);
- TFLOP/s for compute-bound roles, from the role's `flops` formula;
- CUDA kernels launched per call, counted with `torch.profiler` over `PROFILE_CALLS` calls.

Then one line `WINNER <role> <impl> <delta-vs-current>%`: the implementation with the lowest geometric-mean p50 over
the shapes every compared implementation measured, and its p50 change against `current` (negative is faster).
`current` is what the SM90 profile resolves for the role in this process (`deepinfer.platform.build_profile` with the
detected build capabilities; in `--dry-run`, the table without build capabilities).

A real run writes `<out>/microbench-<role>-<utc>-<sha7>/` with `records.jsonl` and `summary.json` keyed like
`lab/run.py`'s, so `lab/compare.py` pairs two runs (by shape point and implementation) and `lab/report.py` renders one.
`--dry-run` writes nothing and never fabricates a value: an unmeasured field is `-`, an unmeasured winner `pending`.

Exit codes: 0 every requested implementation measured every shape, 1 some measurement failed or is missing,
3 refused (dirty tree, unknown role/implementation, no device, wrong device).
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script: import from the repo root, not from lab/
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import hashlib
import json
import math
import socket
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, TextIO

from lab.run import EMPTY_MEASUREMENT, RECORDS, SUMMARY, DirtyTree, git_state
from superinfer.bench import shapes as S

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO / "tests/server/models/checkpoints/deepseek_v4_1"
FAMILY = "deepseek_v4_1"
H200_HBM_BYTES_S = 4.8e12  # H200 SXM HBM3e peak, NVIDIA datasheet
PAGE = 64  # compressed-KV page of the SM90 decode path (superinfer.bench.kernels.PAGE, DeepGEMM block_kv 64)
KV_RECORD = 528  # V4.1 FP8 KV record: 512 E4M3 + 16 UE8M0 exponents
INDEX_KEY = 4  # FP32 per-token index-key scale, beside the FP8 key
PROFILE_CALLS = 5
EXIT_OK, EXIT_FAIL, EXIT_REFUSED = 0, 1, 3


class Refused(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Case:
    """One shape point: what `lab/compare.py` pairs on, and the work it implies."""

    point: dict[str, Any]
    bytes: int  # HBM bytes the math must read and write
    flops: int | None  # None for roles that are not compute-bound


@dataclass(frozen=True, slots=True)
class Impl:
    name: str
    kernel: str | None  # the deepinfer/kernels.toml option this is, None when the table does not list it
    source: str  # the entry point the harness calls
    build: Callable[[Any, dict[str, Any]], Callable[[], Any]] | None  # (torch, inputs) -> one call; None: not ported
    missing: str = ""  # why `build` is None


@dataclass(frozen=True, slots=True)
class Role:
    name: str
    shape_source: str  # where the shapes come from, or why there are none
    cases: Callable[[dict[str, Any]], list[Case]] | None
    inputs: Callable[[Any, dict[str, Any], int], dict[str, Any]] | None  # (torch, point, seed) -> shared inputs
    impls: tuple[Impl, ...] = ()
    facts: dict[str, Any] = field(default_factory=dict)  # call facts `current` resolves with
    compute_bound: bool = False
    note: str = ""


# ---- shapes: the role grids of superinfer.bench.shapes -----------------------------------------------------


def _attention_cases(cfg: dict[str, Any]) -> list[Case]:
    att = S.attention_shape(cfg)
    heads, dim = att.heads.value, att.head_dim.value
    cases = []
    for context in S.ATTENTION_CONTEXT:
        for batch in S.ATTENTION_BATCH:
            topk = min(att.topk.value, context)
            point = {"batch": batch, "context": context, "heads": heads, "head_dim": dim, "topk": topk, "page_size": PAGE}
            cases.append(Case(point, batch * (topk * (KV_RECORD + 4) + 2 * heads * dim * 2), 4 * batch * heads * topk * dim))
    return cases


def _indexer_cases(cfg: dict[str, Any]) -> list[Case]:
    """The M3 grid; `context` columns are scored per row (dense, or every block as a candidate)."""
    idx = S.indexer_shape(cfg)
    heads, dim = idx.heads.value, idx.head_dim.value
    cases = []
    for context in S.INDEXER_CONTEXT:
        for batch in S.INDEXER_BATCH:
            point = {"batch": batch, "context": context, "heads": heads, "head_dim": dim, "page_size": PAGE}
            moved = batch * (context * (dim + INDEX_KEY) + heads * (dim + 4) + context * 4)
            cases.append(Case(point, moved, 2 * batch * heads * context * dim))
    return cases


def _topk_cases(cfg: dict[str, Any]) -> list[Case]:
    idx = S.indexer_shape(cfg)
    cases = []
    for context in S.INDEXER_CONTEXT:
        for batch in S.INDEXER_BATCH:
            k = min(idx.topk.value, context)
            point = {"batch": batch, "context": context, "k": k, "page_size": PAGE}
            cases.append(Case(point, batch * (context * 4 + context // PAGE * 4 + k * 4), None))
    return cases


# ---- inputs: one set per shape point, shared by every implementation of the role ------------------------------


def _gen(torch, seed: int, salt: int):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed * 1_000_003 + salt)
    return g


def _randn(torch, shape, seed: int, salt: int, dtype, scale: float = 1.0):
    return (torch.randn(shape, generator=_gen(torch, seed, salt)) * scale).to(device="cuda", dtype=dtype)


def _attention_inputs(torch, p: dict[str, Any], seed: int) -> dict[str, Any]:
    from superinfer.bench.kernels import v41_kv_records

    batch, context, heads, dim, topk = p["batch"], p["context"], p["heads"], p["head_dim"], p["topk"]
    q = _randn(torch, (batch, heads, dim), seed, 0, torch.bfloat16)
    kv = _randn(torch, (batch * context, dim), seed, 1, torch.bfloat16)
    g = _gen(torch, seed, 3)
    picks = torch.stack([torch.randperm(context, generator=g)[:topk] + b * context for b in range(batch)])
    cache, _ = v41_kv_records(torch, kv)
    return {"q": q, "cache": cache, "indices": picks.to(device="cuda", dtype=torch.int32),
            "sink": _randn(torch, (heads,), seed, 2, torch.float32), "scale": dim ** -0.5, "head_dim": dim}


def _index_quantize(torch, x, dim: int):
    from superinfer.bench.kernels import quantize_rows

    return quantize_rows(torch, x, dim, power_of_two=False)


def _indexer_inputs(torch, p: dict[str, Any], seed: int) -> dict[str, Any]:
    """FP8 non-MX index operands (the M3 contract): per-token FP32 key scale, the query scale folded into the weights.
    The keys sit in `[pages, PAGE, dim]` FP8 + `[pages, PAGE]` FP32 views of one DeepGEMM fused page buffer."""
    batch, context, heads, dim = p["batch"], p["context"], p["heads"], p["head_dim"]
    if context % PAGE:
        raise ValueError(f"context {context} is not a whole number of {PAGE}-token pages")
    q = _randn(torch, (batch, heads, dim), seed, 0, torch.bfloat16)
    k = _randn(torch, (batch * context, dim), seed, 1, torch.bfloat16)
    w = _randn(torch, (batch, heads), seed, 2, torch.float32, scale=heads ** -0.5)
    q8, q_sf = _index_quantize(torch, q, dim)
    k8, k_sf = _index_quantize(torch, k, dim)
    pages, per_row = batch * context // PAGE, context // PAGE
    raw = torch.empty((pages, PAGE * (dim + INDEX_KEY)), dtype=torch.uint8, device="cuda")
    data = raw[:, :PAGE * dim].view(pages, PAGE, dim).view(torch.float8_e4m3fn)
    sf = raw[:, PAGE * dim:].view(pages, PAGE, INDEX_KEY).view(torch.float32).view(pages, PAGE)
    data.copy_(k8.view(pages, PAGE, dim))
    sf.copy_(k_sf.view(pages, PAGE))
    starts = torch.arange(batch, device="cuda", dtype=torch.int32) * context
    return {"q8": q8, "weights": (w * q_sf[..., 0]).contiguous(), "keys": k8, "key_sf": k_sf.reshape(-1).contiguous(),
            "raw": raw, "pages": data, "page_sf": sf, "context": context, "dim": dim,
            "starts": starts, "ends": starts + context, "lengths": torch.full((batch,), context, dtype=torch.int32, device="cuda"),
            "block_table": torch.arange(pages, device="cuda", dtype=torch.int32).view(batch, per_row),
            "blocks": torch.arange(per_row, device="cuda", dtype=torch.int32)[None, :].expand(batch, -1).contiguous()}


def _topk_inputs(torch, p: dict[str, Any], seed: int) -> dict[str, Any]:
    batch, context = p["batch"], p["context"]
    g = _gen(torch, seed, 0)
    scores = (torch.randperm(batch * context, generator=g).float() / (batch * context)).view(batch, context)
    blocks = context // PAGE
    tables = torch.stack([torch.randperm(4 * blocks, generator=g)[:blocks] for _ in range(batch)]).int()
    return {"scores": scores.cuda(), "k": p["k"], "ends": torch.full((batch,), context, dtype=torch.int32, device="cuda"),
            "tables": tables.cuda()}


# ---- implementations ------------------------------------------------------------------------------------------


def _attention_backend(torch):
    from superinfer.bench.kernels import _sm90_attention_backend

    return _sm90_attention_backend(type("Ctx", (), {"torch": torch})())


def _attention_torch(torch, x):
    backend = _attention_backend(torch)
    return lambda: backend.torch_sparse_decode(x["q"], x["cache"], x["indices"], x["scale"], x["sink"], head_dim_v=x["head_dim"])


def _attention_flashinfer(torch, x):
    from flashinfer.mla import BatchMLAPagedAttentionWrapper, MLAPlanMetadata

    backend = _attention_backend(torch)
    # The module imports these only when its profile resolved flashinfer; the pinned profile may not have.
    backend.BatchMLAPagedAttentionWrapper, backend.MLAPlanMetadata = BatchMLAPagedAttentionWrapper, MLAPlanMetadata
    return lambda: backend.flashinfer_sparse_decode(x["q"], x["cache"], x["indices"], x["scale"], x["sink"], head_dim_v=x["head_dim"])


def _attention_flashmla(torch, x):
    import flash_mla

    # TODO(h200): confirm FlashMLA's SM90 sparse decode reads V4.1 528-byte records; DeepInfer calls it on SM100 only.
    sched = flash_mla.get_mla_metadata()[0]
    q = x["q"].unsqueeze(1)
    return lambda: flash_mla.flash_mla_with_kvcache(
        q=q, k_cache=x["cache"], block_table=None, cache_seqlens=None, head_dim_v=x["head_dim"], tile_scheduler_metadata=sched,
        softmax_scale=x["scale"], causal=False, is_fp8_kvcache=True, indices=x["indices"].unsqueeze(1), attn_sink=x["sink"])


def _index_deep_gemm(torch, x):
    import deep_gemm

    # TODO(h200): confirm fp8_fp4_mqa_logits output layout [B, max_seqlen_k] relative to ks on SM90 (as M3).
    return lambda: deep_gemm.fp8_fp4_mqa_logits((x["q8"], None), (x["keys"], x["key_sf"]), x["weights"], x["starts"], x["ends"],
                                                max_seqlen_k=x["context"])


def _candidate(fn_loader, paged: bool):
    def build(torch, x):
        fn = fn_loader()
        kv = (x["pages"], x["page_sf"]) if paged else (x["keys"], x["key_sf"])
        zeros = torch.zeros_like(x["lengths"])
        starts, ends = (zeros, x["lengths"]) if paged else (x["starts"], x["ends"])
        extra = {"block_table": x["block_table"]} if paged else {}
        return lambda: fn(x["q8"], kv, x["weights"], x["blocks"], PAGE, starts, ends, **extra)

    return build


def _triton_candidate():
    from superinfer.kernels.indexer.triton_mqa import triton_candidate_mqa_logits

    return triton_candidate_mqa_logits


def _triton_paged():
    from superinfer.kernels.indexer.paged_decode import triton_paged_mqa_logits

    return triton_paged_mqa_logits


def _engine_candidate():
    from superinfer.kernels.indexer.reference import engine_candidate_mqa_logits

    return engine_candidate_mqa_logits()


def _decode_deep_gemm(torch, x):
    import deep_gemm

    batch, pages = x["q8"].shape[0], x["raw"].shape[0]
    cache = x["raw"].view(pages, PAGE, 1, x["dim"] + INDEX_KEY)
    lens = x["lengths"].unsqueeze(1)
    schedule = deep_gemm.get_paged_mqa_logits_metadata(lens, PAGE, deep_gemm.get_num_sms())  # outside the timer, as the engine
    q = (x["q8"].unsqueeze(1), None)
    # TODO(h200): confirm the fused page layout (FP8 block, then the page's FP32 scales) against index_attn's kv_cache.
    return lambda: deep_gemm.fp8_fp4_paged_mqa_logits(q, cache, x["weights"], lens, x["block_table"], schedule, x["context"])


def _topk_triton(torch, x):
    from superinfer.kernels.fused.topk import topk_remap

    return lambda: topk_remap(x["scores"], x["k"], x["ends"], x["tables"], PAGE)


def _topk_chain(torch, x):
    from deep_select.interface import topk

    _attention_backend(torch)  # pins the SM90 profile before the TileLang ops import
    from deepinfer.model_executor.layers.tilelang_ops.flash_mla_utils import convert_kv_index

    def call():
        ids = topk(x["scores"], x["k"], sorted=False, end=x["ends"], indices_type=torch.int32, sorted_index=True,
                   idx_oob_fill_value=-1, return_value=False)[1]
        convert_kv_index(ids.unsqueeze(1), PAGE, x["ends"].unsqueeze(1), x["tables"])
        return ids

    return call


def _not_ported(name: str, kernel: str | None, source: str, why: str) -> Impl:
    return Impl(name, kernel, source, None, why)


_NO_SHAPES = "no shape grid in superinfer/bench/shapes.py for this role"
_NO_ADAPTER = "no microbench adapter yet; add Impl entries here when the role is ported"

ROLES: dict[str, Role] = {r.name: r for r in (
    Role("attention", "shapes.attention_shape x ATTENTION_BATCH x ATTENTION_CONTEXT", _attention_cases, _attention_inputs, (
        Impl("torch", "torch_sparse_attention", "attention_backend.torch_sparse_decode", _attention_torch),
        Impl("flashinfer", "flashinfer_mla_sparse_sm90", "attention_backend.flashinfer_sparse_decode (flashinfer.mla FA3)",
             _attention_flashinfer),
        Impl("flashmla", None, "flash_mla.flash_mla_with_kvcache (sparse, FP8 KV)", _attention_flashmla),
    ), compute_bound=True),
    Role("moe", _NO_SHAPES + " beyond the M1 expert GEMMs", None, None, (
        _not_ported("m_grouped_fp8_fp4", "m_grouped_fp8_fp4_gemm_nt_contiguous", "deep_gemm", _NO_ADAPTER),
        _not_ported("m_grouped_bf16", "m_grouped_bf16_gemm_nt_contiguous", "deep_gemm", _NO_ADAPTER),
    ), facts={"mma": "fp8xfp8", "within_nvl": True}, compute_bound=True, note="routed-expert GEMM shapes exist (M1), routing load does not"),
    Role("gate", "shapes.low_m_shapes moe.gate exists, but not the top-k half", None, None, (
        _not_ported("bf16_gemm_topk", "bf16_gemm_nt+moe_topk_gate", "deep_gemm.bf16_gemm_nt + moe_topk_gate", _NO_ADAPTER),
    )),
    Role("mhc", _NO_SHAPES, None, None, (_not_ported("tile_kernels", "tile_kernels.mhc", "tile_kernels.mhc", _NO_ADAPTER),)),
    Role("index", "shapes.indexer_shape x INDEXER_BATCH x INDEXER_CONTEXT", _indexer_cases, _indexer_inputs, (
        Impl("deep_gemm", "fp8_fp4_mqa_logits(non-MX)", "deep_gemm.fp8_fp4_mqa_logits", _index_deep_gemm),
    ), compute_bound=True),
    Role("candidate_index", "shapes.indexer_shape x INDEXER_BATCH x INDEXER_CONTEXT (every 64-token block a candidate)",
         _indexer_cases, _indexer_inputs, (
             Impl("triton", "triton_candidate_mqa_logits", "superinfer.kernels.indexer.triton_mqa.triton_candidate_mqa_logits",
                  _candidate(_triton_candidate, paged=False)),
             Impl("torch", "torch_candidate_mqa_logits", "index_attn.torch_candidate_mqa_logits (engine source)",
                  _candidate(_engine_candidate, paged=False)),
         ), compute_bound=True),
    Role("decode_index", "shapes.indexer_shape x INDEXER_BATCH x INDEXER_CONTEXT (paged, page 64, dense)",
         _indexer_cases, _indexer_inputs, (
             Impl("deep_gemm", "fp8_fp4_paged_mqa_logits", "deep_gemm.fp8_fp4_paged_mqa_logits", _decode_deep_gemm),
             Impl("triton", "triton_paged_mqa_logits", "superinfer.kernels.indexer.paged_decode.triton_paged_mqa_logits",
                  _candidate(_triton_paged, paged=True)),
             Impl("torch", "torch_candidate_mqa_logits", "index_attn.torch_candidate_mqa_logits (engine source)",
                  _candidate(_engine_candidate, paged=True)),
         ), facts={"page_size": PAGE, "candidates": False}, compute_bound=True),
    Role("absorb_einsum", "shapes.low_m_shapes attn.wv_group is the BF16 GEMM, not the FP8 einsum", None, None, (
        _not_ported("deep_gemm", "fp8_einsum_bf16_out", "deep_gemm.fp8_einsum", _NO_ADAPTER),
    ), compute_bound=True),
    Role("rope_cast", _NO_SHAPES, None, None, (
        _not_ported("triton", "triton_rope_cast", "superinfer.kernels.fused.rope_cast.norm_rope_cast", _NO_ADAPTER),
        _not_ported("chain", "rotary+per_token_cast", "tile_kernels apply_rotary + per_token_cast", _NO_ADAPTER),
    )),
    Role("index_topk", "shapes.indexer_shape topk over INDEXER_BATCH x INDEXER_CONTEXT logits", _topk_cases, _topk_inputs, (
        Impl("triton", "triton_topk_remap", "superinfer.kernels.fused.topk.topk_remap", _topk_triton),
        Impl("chain", "topk+convert_kv_index", "deep_select.topk + flash_mla_utils.convert_kv_index", _topk_chain),
    ), facts={"candidates": False}),
)}


# ---- resolution of `current` and of the requested implementations ----------------------------------------------


def resolve_current(role: Role, detect: bool) -> tuple[str, str]:
    """(kernel the SM90 profile selects for the role, the capabilities it resolved with)."""
    from deepinfer.platform import build_profile, detect_capabilities, platform_facts

    caps = detect_capabilities(platform_facts("sm90")) if detect else None
    profile = build_profile("sm90", capabilities=caps)
    label = ",".join(sorted(caps)) if caps is not None else "table row only (no build capabilities)"
    return profile.kernels.select(role.name, **role.facts), label


def select_impls(role: Role, requested: Sequence[str], current_kernel: str) -> list[tuple[Impl | None, bool, str]]:
    """[(impl or None, is current, label)] in request order, `current` folded into the impl it names."""
    by_name = {i.name: i for i in role.impls}
    current = next((i for i in role.impls if i.kernel == current_kernel), None)
    out: list[tuple[Impl | None, bool, str]] = []
    for name in requested or [*by_name, "current"]:
        if name == "current":
            impl = current
        elif name in by_name:
            impl = by_name[name]
        else:
            raise Refused(f"role {role.name}: unknown implementation {name!r}; known: {', '.join([*by_name, 'current'])}")
        if any(seen is impl and impl is not None for seen, _, _ in out):
            continue
        label = impl.name if impl is not None else f"current={current_kernel}"
        out.append((impl, impl is current, label))
    return out


# ---- measurement -------------------------------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float:
    from superinfer.bench.serve import percentile

    return percentile(values, q)


def _launches(torch, fn: Callable[[], Any]) -> float:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(PROFILE_CALLS):
            fn()
        torch.cuda.synchronize()
    kernels = [e for e in prof.events() if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA
               and "memcpy" not in e.name.lower() and "memset" not in e.name.lower()]
    return len(kernels) / PROFILE_CALLS


def measure(torch, fn: Callable[[], Any], reps: int, warmup: int) -> dict[str, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1e3)  # ms -> µs
    tensor = out[0] if isinstance(out, tuple) else out
    finite = bool(tensor.float().isfinite().all().item()) if tensor.is_floating_point() else True
    has_nan = bool(tensor.float().isnan().any().item()) if tensor.is_floating_point() else False
    return {"p50_us": statistics.median(samples), "p95_us": _percentile(samples, 95), "launches": _launches(torch, fn),
            "finite": finite, "has_nan": has_nan}


def derived(case: Case, p50_us: float | None, compute_bound: bool) -> dict[str, float | None]:
    if p50_us is None or p50_us <= 0:
        return {"bytes_per_s": None, "hbm_fraction": None, "tflops": None}
    seconds = p50_us * 1e-6
    return {"bytes_per_s": case.bytes / seconds, "hbm_fraction": case.bytes / seconds / H200_HBM_BYTES_S,
            "tflops": case.flops / seconds / 1e12 if compute_bound and case.flops else None}


def winner(rows: Sequence[dict[str, Any]], labels: Sequence[str], current: str | None) -> tuple[str | None, float | None]:
    """Lowest geometric-mean p50 over the shapes every label measured; its change vs `current` in percent."""
    by_case: dict[int, dict[str, float]] = {}
    for r in rows:
        if r["p50_us"] is not None:
            by_case.setdefault(r["case"], {})[r["label"]] = r["p50_us"]
    complete = [v for v in by_case.values() if all(label in v for label in labels)]
    if not complete or not labels:
        return None, None
    geo = {label: math.exp(statistics.fmean(math.log(v[label]) for v in complete)) for label in labels}
    best = min(geo, key=geo.get)
    delta = (geo[best] / geo[current] - 1) * 100 if current in geo else None
    return best, delta


# ---- output ------------------------------------------------------------------------------------------------------


def _cell(value: Any, fmt: str) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return format(value, fmt)


def render(role: Role, rows: Sequence[dict[str, Any]], current_kernel: str, caps: str, best: str | None, delta: float | None,
           dry_run: bool) -> str:
    lines = [f"ROLE {role.name}  shapes: {role.shape_source}" + ("  DRY RUN: nothing measured" if dry_run else ""),
             f"  current: {current_kernel} (sm90 profile; capabilities: {caps})"]
    if role.note:
        lines.append(f"  note: {role.note}")
    lines += ["", f"  {'case':>4}  {'shape':<56} {'impl':<18} {'kernel':<34} {'p50_us':>9} {'p95_us':>9} {'hbm_frac':>8} "
                  f"{'TFLOP/s':>8} {'launches':>8}  status"]
    for r in rows:
        shape = " ".join(f"{k}={v}" for k, v in r["point"].items() if k != "page_size") if r["point"] else "-"
        lines.append(f"  {_cell(r['case'], 'd'):>4}  {shape:<56} {r['label'] + (' *' if r['current'] else ''):<18} "
                     f"{r['kernel'] or '-':<34} {_cell(r['p50_us'], '.1f'):>9} {_cell(r['p95_us'], '.1f'):>9} "
                     f"{_cell(r['hbm_fraction'], '.3f'):>8} {_cell(r['tflops'], '.1f'):>8} {_cell(r['launches'], '.1f'):>8}  {r['status']}")
    lines += ["  (* = current)", "",
              f"WINNER {role.name} {best or 'pending'} {_cell(delta, '+.1f') + '%' if delta is not None else '-'}"]
    return "\n".join(lines)


def _row(case_index: int | None, case: Case | None, impl: Impl | None, label: str, is_current: bool, status: str,
         m: dict[str, Any] | None, compute_bound: bool) -> dict[str, Any]:
    m = m or {}
    d = derived(case, m.get("p50_us"), compute_bound) if case is not None else derived(Case({}, 0, None), None, False)
    return {"case": case_index, "point": case.point if case else {}, "label": label, "current": is_current,
            "kernel": impl.kernel if impl else None, "source": impl.source if impl else None, "status": status,
            "p50_us": m.get("p50_us"), "p95_us": m.get("p95_us"), "launches": m.get("launches"),
            "finite": m.get("finite"), "has_nan": m.get("has_nan"), **d}


def _record(common: dict[str, Any], index: int, row: dict[str, Any], case: Case | None, seed: int) -> dict[str, Any]:
    us = lambda v: None if v is None else v / 1e3  # noqa: E731
    metrics = {k: row[k] for k in ("p50_us", "p95_us", "bytes_per_s", "hbm_fraction", "tflops", "launches") if row[k] is not None}
    ok = row["status"] == "ok"
    return {**common, **EMPTY_MEASUREMENT, "index": index, "seed": seed, "point": row["point"], "repetition": 0,
            "candidate": row["label"], "latency_p50_ms": us(row["p50_us"]), "latency_p95_ms": us(row["p95_us"]),
            "metrics": {**metrics, "latency_p50_us": row["p50_us"], "latency_p95_us": row["p95_us"]} if ok else {},
            "finite": row["finite"], "has_nan": row["has_nan"],
            "detail": {"kernel": row["kernel"], "source": row["source"], "current": row["current"],
                       "bytes": case.bytes if case else None, "flops": case.flops if case else None,
                       "timing": "eager, CUDA events per call"},
            "status": "ok" if ok else "error", "error": None if ok else row["status"]}


# ---- CLI ---------------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lab/microbench.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--role", required=True, help=f"one of: {', '.join(ROLES)}")
    p.add_argument("--impl", default="", help="comma-separated implementations, `current` for the profile's choice (default: all)")
    p.add_argument("--shapes", default="", help="comma-separated case indices of the role's shapes.py grid (default: all)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="checkpoint directory whose config.json sizes the shapes")
    p.add_argument("--dry-run", action="store_true", help="no device: print the plan with every numeric field `-`")
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=20.0, help="wall-clock cap; remaining measurements are marked skipped")
    p.add_argument("--out", type=Path, default=REPO / "lab" / "runs", help="parent of the run directory (real runs only)")
    p.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (recorded as git_dirty)")
    p.add_argument("--allow-arch", action="store_true", help="run on a non-SM90 GPU (labelled with its arch)")
    return p


def _cases(role: Role, model: Path, chosen: str) -> list[tuple[int, Case]]:
    cases = list(enumerate(role.cases(S.load_config(model)))) if role.cases else []
    if not chosen:
        return cases
    wanted = {int(i) for i in chosen.split(",")}
    if unknown := wanted - {i for i, _ in cases}:
        raise Refused(f"role {role.name}: no shape case {sorted(unknown)}; the grid has {len(cases)}")
    return [(i, c) for i, c in cases if i in wanted]


def _device(torch, allow_arch: bool) -> str:
    if not torch.cuda.is_available():
        raise Refused("no CUDA device; pass --dry-run to print the plan without one")
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm{major}{minor}"
    if (major, minor) != (9, 0) and not allow_arch:
        raise Refused(f"device is {arch}, not sm90; pass --allow-arch to run anyway (labelled {arch})")
    return arch


def main(argv: Sequence[str] | None = None, stdout: TextIO = sys.stdout) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.role not in ROLES:
            raise Refused(f"unknown role {args.role!r}; V4.1 roles: {', '.join(ROLES)}")
        role = ROLES[args.role]
        cases = _cases(role, args.model, args.shapes)
        sha, dirty = git_state(REPO)
        if dirty and not args.dry_run and not args.allow_dirty:
            raise DirtyTree(f"git tree is dirty ({len(dirty)} paths, first: {dirty[0].strip()!r}); commit, or pass --allow-dirty")
        torch = arch = None
        if not args.dry_run:
            import torch

            arch = _device(torch, args.allow_arch)
        current_kernel, caps = resolve_current(role, detect=not args.dry_run)
        chosen = select_impls(role, [n for n in args.impl.split(",") if n], current_kernel)
    except (Refused, DirtyTree, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=stdout)
        return EXIT_REFUSED

    rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for case_index, case in cases or [(None, None)]:
        inputs, input_error = None, None
        if not args.dry_run and case is not None and role.inputs is not None and any(i and i.build for i, _, _ in chosen):
            try:
                inputs = role.inputs(torch, case.point, args.seed)
            except Exception as exc:  # noqa: BLE001 - recorded per row, never hidden
                input_error = f"error: inputs: {type(exc).__name__}: {exc}"
        for impl, is_current, label in chosen:
            m, status = None, "ok"
            if case is None:
                status = role.shape_source
            elif impl is None:
                status = f"missing: the profile's kernel {current_kernel} has no implementation here"
            elif impl.build is None:
                status = f"missing: {impl.missing}"
            elif args.dry_run:
                status = "dry-run"
            elif input_error:
                status = input_error
            elif (time.monotonic() - t0) / 60 > args.max_minutes:
                status = f"skipped: wall clock past {args.max_minutes:g} min"
            else:
                try:
                    m = measure(torch, impl.build(torch, inputs), args.reps, args.warmup)
                except Exception as exc:  # noqa: BLE001 - an unavailable package or a kernel error is a row status
                    status = f"error: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"[:160]
                if m is not None and (m["has_nan"] or not m["finite"]):
                    status = "error: non-finite output"
            rows.append(_row(case_index, case, impl, label, is_current, status, m, role.compute_bound))
        del inputs
    labels = [label for _, _, label in chosen]
    current_label = next((label for _, c, label in chosen if c), None)
    best, delta = winner(rows, labels, current_label)
    print(render(role, rows, current_kernel, caps, best, delta, args.dry_run), file=stdout)
    complete = bool(cases) and all(r["status"] == "ok" for r in rows)
    if args.dry_run:
        return EXIT_OK if all(r["status"] == "dry-run" for r in rows) else EXIT_FAIL
    run_dir = write_run(args, role, cases, chosen, rows, sha, dirty, arch, current_kernel, caps, best, delta,
                        (time.monotonic() - t0) / 60)
    print(f"  artifacts: {run_dir / RECORDS}  {run_dir / SUMMARY}", file=stdout)
    return EXIT_OK if complete else EXIT_FAIL


def write_run(args, role: Role, cases, chosen, rows, sha: str, dirty: list[str], arch: str | None, current_kernel: str,
              caps: str, best: str | None, delta: float | None, minutes: float) -> Path:
    """`records.jsonl` + `summary.json` with lab/run.py's keys, so lab/compare.py and lab/report.py read the run."""
    from lab import rules as R
    from lab.config import Rule

    now = datetime.now(UTC)
    name = f"microbench-{role.name}"
    run_dir = args.out / f"{name}-{now.strftime('%Y%m%dT%H%M%SZ')}-{sha[:7]}"
    n = 1
    while run_dir.exists():
        n += 1
        run_dir = run_dir.with_name(f"{run_dir.name.split('.')[0]}.{n}")
    run_dir.mkdir(parents=True)
    plan = {"role": role.name, "impls": [label for _, _, label in chosen], "cases": [c.point for _, c in cases],
            "reps": args.reps, "warmup": args.warmup, "seed": args.seed, "model": str(args.model)}
    config_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    common = {"run_id": run_dir.name, "experiment": name, "experiment_id": name, "config_sha256": config_sha, "git_sha": sha,
              "git_dirty": bool(dirty), "backend": "cuda", "synthetic": False, "platform": "sm90", "arch": arch,
              "kernels": {role.name: current_kernel}, "fallback_hits": 0, "fallback_roles": []}
    case_by_index = dict(cases)
    records = [_record(common, i, r, case_by_index.get(r["case"]), args.seed) for i, r in enumerate(rows)]
    (run_dir / RECORDS).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    rules = [Rule("p50_latency", "latency_p50_ms", "median", "lower", f"which {role.name} implementation is fastest",
                  min_effect=0.03, consistency=0.75)]
    errors = sum(r["status"] != "ok" for r in rows)
    summary = {
        **{k: v for k, v in common.items() if k != "kernels"},
        "config": None, "kind": "kernel", "step": "microbench", "gpus": 1, "engine": "deepinfer", "model_revision": None,
        "driver": None, "node": socket.gethostname(), "load": plan,
        "hypothesis": f"the fastest {role.name} implementation on SM90", "decision": f"winner {best} ({delta}% vs current)",
        "source": "lab/microbench.py",
        "kernels": {role.name: {"kernel": current_kernel, "probe": None, "fallback": False, "overridden": False,
                                "options": [i.kernel for i in role.impls if i.kernel]}},
        "roles_under_test": [role.name], "device": {"arch": arch}, "capabilities": caps.split(","),
        "started_utc": now.isoformat(timespec="seconds"), "status": "complete", "abort_reason": None,
        "measurements_planned": len(rows), "measurements": len(rows), "records": len(records), "errors": errors,
        "elapsed_minutes": minutes, "gpu_minutes_used": minutes, "cap_minutes": args.max_minutes,
        "estimate": {"gpu_minutes": args.max_minutes, "budget_gpu_minutes": args.max_minutes},
        "rules": [{"name": r.name, "metric": r.metric, "aggregate": r.aggregate, "better": r.better, "question": r.question,
                   "threshold": r.threshold, "min_effect": r.min_effect, "consistency": r.consistency} for r in rules],
        "evaluations": [R.evaluate(rule, records) for rule in rules],
        "winner": best, "winner_delta_vs_current_pct": delta, "current": current_kernel,
    }
    (run_dir / SUMMARY).write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    return run_dir


if __name__ == "__main__":
    raise SystemExit(main())

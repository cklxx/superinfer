"""Command-line arguments for `python -m superinfer.server`."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from superinfer.disagg.transfer import KVTransferKind
from superinfer.engine.types import EngineRole
from superinfer.observability import LogSettings
from superinfer.mpk.builders.engram_subset import parse_layers


@dataclass(frozen=True, slots=True)
class ServerArgs:
    host: str = "127.0.0.1"
    port: int = 30000
    engine: str = "stub"  # stub | deepinfer | mpk | router
    role: EngineRole = EngineRole.UNIFIED
    model: str | None = None
    served_model_name: str | None = None
    model_family: str | None = None
    dp: int | None = None
    ep: int = 1
    cp: int = 1
    nnodes: int = 1
    node_rank: int = 0
    max_model_len: int | None = None
    max_num_seqs: int = 256
    max_num_batched_tokens: int | None = None
    gpu_memory_utilization: float = 0.85
    profile: str | None = None
    force_unfused_attention: bool | None = None
    prefix_cache: bool = False
    worker_start_timeout_s: float = 600.0
    draft_tokens: int = 5
    mpk_max_batch_size: int = 1
    mpk_ranks: int = 1
    mpk_pipeline_ranks: int = 1
    drop_engram_layers: bool | tuple[int, ...] = False
    expert_dtype: str | None = None
    kv_transfer: KVTransferKind | None = None
    pd_room_timeout_s: float = 30.0
    pd_lease_s: float | None = None
    pd_cleanup_timeout_s: float = 1.0
    unified_backends: tuple[str, ...] = ()
    prefill_backends: tuple[str, ...] = ()
    decode_backends: tuple[str, ...] = ()
    log_settings: LogSettings = field(default_factory=LogSettings)


ENGINES = ("stub", "deepinfer", "mpk", "router")
MODEL_ROLES = (EngineRole.UNIFIED, EngineRole.PREFILL, EngineRole.DECODE)
_DEFAULTS = ServerArgs()


def _url_list(value: str) -> tuple[str, ...]:
    return tuple(url.strip().rstrip("/") for url in value.split(",") if url.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m superinfer.server",
        description="SuperInfer HTTP server: OpenAI-compatible and native routes over a swappable engine.",
    )
    net = parser.add_argument_group("network")
    net.add_argument("--host", default=_DEFAULTS.host)
    net.add_argument("--port", type=int, default=_DEFAULTS.port)

    eng = parser.add_argument_group("engine")
    eng.add_argument("--engine", choices=ENGINES, default=_DEFAULTS.engine, help="engine implementation (stub needs no GPU)")
    eng.add_argument(
        "--role",
        choices=[r.value for r in MODEL_ROLES],
        default=_DEFAULTS.role.value,
        help="instance role; prefill/decode need --kv-transfer (ignored by --engine router)",
    )
    eng.add_argument("--model", help="HF model id or local checkpoint directory (required except for stub/router)")
    eng.add_argument("--served-model-name", help="model id exposed by /v1/models (default: --model)")
    eng.add_argument("--model-family", help="override family detection from config.json architectures")
    eng.add_argument("--profile", help="explicit DeepInfer profile JSON path")
    eng.add_argument(
        "--force-unfused-attention",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULTS.force_unfused_attention,
        help="override the DeepInfer profile attention path",
    )
    eng.add_argument(
        "--prefix-cache",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULTS.prefix_cache,
        help="request prefix caching (refused until the native prefix backend is available)",
    )
    eng.add_argument("--worker-start-timeout-s", type=float, default=_DEFAULTS.worker_start_timeout_s)
    eng.add_argument("--draft-tokens", type=int, default=_DEFAULTS.draft_tokens, help="process-wide DeepInfer speculation draft length")
    eng.add_argument("--mpk-max-batch-size", type=int, default=_DEFAULTS.mpk_max_batch_size, help="maximum concurrent MPK requests")
    eng.add_argument("--mpk-ranks", type=int, default=_DEFAULTS.mpk_ranks,
                     help="MPK ranks of the (N, N, N) tensor- and expert-parallel cut of the V4.1 plan")
    eng.add_argument("--mpk-pipeline-ranks", type=int, default=_DEFAULTS.mpk_pipeline_ranks,
                     help="CPU only: MPK processes, one pipeline shard of the V4.1 plan each")
    eng.add_argument("--drop-engram-layers", nargs="?", const=True, default=False, type=parse_layers, metavar="LAYERS",
                     help="MPK only: explicitly run the Engram-free subset; record the omitted lookup layers")

    par = parser.add_argument_group("parallelism (DeepInfer: attention DP + MoE EP, optional CP; no TP)")
    par.add_argument("--dp", type=int, help="data-parallel ranks (default: ep // cp)")
    par.add_argument("--ep", type=int, default=_DEFAULTS.ep, help="expert-parallel size")
    par.add_argument("--cp", type=int, default=_DEFAULTS.cp, help="context-parallel size")
    par.add_argument("--nnodes", type=int, default=_DEFAULTS.nnodes)
    par.add_argument("--node-rank", type=int, default=_DEFAULTS.node_rank)

    sched = parser.add_argument_group("scheduling and memory")
    sched.add_argument("--max-model-len", type=int)
    sched.add_argument("--max-num-seqs", type=int, default=_DEFAULTS.max_num_seqs)
    sched.add_argument("--max-num-batched-tokens", type=int)
    sched.add_argument("--gpu-memory-utilization", type=float, default=_DEFAULTS.gpu_memory_utilization)

    pd = parser.add_argument_group("disaggregation")
    pd.add_argument("--kv-transfer", choices=[k.value for k in KVTransferKind], help="KV transfer backend for prefill/decode roles")
    pd.add_argument("--pd-room-timeout-s", type=float, default=_DEFAULTS.pd_room_timeout_s)
    pd.add_argument("--pd-lease-s", type=float, default=_DEFAULTS.pd_lease_s, help="KV-transfer lease duration (default: room timeout)")
    pd.add_argument("--pd-cleanup-timeout-s", type=float, default=_DEFAULTS.pd_cleanup_timeout_s)

    router = parser.add_argument_group("router (--engine router)")
    router.add_argument("--unified-backends", type=_url_list, default=(), metavar="URL[,URL...]")
    router.add_argument("--prefill-backends", type=_url_list, default=(), metavar="URL[,URL...]")
    router.add_argument("--decode-backends", type=_url_list, default=(), metavar="URL[,URL...]")

    parser.add_argument("--log-level", default=_DEFAULTS.log_settings.level, choices=["debug", "info", "warning", "error", "critical"])
    parser.add_argument("--log-format", default=_DEFAULTS.log_settings.format, choices=["json", "text"])

    # CLI-only flags, read from the namespace by __main__ (ServerArgs stays frozen).
    pre = parser.add_argument_group("preflight (--engine deepinfer)")
    pre.add_argument("--dry-run", action="store_true",
                     help="validate config, family, precision, kernels, memory and prerequisites; no CUDA, no weights")
    pre.add_argument("--platform", choices=["sm90", "sm100"], default="sm90", help="target platform for --dry-run")
    pre.add_argument(
        "--expert-dtype",
        choices=["bf16", "fp8"],
        default=_DEFAULTS.expert_dtype,
        help="explicit expert precision for --dry-run on platforms without FP4 MMA",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> ServerArgs:
    parser = build_parser()
    ns = parser.parse_args(argv)
    args = ServerArgs(
        host=ns.host,
        port=ns.port,
        engine=ns.engine,
        role=EngineRole(ns.role),
        model=ns.model,
        served_model_name=ns.served_model_name,
        model_family=ns.model_family,
        dp=ns.dp,
        ep=ns.ep,
        cp=ns.cp,
        nnodes=ns.nnodes,
        node_rank=ns.node_rank,
        max_model_len=ns.max_model_len,
        max_num_seqs=ns.max_num_seqs,
        max_num_batched_tokens=ns.max_num_batched_tokens,
        gpu_memory_utilization=ns.gpu_memory_utilization,
        profile=ns.profile,
        force_unfused_attention=ns.force_unfused_attention,
        prefix_cache=ns.prefix_cache,
        worker_start_timeout_s=ns.worker_start_timeout_s,
        draft_tokens=ns.draft_tokens,
        mpk_max_batch_size=ns.mpk_max_batch_size,
        mpk_ranks=ns.mpk_ranks,
        mpk_pipeline_ranks=ns.mpk_pipeline_ranks,
        drop_engram_layers=ns.drop_engram_layers,
        expert_dtype=ns.expert_dtype,
        kv_transfer=KVTransferKind(ns.kv_transfer) if ns.kv_transfer else None,
        pd_room_timeout_s=ns.pd_room_timeout_s,
        pd_lease_s=ns.pd_lease_s,
        pd_cleanup_timeout_s=ns.pd_cleanup_timeout_s,
        unified_backends=ns.unified_backends,
        prefill_backends=ns.prefill_backends,
        decode_backends=ns.decode_backends,
        log_settings=LogSettings(level=ns.log_level, format=ns.log_format),
    )
    error = validate(args)
    if error:
        parser.error(error)
    return args


def validate(args: ServerArgs) -> str | None:
    """Cross-flag checks argparse cannot express. Returns an error message or None."""
    if args.drop_engram_layers and args.engine != "mpk":
        return "--drop-engram-layers is only valid with --engine mpk"
    for name in ("worker_start_timeout_s", "pd_room_timeout_s", "pd_lease_s", "pd_cleanup_timeout_s"):
        value = getattr(args, name)
        if value is None and name == "pd_lease_s":
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            return f"--{name.replace('_', '-')} must be finite and positive"
    if isinstance(args.draft_tokens, bool) or not isinstance(args.draft_tokens, int) or args.draft_tokens < 0:
        return "--draft-tokens must be a nonnegative integer"
    if isinstance(args.mpk_max_batch_size, bool) or not isinstance(args.mpk_max_batch_size, int) or args.mpk_max_batch_size < 1:
        return "--mpk-max-batch-size must be a positive integer"
    if isinstance(args.mpk_ranks, bool) or not isinstance(args.mpk_ranks, int) or args.mpk_ranks < 1:
        return "--mpk-ranks must be a positive integer"
    if (isinstance(args.mpk_pipeline_ranks, bool) or not isinstance(args.mpk_pipeline_ranks, int)
            or args.mpk_pipeline_ranks < 1):
        return "--mpk-pipeline-ranks must be a positive integer"
    if args.mpk_ranks > 1 and args.mpk_pipeline_ranks > 1:
        return "--mpk-ranks and --mpk-pipeline-ranks are exclusive"
    if args.force_unfused_attention is not None and not isinstance(args.force_unfused_attention, bool):
        return "--force-unfused-attention must be a boolean or None"
    if not isinstance(args.prefix_cache, bool):
        return "--prefix-cache must be a boolean"
    if not isinstance(args.log_settings, LogSettings):
        return "log_settings must be a LogSettings object"
    if args.expert_dtype not in (None, "bf16", "fp8"):
        return "--expert-dtype must be bf16 or fp8"
    if args.engine in ("deepinfer", "mpk") and not args.model:
        return f"--engine {args.engine} requires --model"
    if args.role != EngineRole.UNIFIED and args.engine not in ("stub", "deepinfer"):
        return f"--role {args.role} is only supported by --engine deepinfer or stub"
    if args.role != EngineRole.UNIFIED and args.engine == "deepinfer" and args.kv_transfer is None:
        return f"--role {args.role} requires --kv-transfer"
    if args.engine == "router":
        has_pd = bool(args.prefill_backends) or bool(args.decode_backends)
        if bool(args.unified_backends) == has_pd:
            return "--engine router needs either --unified-backends, or both --prefill-backends and --decode-backends"
        if has_pd and not (args.prefill_backends and args.decode_backends):
            return "--prefill-backends and --decode-backends must be given together"
    elif args.unified_backends or args.prefill_backends or args.decode_backends:
        return "--*-backends are only valid with --engine router"
    return None

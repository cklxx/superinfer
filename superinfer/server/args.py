"""Command-line arguments for `python -m superinfer.server`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

from superinfer.disagg.transfer import KVTransferKind
from superinfer.engine.types import EngineRole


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
    kv_transfer: KVTransferKind | None = None
    unified_backends: tuple[str, ...] = ()
    prefill_backends: tuple[str, ...] = ()
    decode_backends: tuple[str, ...] = ()
    log_level: str = "info"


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

    router = parser.add_argument_group("router (--engine router)")
    router.add_argument("--unified-backends", type=_url_list, default=(), metavar="URL[,URL...]")
    router.add_argument("--prefill-backends", type=_url_list, default=(), metavar="URL[,URL...]")
    router.add_argument("--decode-backends", type=_url_list, default=(), metavar="URL[,URL...]")

    parser.add_argument("--log-level", default=_DEFAULTS.log_level, choices=["debug", "info", "warning", "error"])
    parser.add_argument("--log-format", default="text", choices=["json", "text"])

    # CLI-only flags, read from the namespace by __main__ (ServerArgs stays frozen).
    pre = parser.add_argument_group("preflight (--engine deepinfer)")
    pre.add_argument("--dry-run", action="store_true",
                     help="validate config, family, precision, kernels, memory and prerequisites; no CUDA, no weights")
    pre.add_argument("--platform", choices=["sm90", "sm100"], default="sm90", help="target platform for --dry-run")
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
        kv_transfer=KVTransferKind(ns.kv_transfer) if ns.kv_transfer else None,
        unified_backends=ns.unified_backends,
        prefill_backends=ns.prefill_backends,
        decode_backends=ns.decode_backends,
        log_level=ns.log_level,
    )
    error = validate(args)
    if error:
        parser.error(error)
    return args


def validate(args: ServerArgs) -> str | None:
    """Cross-flag checks argparse cannot express. Returns an error message or None."""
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

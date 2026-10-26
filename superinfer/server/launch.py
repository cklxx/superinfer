"""Turn `ServerArgs` into the objects the HTTP app needs: one `Engine`, one `Tokenizer`, one `ModelSpec`.

This is the only place that knows which engine implementations exist. Each branch imports its
engine lazily so `--engine stub` never touches deepinfer, an MPK device adapter or the network.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from superinfer.engine.base import Engine
from superinfer.engine.stub import StubEngine
from superinfer.models.registry import ModelFamily, ModelSpec, spec_for
from superinfer.models.tokenizer import ByteTokenizer, Tokenizer
from superinfer.server.args import ServerArgs, validate


@dataclass(frozen=True, slots=True)
class Runtime:
    engine: Engine
    tokenizer: Tokenizer
    spec: ModelSpec


@dataclass(frozen=True, slots=True)
class _EngineStatus:
    """One `--engine` implementation and its status word from docs/vocabulary.md."""

    engine: str  # the `--engine` value
    cls: str  # "module:Class"
    status: str  # implemented | partial | no backend
    missing: str  # the absent capability, named by the error the engine raises; "" when implemented


# docs/internal-api.md §2 renders this list; tests/server/test_engine_status.py checks both.
_ENGINE_STATUS = (
    _EngineStatus("stub", "superinfer.engine.stub:StubEngine", "implemented", ""),
    _EngineStatus("deepinfer", "superinfer.engine.deepinfer_adapter:DeepInferEngine", "partial",
                  "prefix reuse (C-1), PD roles (C-2)"),
    _EngineStatus("mpk", "superinfer.engine.mpk:MPKEngine", "no backend", "no runtime executes its GraphPlan yet"),
    _EngineStatus("router", "superinfer.router.engine:RouterEngine", "implemented", ""),
)


def build_runtime(args: ServerArgs) -> Runtime:
    error = validate(args)
    if error:
        raise ValueError(error)
    match args.engine:
        case "stub":
            return _build_stub(args)
        case "deepinfer":
            return _build_deepinfer(args)
        case "mpk":
            return _build_mpk(args)
        case "router":
            return _build_router(args)
    raise ValueError(f"unknown engine {args.engine!r}")


def _build_stub(args: ServerArgs) -> Runtime:
    family = ModelFamily(args.model_family) if args.model_family else ModelFamily.DEEPSEEK_V4_1
    engine = StubEngine(
        model_id=args.served_model_name or args.model or "stub",
        model_family=family.value,
        role=args.role,
        max_model_len=args.max_model_len or 4096,
    )
    return Runtime(engine=engine, tokenizer=ByteTokenizer(), spec=spec_for(family))


def _build_deepinfer(args: ServerArgs) -> Runtime:
    """Read config.json -> resolve_family; DeepInferEngineConfig from args; dp policy by role
    (PrefillQuotaRankPolicy / DecodeBalanceRankPolicy / RoundRobinRankPolicy); make_kv_transfer
    for PD roles; tokenizer via deepinfer_adapter.load_tokenizer."""
    import json
    from pathlib import Path

    from superinfer.balance.policy import (
        DecodeBalanceRankPolicy, PrefillQuotaRankPolicy, RoundRobinRankPolicy,
    )
    from superinfer.disagg.transfer import make_kv_transfer
    from superinfer.engine.deepinfer_adapter import DeepInferEngine, DeepInferEngineConfig, load_tokenizer
    from superinfer.engine.types import EngineRole, ParallelLayout
    from superinfer.models.registry import resolve_family

    if args.model is None:
        raise ValueError("DeepInfer requires a checkpoint directory or HF model id")
    checkpoint = Path(args.model).expanduser()
    if not checkpoint.is_dir():
        if checkpoint.is_absolute() or args.model.startswith((".", "~")):
            raise FileNotFoundError(f"checkpoint directory does not exist: {checkpoint}")
        from huggingface_hub import snapshot_download

        checkpoint = Path(snapshot_download(args.model))
    checkpoint = checkpoint.resolve()
    hf_config = json.loads((checkpoint / "config.json").read_text())
    spec = spec_for(ModelFamily(args.model_family)) if args.model_family else resolve_family(hf_config)
    if spec.engine_architecture is None:
        raise ValueError(f"model family {spec.family} has no DeepInfer engine architecture")
    dp = args.dp if args.dp is not None else max(1, args.ep // args.cp)
    parallel = ParallelLayout(dp, args.ep, args.cp, args.nnodes)
    match args.role:
        case EngineRole.UNIFIED:
            policy = RoundRobinRankPolicy()
        case EngineRole.PREFILL:
            policy = PrefillQuotaRankPolicy()
        case EngineRole.DECODE:
            policy = DecodeBalanceRankPolicy(short_request_tokens=4096)
        case _:
            raise ValueError(f"unsupported DeepInfer role {args.role}")
    transfer = None
    if args.role != EngineRole.UNIFIED:
        if args.kv_transfer is None:
            raise ValueError("PREFILL and DECODE require --kv-transfer")
        transfer = make_kv_transfer(args.kv_transfer, args.host, room_timeout_s=args.pd_room_timeout_s, lease_s=args.pd_lease_s)
    config = DeepInferEngineConfig(
        model_path=str(checkpoint),
        served_model_name=args.served_model_name or args.model,
        model_family=spec.family.value,
        role=args.role,
        parallel=parallel,
        node_rank=args.node_rank,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        profile=args.profile,
        force_unfused_attention=args.force_unfused_attention,
        prefix_cache=args.prefix_cache,
        worker_start_timeout_s=args.worker_start_timeout_s,
        draft_tokens=args.draft_tokens,
        log_settings=args.log_settings,
    )
    engine = DeepInferEngine(config, policy, transfer)
    tokenizer = load_tokenizer(str(checkpoint), config.trust_remote_code)
    return Runtime(engine=engine, tokenizer=tokenizer, spec=spec)


def _build_mpk(args: ServerArgs) -> Runtime:
    """Construct the MPK runtime without importing any MPK device adapter.

    HF ids need explicit family/context when config.json is not available locally.
    A local checkpoint path that is absent, a missing shard, or an absent V4.1 builder
    raises _MPKUnavailable (one line) before the tokenizer loads. The batch size is
    explicitly supplied through ServerArgs.mpk_max_batch_size, default 1. --mpk-ranks N
    runs the (N, N, N) tensor- and expert-parallel cut of the V4.1 plan (on CPU, N in-process
    ranks; a device adapter refuses it by name until the multi-process launch exists).
    --mpk-pipeline-ranks N runs the plan as N CPU pipeline ranks, one process each; rank 0's
    token is the one the HTTP path returns.
    """
    import json
    from pathlib import Path

    from superinfer.engine.mpk import MPKEngine, MPKEngineConfig, _MPKUnavailable, _preflight
    from superinfer.engine.types import EngineRole
    from superinfer.models.registry import resolve_family
    from superinfer.models.tokenizer import load_hf_tokenizer

    if not args.model:
        raise ValueError("--engine mpk requires --model")
    if args.role != EngineRole.UNIFIED or args.kv_transfer is not None:
        raise ValueError("MPK supports UNIFIED only, without KV transfer")
    if args.dp not in (None, 1) or (args.ep, args.cp, args.nnodes, args.node_rank) != (1, 1, 1, 0):
        raise ValueError("MPK runs on one node: its ranks are --mpk-ranks, not --dp/--ep/--cp/--nnodes")
    model_dir = Path(args.model).expanduser()
    if not model_dir.is_dir() and (model_dir.is_absolute() or args.model.startswith((".", "~"))):
        raise _MPKUnavailable(f"checkpoint missing: {model_dir / 'config.json'} (directory {model_dir} does not exist)")
    config_path = model_dir / "config.json"
    hf_config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    spec = spec_for(ModelFamily(args.model_family)) if args.model_family else None
    if spec is None:
        if not hf_config:
            raise ValueError("MPK needs local config.json or explicit --model-family")
        spec = resolve_family(hf_config)
    model_config = hf_config.get("text_config", hf_config)
    max_model_len = args.max_model_len
    if max_model_len is None:
        max_model_len = model_config.get("max_position_embeddings")
    if max_model_len is None:
        raise ValueError("MPK needs max_position_embeddings in config.json or --max-model-len")
    config = MPKEngineConfig(
        model_path=str(model_dir),
        served_model_name=args.served_model_name or args.model,
        model_family=spec.family.value,
        max_model_len=max_model_len,
        max_batch_size=args.mpk_max_batch_size,
        ranks=args.mpk_ranks,
        pipeline_ranks=args.mpk_pipeline_ranks,
        rank_start_timeout_s=args.worker_start_timeout_s,
        drop_engram_layers=args.drop_engram_layers,
    )
    MPKEngine(config)  # validates the limits before any checkpoint or tokenizer work
    _preflight(config)
    if spec.family == ModelFamily.DEEPSEEK_V4_1:
        from superinfer.engine.deepinfer_adapter import load_tokenizer

        tokenizer = load_tokenizer(str(model_dir), trust_remote_code=True)
    else:
        tokenizer = load_hf_tokenizer(str(model_dir), trust_remote_code=True)
    engine = MPKEngine(replace(config, eos_token_ids=tuple(tokenizer.eos_token_ids)))
    return Runtime(engine=engine, tokenizer=tokenizer, spec=spec)


def _build_router(args: ServerArgs) -> Runtime:
    """BackendPools from the --*-backends flags, LeastLoadedInstancePolicy for both pools; the
    tokenizer and spec come from the backends' /server_info model_id."""
    import httpx

    from superinfer.balance.policy import LeastLoadedInstancePolicy
    from superinfer.models.tokenizer import load_hf_tokenizer
    from superinfer.router.client import _server_info
    from superinfer.router.engine import BackendPools, RouterEngine

    pools = BackendPools(args.unified_backends, args.prefill_backends, args.decode_backends)
    pools.validate()
    # Runtime construction is synchronous; discovery here selects the text pipeline.
    # Engine.start independently validates every reachable backend and serving path.
    info = None
    with httpx.Client(timeout=5.0, trust_env=False) as client:
        for url in pools.unified + pools.prefill + pools.decode:
            try:
                response = client.get(url.rstrip("/") + "/server_info")
                response.raise_for_status()
                info, _ = _server_info(response.json())
                break
            except httpx.HTTPError:
                continue
    if info is None:
        raise RuntimeError("cannot discover any router backend")
    family = ModelFamily(info.model_family)
    if args.model_family and ModelFamily(args.model_family) != family:
        raise ValueError("--model-family disagrees with router backends")
    tokenizer = (ByteTokenizer() if info.engine == "stub" else
                 load_hf_tokenizer(args.model or info.model_id, trust_remote_code=False))
    engine = RouterEngine(
        pools,
        LeastLoadedInstancePolicy(),
        LeastLoadedInstancePolicy(),
        0.25,
        pd_room_timeout_s=args.pd_room_timeout_s,
        pd_cleanup_timeout_s=args.pd_cleanup_timeout_s,
    )
    return Runtime(engine=engine, tokenizer=tokenizer, spec=spec_for(family))

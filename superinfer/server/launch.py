"""Turn `ServerArgs` into the objects the HTTP app needs: one `Engine`, one `Tokenizer`, one `ModelSpec`.

This is the only place that knows which engine implementations exist. Each branch imports its
engine lazily so `--engine stub` never touches deepinfer, mirage or the network.
"""

from __future__ import annotations

from dataclasses import dataclass

from superinfer.engine.base import Engine
from superinfer.engine.stub import StubEngine
from superinfer.models.registry import ModelFamily, ModelSpec, spec_for
from superinfer.models.tokenizer import ByteTokenizer, Tokenizer
from superinfer.server.args import ServerArgs


@dataclass(frozen=True, slots=True)
class Runtime:
    engine: Engine
    tokenizer: Tokenizer
    spec: ModelSpec


def build_runtime(args: ServerArgs) -> Runtime:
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
    import os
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
        transfer = make_kv_transfer(args.kv_transfer, args.host)
    config = DeepInferEngineConfig(
        model_path=str(checkpoint), served_model_name=args.served_model_name or args.model,
        model_family=spec.family.value, role=args.role, parallel=parallel, node_rank=args.node_rank,
        max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        env={key: value for key, value in os.environ.items()
             if key.startswith(("DEEPINFER_", "SUPERINFER_"))},
    )
    engine = DeepInferEngine(config, policy, transfer)
    tokenizer = load_tokenizer(str(checkpoint), config.trust_remote_code)
    return Runtime(engine=engine, tokenizer=tokenizer, spec=spec)


def _build_mpk(args: ServerArgs) -> Runtime:
    raise NotImplementedError("group G")


def _build_router(args: ServerArgs) -> Runtime:
    """BackendPools from the --*-backends flags, LeastLoadedInstancePolicy for both pools; the
    tokenizer and spec come from the backends' /server_info model_id."""
    raise NotImplementedError("group D")

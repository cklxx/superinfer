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
    raise NotImplementedError("group C")


def _build_mpk(args: ServerArgs) -> Runtime:
    """Construct the preliminary single-device runtime without importing Mirage.

    HF ids need explicit family/context when config.json is not available locally.
    Registry resolution and tokenizer loading remain their owners' dependencies.
    """
    import json
    from pathlib import Path

    from superinfer.engine.mpk import MPKEngine, MPKEngineConfig
    from superinfer.engine.types import EngineRole
    from superinfer.models.registry import resolve_family
    from superinfer.models.tokenizer import load_hf_tokenizer

    if not args.model:
        raise ValueError("--engine mpk requires --model")
    if args.role != EngineRole.UNIFIED or args.kv_transfer is not None:
        raise ValueError("MPK supports UNIFIED only, without KV transfer")
    if args.dp not in (None, 1) or (args.ep, args.cp, args.nnodes, args.node_rank) != (1, 1, 1, 0):
        raise ValueError("MPK supports one device on one node")
    config_path = Path(args.model) / "config.json"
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
    engine = MPKEngine(MPKEngineConfig(
        model_path=args.model, served_model_name=args.served_model_name or args.model,
        model_family=spec.family.value, max_model_len=max_model_len, max_batch_size=1,
    ))
    return Runtime(engine=engine, tokenizer=load_hf_tokenizer(args.model, trust_remote_code=True), spec=spec)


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
    engine = RouterEngine(pools, LeastLoadedInstancePolicy(), LeastLoadedInstancePolicy(), 0.25)
    return Runtime(engine=engine, tokenizer=tokenizer, spec=spec_for(family))

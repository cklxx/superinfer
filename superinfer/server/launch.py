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
    raise NotImplementedError("group G")


def _build_router(args: ServerArgs) -> Runtime:
    """BackendPools from the --*-backends flags, LeastLoadedInstancePolicy for both pools; the
    tokenizer and spec come from the backends' /server_info model_id."""
    raise NotImplementedError("group D")

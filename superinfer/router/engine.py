"""RouterEngine: an `Engine` whose "device" is a fleet of other superinfer instances.

Because it implements the same interface, a router serves exactly the same routes as a model
instance; tokenization, chat encoding and output parsing happen once, at the router, and backends
receive token-level `/generate` calls.

    unified pool only        -> pick one with InstancePolicy, forward
    prefill + decode pools   -> pick one of each, superinfer.disagg.orchestrate.run_pd
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from superinfer.balance.policy import InstancePolicy
from superinfer.engine.types import EngineHealth, EngineInfo, EngineLoad, EngineRequest, TokenDelta


@dataclass(frozen=True, slots=True)
class BackendPools:
    unified: tuple[str, ...] = ()  # base URLs
    prefill: tuple[str, ...] = ()
    decode: tuple[str, ...] = ()

    def validate(self) -> None:
        """Exactly one of: unified non-empty and no PD pools; or both prefill and decode non-empty."""
        raise NotImplementedError("group D")


class RouterEngine:
    def __init__(
        self,
        pools: BackendPools,
        prefill_policy: InstancePolicy,
        decode_policy: InstancePolicy,
        poll_interval_s: float,
    ) -> None:
        raise NotImplementedError("group D")

    @property
    def info(self) -> EngineInfo:
        """Derived from the backends' /server_info at start(): all backends must agree on model_id and family."""
        raise NotImplementedError("group D")

    async def start(self) -> None:
        raise NotImplementedError("group D")

    async def shutdown(self) -> None:
        raise NotImplementedError("group D")

    def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        raise NotImplementedError("group D")

    async def abort(self, request_id: str) -> bool:
        raise NotImplementedError("group D")

    async def flush_cache(self) -> int:
        """Fan out to every backend; sum of freed blocks."""
        raise NotImplementedError("group D")

    def health(self) -> EngineHealth:
        """READY when at least one complete serving path (one unified, or one prefill + one decode) is healthy."""
        raise NotImplementedError("group D")

    def load(self) -> EngineLoad:
        raise NotImplementedError("group D")

    @property
    def backends(self) -> Sequence[str]:
        raise NotImplementedError("group D")

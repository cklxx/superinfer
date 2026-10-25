"""The one interface the server layer talks to.

Implementations:
    superinfer.engine.stub.StubEngine                 deterministic, no hardware (tests, CI)
    superinfer.engine.deepinfer_adapter.DeepInferEngine  DeepInfer `LLMEngine` per DP rank
    superinfer.engine.mpk.MPKEngine                   MPK persistent-kernel decode    (preliminary)
    superinfer.router.engine.RouterEngine             forwards to other instances (DP replicas, PD pairs)
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from superinfer.engine.types import EngineHealth, EngineInfo, EngineLoad, EngineRequest, TokenDelta


@runtime_checkable
class Engine(Protocol):
    @property
    def info(self) -> EngineInfo:
        """Static instance facts. Valid before `start()` returns."""
        ...

    async def start(self) -> None:
        """Load weights / spawn workers / connect to backends. Returns when `health()` is READY."""
        ...

    async def shutdown(self) -> None:
        """Abort in-flight requests and release all resources. Idempotent."""
        ...

    def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        """Submit `request` and stream its deltas. Exactly one delta has `finish_reason` set and it is last.

        Closing the iterator early aborts the request.
        """
        ...

    async def abort(self, request_id: str) -> bool:
        """Abort a request. Returns False when the id is unknown or already finished."""
        ...

    async def flush_cache(self) -> int:
        """Drop every reusable prefix-cache entry. Returns the number of KV blocks freed."""
        ...

    def health(self) -> EngineHealth:
        """Cheap, non-blocking, never touches the device."""
        ...

    def load(self) -> EngineLoad:
        """Cheap, non-blocking snapshot for routers."""
        ...

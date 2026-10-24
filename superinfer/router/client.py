"""HTTP client for one backend instance, speaking only the native routes of docs/openapi.yaml."""

from __future__ import annotations

from collections.abc import AsyncIterator

from superinfer.engine.types import EngineInfo, EngineLoad, EngineRequest, TokenDelta


class InstanceClient:
    def __init__(self, base_url: str, timeout_s: float) -> None:
        raise NotImplementedError("group D")

    @property
    def base_url(self) -> str:
        raise NotImplementedError("group D")

    async def server_info(self) -> tuple[EngineInfo, EngineLoad]:
        """GET /server_info."""
        raise NotImplementedError("group D")

    async def healthy(self) -> bool:
        """GET /health == 200."""
        raise NotImplementedError("group D")

    def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        """POST /generate with stream=true and X-Request-Id = request.request_id; parse SSE GenerateChunk."""
        raise NotImplementedError("group D")

    async def abort(self, request_id: str) -> bool:
        """POST /requests/{request_id}/abort. False on 404."""
        raise NotImplementedError("group D")

    async def flush_cache(self) -> int:
        raise NotImplementedError("group D")

    async def close(self) -> None:
        raise NotImplementedError("group D")

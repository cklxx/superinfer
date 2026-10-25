"""Async HTTP transport for the native backend routes; no server models cross this layer."""
from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from dataclasses import asdict
from urllib.parse import quote

import httpx

from superinfer.engine.types import (
    EngineInfo, EngineLoad, EngineRequest, EngineRole, FinishReason,
    ParallelLayout, TokenDelta, TopLogprob,
)


def _server_info(body: dict) -> tuple[EngineInfo, EngineLoad]:
    return (
        EngineInfo(engine=body["engine"], role=EngineRole(body["role"]), model_id=body["model_id"],
                   model_family=body["model_family"], max_model_len=body["max_model_len"],
                   block_size=body["block_size"], parallel=ParallelLayout(**body["parallel"]),
                   kv_transfer_endpoint=body.get("kv_transfer_endpoint")),
        EngineLoad(**{**body["load"], "per_dp_rank_running": tuple(body["load"].get("per_dp_rank_running", ()))})
    )


class InstanceClient:
    def __init__(self, base_url: str, timeout_s: float) -> None:
        url = httpx.URL(base_url)
        if url.scheme not in ("http", "https") or not url.host or url.query or url.fragment:
            raise ValueError("backend must be an HTTP(S) base URL")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self._base_url + "/", timeout=timeout_s, trust_env=False)

    @property
    def base_url(self) -> str:
        return self._base_url

    async def server_info(self) -> tuple[EngineInfo, EngineLoad]:
        response = await self._client.get("server_info")
        response.raise_for_status()
        return _server_info(response.json())

    async def healthy(self) -> bool:
        try:
            return (await self._client.get("health")).status_code == 200
        except httpx.HTTPError:
            return False

    async def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        body = {"input_ids": list(request.input_ids), "sampling": asdict(request.sampling),
                "images": [base64.b64encode(image).decode("ascii") for image in request.images], "stream": True}
        if request.disagg is not None:
            body["disaggregation"] = asdict(request.disagg)
        if request.speculation is not None:
            body["speculation"] = asdict(request.speculation)
        finished = False
        first = True
        cached_tokens = 0
        try:
            async with self._client.stream("POST", "generate", json=body,
                                           headers={"X-Request-Id": request.request_id}) as response:
                response.raise_for_status()
                data: list[str] = []
                async for line in response.aiter_lines():
                    if line and not line.startswith(":"):
                        field, _, value = line.partition(":")
                        if field == "data":
                            data.append(value.removeprefix(" "))
                        continue
                    if line or not data:
                        continue
                    payload = "\n".join(data)
                    data.clear()
                    if payload == "[DONE]":
                        if not finished:
                            raise RuntimeError("backend stream ended without a terminal delta")
                        return
                    if finished:
                        raise RuntimeError("backend sent a delta after completion")
                    chunk = json.loads(payload)
                    if chunk["request_id"] != request.request_id:
                        raise RuntimeError("backend returned a different request id")
                    usage = chunk.get("usage") or {}
                    if first:
                        cached_tokens = usage.get("cached_tokens", 0)
                    elif usage.get("cached_tokens", cached_tokens) != cached_tokens:
                        # The engine seam requires usage on the first delta, but
                        # the current HTTP schema provides it only at completion.
                        # Refuse an unrepresentable cache hit rather than report
                        # a successful stream with incorrect usage.
                        raise RuntimeError("backend cache usage arrived after the first delta")
                    reason = chunk.get("finish_reason")
                    # The backend reports draft counters as request totals on its terminal chunk only.
                    speculation = chunk.get("speculation") or {}
                    delta = TokenDelta(
                        request.request_id, tuple(chunk["token_ids"]),
                        tuple(chunk["logprobs"]) if chunk.get("logprobs") is not None else None,
                        tuple(tuple(TopLogprob(**entry) for entry in row) for row in chunk["top_logprobs"])
                        if chunk.get("top_logprobs") is not None else None,
                        FinishReason(reason) if reason is not None else None,
                        usage.get("prompt_tokens", len(request.input_ids)) if first else 0,
                        usage.get("cached_tokens", 0) if first else 0,
                        speculation.get("drafted_tokens", 0), speculation.get("accepted_tokens", 0),
                    )
                    first = False
                    finished = delta.finished
                    yield delta
                if not finished:
                    raise RuntimeError("backend stream disconnected before completion")
        finally:
            if not finished:
                try:
                    await self.abort(request.request_id)
                except httpx.HTTPError:
                    pass

    async def abort(self, request_id: str) -> bool:
        response = await self._client.post(f"requests/{quote(request_id, safe='')}/abort")
        if response.status_code == 404:
            return False
        response.raise_for_status()
        return True

    async def flush_cache(self) -> int:
        response = await self._client.post("cache/flush")
        response.raise_for_status()
        return int(response.json()["freed_blocks"])

    async def close(self) -> None:
        await self._client.aclose()

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict

import httpx
import pytest

from superinfer.engine.stub import StubEngine
from superinfer.engine.types import (
    DisaggSpec, EngineLoad, EngineRequest, FinishReason, SamplingSpec,
    StructuredOutputKind, StructuredOutputSpec, TopLogprob,
)
from superinfer.router.client import InstanceClient


class Fragmented(httpx.AsyncByteStream):
    def __init__(self, text):
        self.text = text.encode()

    async def __aiter__(self):
        for offset in range(0, len(self.text), 7):
            yield self.text[offset:offset + 7]


def chunk(request_id="req", terminal=False, usage=None):
    return {"request_id": request_id, "token_ids": [42], "logprobs": [-0.5],
            "top_logprobs": [[{"token_id": 42, "logprob": -0.5}]],
            "finish_reason": "length" if terminal else None, "usage": usage}


def sse(*chunks):
    return ': heartbeat\r\nevent: message\r\n\r\n' + ''.join(
        f'data: {json.dumps(value)}\r\n\r\n' for value in chunks) + 'data: [DONE]\r\n\r\n'


def test_native_wire_round_trip_and_info():
    async def run():
        seen = []
        info = asdict(StubEngine().info)
        info["load"] = asdict(EngineLoad(1, 2, 3, 4, (1,)))
        def handler(request):
            seen.append(request)
            if request.url.path == "/server_info":
                return httpx.Response(200, json=info)
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/generate":
                return httpx.Response(200, stream=Fragmented(sse(
                    chunk(usage={"prompt_tokens": 2, "cached_tokens": 1}), chunk(terminal=True,
                        usage={"prompt_tokens": 2, "completion_tokens": 2, "cached_tokens": 1}))))
            if request.url.path == "/cache/flush":
                return httpx.Response(200, json={"freed_blocks": 7})
            return httpx.Response(404)
        client = InstanceClient("http://backend/", 1)
        client._client = httpx.AsyncClient(base_url=client.base_url, transport=httpx.MockTransport(handler))
        try:
            assert client.base_url == "http://backend"
            assert await client.healthy()
            parsed_info, load = await client.server_info()
            assert parsed_info == StubEngine().info
            assert load == EngineLoad(1, 2, 3, 4, (1,))
            request = EngineRequest("req", (1, 2), SamplingSpec(2, seed=9, stop_token_ids=(3,),
                structured_output=StructuredOutputSpec(StructuredOutputKind.REGEX, "a+")),
                images=(b"\x00\xff",), disagg=DisaggSpec(5, "loopback://peer"))
            deltas = [delta async for delta in client.generate(request)]
            assert [delta.finished for delta in deltas] == [False, True]
            assert deltas[0].prompt_tokens == 2 and deltas[0].cached_tokens == 1
            assert deltas[1].prompt_tokens == 0 and deltas[1].cached_tokens == 0
            assert deltas[0].top_logprobs == ((TopLogprob(42, -0.5),),)
            wire = json.loads(next(req.content for req in seen if req.url.path == "/generate"))
            assert wire["images"] == ["AP8="]
            assert wire["sampling"]["structured_output"] == {"kind": "regex", "schema": "a+"}
            assert wire["sampling"]["stop_token_ids"] == [3]
            assert wire["disaggregation"] == {"room": 5, "prefill_endpoint": "loopback://peer"}
            assert next(req for req in seen if req.url.path == "/generate").headers["X-Request-Id"] == "req"
            assert await client.flush_cache() == 7
            assert not await client.abort("unknown")
        finally:
            await client.close()
            await client.close()
    asyncio.run(run())


@pytest.mark.parametrize("payload", [
    'data: [DONE]\n\n', sse(chunk()), sse(chunk(request_id="wrong", terminal=True)),
    'data: invalid json\n\n', sse({**chunk(terminal=True), "finish_reason": "unknown"}),
])
def test_broken_stream_is_reported_and_aborted(payload):
    async def run():
        aborted = []
        def handler(request):
            if request.url.path == "/generate":
                return httpx.Response(200, stream=Fragmented(payload))
            aborted.append(request.url.path)
            return httpx.Response(200, json={"aborted": True})
        client = InstanceClient("http://backend", 1)
        client._client = httpx.AsyncClient(base_url=client.base_url, transport=httpx.MockTransport(handler))
        try:
            with pytest.raises((RuntimeError, ValueError)):
                _ = [delta async for delta in client.generate(EngineRequest("req", (1,), SamplingSpec(2)))]
            assert aborted == ["/requests/req/abort"]
        finally:
            await client.close()
    asyncio.run(run())


def test_close_stream_aborts_backend():
    async def run():
        paths = []
        def handler(request):
            paths.append(request.url.path)
            return httpx.Response(200, stream=Fragmented(sse(chunk(), chunk(terminal=True))))
        client = InstanceClient("http://backend", 1)
        client._client = httpx.AsyncClient(base_url=client.base_url, transport=httpx.MockTransport(handler))
        try:
            stream = client.generate(EngineRequest("req", (1,), SamplingSpec(2)))
            assert not (await anext(stream)).finished
            await stream.aclose()
            assert paths == ["/generate", "/requests/req/abort"]
        finally:
            await client.close()
    asyncio.run(run())


@pytest.mark.parametrize("status", [400, 500, 501, 503])
def test_backend_http_errors_propagate(status):
    async def run():
        client = InstanceClient("http://backend", 1)
        client._client = httpx.AsyncClient(base_url=client.base_url,
            transport=httpx.MockTransport(lambda request: httpx.Response(status)))
        try:
            assert not await client.healthy()
            with pytest.raises(httpx.HTTPStatusError):
                await client.server_info()
            with pytest.raises(httpx.HTTPStatusError):
                await client.abort("req")
            with pytest.raises(httpx.HTTPStatusError):
                await client.flush_cache()
            with pytest.raises(httpx.HTTPStatusError):
                _ = [delta async for delta in client.generate(EngineRequest("req", (1,), SamplingSpec(1)))]
        finally:
            await client.close()
    asyncio.run(run())


def test_health_connection_failure_is_false():
    async def run():
        def handler(request):
            raise httpx.ConnectError("offline")
        client = InstanceClient("http://backend", 1)
        client._client = httpx.AsyncClient(base_url=client.base_url, transport=httpx.MockTransport(handler))
        assert not await client.healthy()
        await client.close()
    asyncio.run(run())


@pytest.mark.parametrize("url,timeout", [("file:///tmp/a", 1), ("http://backend?query", 1),
                                          ("http://backend", 0)])
def test_invalid_client_configuration(url, timeout):
    with pytest.raises(ValueError):
        InstanceClient(url, timeout)


def test_terminal_only_cache_usage_is_explicitly_rejected():
    # Skeleton defect: GenerateChunk permits usage only at completion, while
    # TokenDelta requires cached_tokens on the first delta. No accurate streaming
    # translation of a nonzero cache hit exists without more HTTP metadata.
    async def run():
        client = InstanceClient("http://backend", 1)
        def handler(request):
            if request.url.path != "/generate":
                return httpx.Response(200)
            return httpx.Response(200, stream=Fragmented(sse(chunk(), chunk(terminal=True,
                usage={"prompt_tokens": 1, "completion_tokens": 2, "cached_tokens": 1}))))
        client._client = httpx.AsyncClient(base_url=client.base_url, transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(RuntimeError, match="cache usage arrived"):
                _ = [delta async for delta in client.generate(EngineRequest("req", (1,), SamplingSpec(2)))]
        finally:
            await client.close()
    asyncio.run(run())

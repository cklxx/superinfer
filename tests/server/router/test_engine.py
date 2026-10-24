from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from superinfer.balance.policy import LeastLoadedInstancePolicy
from superinfer.engine.stub import StubEngine
from superinfer.engine.types import (
    DisaggSpec, EngineLoad, EngineRequest, EngineRole, FinishReason,
    HealthStatus, SamplingSpec, TokenDelta,
)
from superinfer.router.engine import BackendPools, RouterEngine


class FakeClient:
    clients = {}

    def __init__(self, base_url, timeout_s):
        self.base_url = base_url
        self.info = StubEngine(model_id="same", max_model_len=64).info
        self.snapshot = EngineLoad(0, 0, 0, 0)
        self.online = True
        self.closed = False
        self.aborted = []
        self.generated = []
        self.gate = None
        self.freed = 3
        self.clients[base_url] = self

    async def healthy(self):
        return self.online

    async def server_info(self):
        return self.info, self.snapshot

    async def generate(self, request):
        self.generated.append(request)
        yield TokenDelta(request.request_id, (7,), prompt_tokens=len(request.input_ids))
        if self.gate is not None:
            await self.gate.wait()
        yield TokenDelta(request.request_id, (8,), finish_reason=FinishReason.LENGTH)

    async def abort(self, request_id):
        self.aborted.append(request_id)
        return True

    async def flush_cache(self):
        return self.freed

    async def close(self):
        self.closed = True


@pytest.fixture
def fake_clients(monkeypatch):
    FakeClient.clients = {}
    monkeypatch.setattr("superinfer.router.engine.InstanceClient", FakeClient)
    return FakeClient.clients


def router(pd=False):
    pools = BackendPools(prefill=("http://p",), decode=("http://d",)) if pd else BackendPools(unified=("http://a", "http://b"))
    engine = RouterEngine(pools, LeastLoadedInstancePolicy(), LeastLoadedInstancePolicy(), 0.01)
    if pd:
        engine._clients["http://p"].info = replace(engine._clients["http://p"].info, role=EngineRole.PREFILL)
        engine._clients["http://d"].info = replace(engine._clients["http://d"].info, role=EngineRole.DECODE)
    return engine


def request(name="req", length=2):
    return EngineRequest(name, (1,) * length, SamplingSpec(2))


@pytest.mark.parametrize("pools", [BackendPools(), BackendPools(prefill=("http://p",)),
    BackendPools(decode=("http://d",)), BackendPools(unified=("http://a",), prefill=("http://p",), decode=("http://d",)),
    BackendPools(unified=("http://a", "http://a/")), BackendPools(unified=("file:///tmp",))])
def test_invalid_backend_pools(pools):
    with pytest.raises(ValueError):
        pools.validate()


def test_engine_unified_contract_and_balancing(fake_clients):
    async def run():
        engine = router()
        assert engine.health().status == HealthStatus.STARTING
        with pytest.raises(RuntimeError):
            _ = engine.info
        await engine.start()
        await engine.start()
        try:
            assert engine.info.engine == "router" and engine.info.role == EngineRole.ROUTER
            assert engine.backends == ("http://a", "http://b")
            assert engine.health().status == HealthStatus.READY
            stream = engine.generate(request())
            first = await anext(stream)
            assert first.prompt_tokens == 2 and not first.finished
            with pytest.raises(ValueError, match="duplicate"):
                await anext(engine.generate(request()))
            with pytest.raises(RuntimeError, match="flush"):
                await engine.flush_cache()
            other = engine.generate(request("other"))
            await anext(other)
            assert len(fake_clients["http://a"].generated) == len(fake_clients["http://b"].generated) == 1
            await other.aclose()
            assert fake_clients["http://b"].aborted == ["other"]
            assert await engine.abort("req")
            assert (await anext(stream)).finish_reason == FinishReason.ABORT
            assert not await engine.abort("req")
            await stream.aclose()
            assert not await engine.abort("unknown")
            deltas = [delta async for delta in engine.generate(request("full"))]
            assert [delta.finished for delta in deltas] == [False, True]
            assert not engine._active
            too_long = [delta async for delta in engine.generate(request("long", 64))]
            assert len(too_long) == 1 and too_long[0].finish_reason == FinishReason.PROMPT_TOO_LONG
            assert await engine.flush_cache() == 6
            with pytest.raises(ValueError, match="disaggregation"):
                await anext(engine.generate(replace(request(), disagg=DisaggSpec(1, "peer"))))
        finally:
            await engine.shutdown()
            await engine.shutdown()
        assert all(client.closed for client in fake_clients.values())
        assert engine.health().status == HealthStatus.DRAINING
    asyncio.run(run())


def test_abort_unblocks_a_stalled_backend(fake_clients):
    async def run():
        engine = router()
        fake_clients["http://a"].gate = asyncio.Event()
        await engine.start()
        stream = engine.generate(request())
        try:
            await anext(stream)
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            assert await engine.abort("req")
            delta = await asyncio.wait_for(pending, 0.2)
            assert delta.finish_reason == FinishReason.ABORT
        finally:
            await stream.aclose()
            await engine.shutdown()
    asyncio.run(run())


def test_polling_removes_failed_backends_and_recovers(fake_clients):
    async def run():
        engine = router()
        await engine.start()
        try:
            fake_clients["http://a"].online = False
            await asyncio.sleep(0.04)
            assert engine.health().status == HealthStatus.READY
            _ = [delta async for delta in engine.generate(request())]
            assert len(fake_clients["http://b"].generated) == 1
            fake_clients["http://b"].online = False
            await asyncio.sleep(0.04)
            assert engine.health().status == HealthStatus.FAILED
            with pytest.raises(RuntimeError, match="healthy"):
                await anext(engine.generate(request()))
            fake_clients["http://a"].online = True
            await asyncio.sleep(0.04)
            assert engine.health().status == HealthStatus.READY
        finally:
            await engine.shutdown()
    asyncio.run(run())


@pytest.mark.parametrize("difference", [{"model_id": "other"}, {"model_family": "other"},
                                         {"block_size": 7}, {"role": EngineRole.DECODE}])
def test_start_rejects_incompatible_backend(fake_clients, difference):
    async def run():
        engine = router()
        fake_clients["http://b"].info = replace(fake_clients["http://b"].info, **difference)
        with pytest.raises(ValueError):
            await engine.start()
        assert all(client.closed for client in fake_clients.values())
        assert engine.health().status == HealthStatus.FAILED
        await engine.shutdown()
    asyncio.run(run())


def test_start_accepts_one_unreachable_unified_backend(fake_clients):
    async def run():
        engine = router()
        fake_clients["http://a"].online = False
        await engine.start()
        assert engine.health().status == HealthStatus.READY
        await engine.shutdown()
    asyncio.run(run())


def test_no_complete_serving_path_rejects_start(fake_clients):
    async def run():
        engine = router(pd=True)
        fake_clients["http://d"].online = False
        with pytest.raises(RuntimeError, match="complete"):
            await engine.start()
        await engine.shutdown()
    asyncio.run(run())


def test_router_pd_delegates_once_and_aborts_both_on_close(fake_clients, monkeypatch):
    async def run():
        engine = router(pd=True)
        calls = []
        async def run_pd(request, prefill, decode):
            calls.append((request, prefill.base_url, decode.base_url))
            yield TokenDelta(request.request_id, (1,), prompt_tokens=2)
            yield TokenDelta(request.request_id, (2,), finish_reason=FinishReason.LENGTH)
        monkeypatch.setattr("superinfer.disagg.orchestrate.run_pd", run_pd)
        await engine.start()
        try:
            stream = engine.generate(request())
            await anext(stream)
            await stream.aclose()
            assert calls == [(request(), "http://p", "http://d")]
            assert fake_clients["http://p"].aborted == fake_clients["http://d"].aborted == ["req"]
            deltas = [delta async for delta in engine.generate(request("full"))]
            assert len(deltas) == 2 and deltas[-1].finished
            assert await engine.flush_cache() == 6
        finally:
            await engine.shutdown()
    asyncio.run(run())


def test_pd_failure_cleans_up_both_backends(fake_clients, monkeypatch):
    async def run():
        engine = router(pd=True)
        async def run_pd(request, prefill, decode):
            raise RuntimeError("PD failed")
            yield
        monkeypatch.setattr("superinfer.disagg.orchestrate.run_pd", run_pd)
        await engine.start()
        try:
            with pytest.raises(RuntimeError, match="PD failed"):
                await anext(engine.generate(request()))
            assert not engine._active
            assert fake_clients["http://p"].aborted == fake_clients["http://d"].aborted == ["req"]
        finally:
            await engine.shutdown()
    asyncio.run(run())


def test_load_aggregates_and_max_model_len_is_safe_minimum(fake_clients):
    async def run():
        engine = router()
        fake_clients["http://a"].snapshot = EngineLoad(1, 2, 3, 10, (1,))
        fake_clients["http://b"].snapshot = EngineLoad(2, 3, 4, 20, (2,))
        fake_clients["http://b"].info = replace(fake_clients["http://b"].info, max_model_len=32)
        await engine.start()
        assert engine.load() == EngineLoad(3, 5, 7, 30, (1, 2))
        assert engine.info.max_model_len == 32
        await engine.shutdown()
    asyncio.run(run())

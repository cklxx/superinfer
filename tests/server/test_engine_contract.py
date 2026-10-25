"""Eight behaviours observable through the public Engine contract."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from superinfer.balance.policy import LeastLoadedInstancePolicy
from superinfer.engine.mpk import MPKEngine, MPKEngineConfig
from superinfer.engine.stub import StubEngine
from superinfer.engine.types import (
    DisaggSpec, EngineRequest, EngineRole, FinishReason, HealthStatus, SamplingSpec,
)
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.router.engine import BackendPools, RouterEngine
from superinfer.server.app import create_app


def request(name, *, ids=(7, 8), budget=5, stop=(), disagg=None):
    return EngineRequest(name, ids, SamplingSpec(budget, return_logprobs=True, top_logprobs=1,
                                               stop_token_ids=stop), disagg=disagg)


def test_engine_lifecycle():
    async def scenario():
        engine = StubEngine()
        assert engine.health().status == HealthStatus.STARTING
        await engine.start()
        assert engine.health().status == HealthStatus.READY
        assert await engine.flush_cache() == 0
        await engine.shutdown()
        await engine.shutdown()
        assert engine.health().status == HealthStatus.DRAINING
    asyncio.run(scenario())


def test_generation_has_one_terminal_and_aligned_usage():
    async def scenario():
        engine = StubEngine(draft_tokens=3)
        await engine.start()
        try:
            deltas = [delta async for delta in engine.generate(request("finish"))]
            assert [token for delta in deltas for token in delta.token_ids] == [7, 8, 7, 8, 7]
            assert all(delta.request_id == "finish" for delta in deltas)
            assert [delta.finished for delta in deltas] == [False] * (len(deltas) - 1) + [True]
            assert deltas[-1].finish_reason == FinishReason.LENGTH
            assert deltas[0].prompt_tokens == 2
            assert not any(delta.prompt_tokens or delta.cached_tokens for delta in deltas[1:])
            assert all(len(delta.logprobs) == len(delta.top_logprobs) == len(delta.token_ids) for delta in deltas)
            stopped = [delta async for delta in engine.generate(request("stop", stop=(8,)))]
            assert [token for delta in stopped for token in delta.token_ids] == [7, 8]
            assert stopped[-1].finish_reason == FinishReason.STOP
        finally:
            await engine.shutdown()
    asyncio.run(scenario())


def test_closing_stream_releases_request():
    async def scenario():
        engine = StubEngine()
        await engine.start()
        stream = engine.generate(request("close"))
        try:
            assert not (await anext(stream)).finished
            await stream.aclose()
            assert not await engine.abort("close")
            # EngineLoad is part of the public engine-to-router response.
            assert engine.load().num_running == engine.load().num_waiting == engine.load().kv_blocks_used == 0
            assert [delta async for delta in stream] == []
        finally:
            await stream.aclose()
            await engine.shutdown()
    asyncio.run(scenario())


def test_abort_terminates_once():
    async def scenario():
        engine = StubEngine()
        await engine.start()
        stream = engine.generate(request("abort"))
        try:
            assert not (await anext(stream)).finished
            assert await engine.abort("abort")
            rest = [delta async for delta in stream]
            assert rest[-1].finish_reason == FinishReason.ABORT
            assert sum(delta.finished for delta in rest) == 1
            assert not await engine.abort("abort")
        finally:
            await stream.aclose()
            await engine.shutdown()
    asyncio.run(scenario())


def test_duplicate_request_is_refused_without_losing_original():
    async def scenario():
        engine = StubEngine()
        await engine.start()
        original = engine.generate(request("duplicate"))
        duplicate = engine.generate(request("duplicate"))
        try:
            await anext(original)
            with pytest.raises(ValueError, match="duplicate"):
                await anext(duplicate)
            assert (await anext(original)).token_ids == (8,)
        finally:
            await duplicate.aclose()
            await original.aclose()
            await engine.shutdown()
    asyncio.run(scenario())


def test_context_limit_reports_prompt_too_long():
    async def scenario():
        engine = StubEngine(max_model_len=4)
        await engine.start()
        try:
            deltas = [delta async for delta in engine.generate(request("long", ids=(1,) * 4))]
            assert len(deltas) == 1
            assert deltas[0].token_ids == ()
            assert deltas[0].finish_reason == FinishReason.PROMPT_TOO_LONG
        finally:
            await engine.shutdown()
    asyncio.run(scenario())


def test_disaggregation_requires_a_prefill_or_decode_role():
    async def scenario():
        for role in EngineRole:
            engine = StubEngine(role=role)
            await engine.start()
            stream = engine.generate(request("disagg", disagg=DisaggSpec(1, "loopback://contract")))
            try:
                if role in (EngineRole.PREFILL, EngineRole.DECODE):
                    assert [delta async for delta in stream]
                    # The HTTP boundary requires the pair specification before
                    # a request reaches a prefill/decode engine.
                    app = create_app(StubEngine(role=role), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
                    with TestClient(app) as client:
                        response = client.post("/generate", json={"input_ids": [1],
                                                                "sampling": {"max_new_tokens": 2}})
                    assert response.status_code == 400
                    assert response.json()["error"]["type"] == "invalid_request_error"
                    assert "disaggregation" in response.json()["error"]["message"]
                else:
                    with pytest.raises(ValueError, match="disaggregation"):
                        await anext(stream)
            finally:
                await stream.aclose()
                await engine.shutdown()
    asyncio.run(scenario())


def test_engine_startup_refusals_are_visible(monkeypatch, tmp_path):
    # The one substituted collaborator is the router's remote instance client.
    class Backend:
        healthy_now = False
        role = EngineRole.UNIFIED

        def __init__(self, base_url, timeout_s):
            pass

        async def healthy(self):
            return self.healthy_now

        async def server_info(self):
            engine = StubEngine(role=self.role)
            return engine.info, engine.load()

        async def close(self):
            pass

    monkeypatch.setattr("superinfer.router.engine.InstanceClient", Backend)

    async def scenario():
        mpk = MPKEngine(MPKEngineConfig(str(tmp_path), "unsupported", "deepseek_v4_1", 16))
        with pytest.raises(RuntimeError, match="not ready"):
            await anext(mpk.generate(request("before-ready")))
        with pytest.raises(RuntimeError, match="checkpoint missing"):  # the runtime binds; the checkpoint is absent
            await mpk.start()
        assert mpk.health().status == HealthStatus.FAILED
        with pytest.raises(RuntimeError, match="cannot restart"):
            await mpk.start()
        await mpk.shutdown()

        missing = MPKEngine(MPKEngineConfig(str(tmp_path), "missing", "qwen3", 16))
        with pytest.raises(RuntimeError, match="needs a local checkpoint"):
            await missing.start()
        assert missing.health().status == HealthStatus.FAILED
        await missing.shutdown()

        policy = LeastLoadedInstancePolicy()
        router = RouterEngine(BackendPools(unified=("http://backend",)), policy, policy, 1)
        with pytest.raises(RuntimeError, match="no healthy complete backend"):
            await router.start()
        assert router.health().status == HealthStatus.FAILED
        await router.shutdown()

        Backend.healthy_now = True
        Backend.role = EngineRole.PREFILL
        incompatible = RouterEngine(BackendPools(unified=("http://backend",)), policy, policy, 1)
        with pytest.raises(ValueError, match="role.*expected"):
            await incompatible.start()
        assert incompatible.health().status == HealthStatus.FAILED
        await incompatible.shutdown()
    asyncio.run(scenario())

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from superinfer.engine import deepinfer_adapter as adapter
from superinfer.engine.types import EngineRequest, EngineRole, FinishReason, HealthStatus, ParallelLayout, SamplingSpec
from tests.server.adapter.fakes import Policy, failing_worker, fake_worker, silent_worker

# Frozen T-A1 check_engine from main f4a7eb9; prefer the shared suite after A is merged.
try:
    from tests.server.engine_contract import check_engine
except ModuleNotFoundError as exc:
    if exc.name != "tests.server.engine_contract":
        raise
    from tests.server.adapter._contract_snapshot import check_engine


def config(**kwargs):
    values = dict(
        model_path="/fake",
        served_model_name="fake",
        model_family="deepseek_v4_1",
        role=EngineRole.UNIFIED,
        parallel=ParallelLayout(2, 2),
        max_model_len=64,
        ipc_dir="/tmp",
    )
    values.update(kwargs)
    return adapter.DeepInferEngineConfig(**values)


def request(request_id="r", budget=3):
    return EngineRequest(request_id, (1, 2), SamplingSpec(budget))


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 12))


@pytest.mark.parametrize("role", [EngineRole.UNIFIED, EngineRole.PREFILL, EngineRole.DECODE])
def test_conformance(monkeypatch, role):
    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)
    transfer = None if role == EngineRole.UNIFIED else type("Transfer", (), {"endpoint": "loopback://fake"})()
    # Spawn requires a top-level picklable backend; SimpleNamespace provides that here.
    if transfer is not None:
        from types import SimpleNamespace

        transfer = SimpleNamespace(endpoint="loopback://fake")
    run(check_engine(lambda: adapter.DeepInferEngine(config(role=role), Policy(), transfer)))


def test_two_rank_choice_and_conversions(monkeypatch):
    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)

    async def scenario():
        policy = Policy()
        engine = adapter.DeepInferEngine(config(), policy, None)
        await engine.start()
        try:
            for i in range(4):
                spec = SamplingSpec(2, return_logprobs=True, top_logprobs=2)
                deltas = [d async for d in engine.generate(replace(request(str(i)), sampling=spec))]
                assert [d.token_ids for d in deltas] == [(1,), (2,)]
                assert deltas[0].prompt_tokens == 2 and deltas[1].prompt_tokens == 0
                assert deltas[0].logprobs == (-0.25,)
                assert len(deltas[0].top_logprobs[0]) == 2
            assert [call[1][i % 2].dp_rank for i, call in enumerate(policy.calls)] == [0, 1, 0, 1]
            assert engine.info.block_size == 8 and engine.info.max_model_len == 64
            assert engine.load().kv_blocks_total == 64
            assert await engine.flush_cache() == 0
            assert await engine.flush_cache() == 0
        finally:
            directory = engine._directory
            await engine.shutdown()
            assert not Path(directory).exists()
            assert not engine._processes

    run(scenario())


def test_worker_failure_unblocks_stream_and_flush(monkeypatch):
    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)

    async def scenario():
        engine = adapter.DeepInferEngine(config(), Policy(), None)
        await engine.start()
        try:
            with pytest.raises(RuntimeError, match="fake native failure"):
                await anext(engine.generate(request("failure")))
            assert engine.health().status == HealthStatus.FAILED
            with pytest.raises(RuntimeError, match="not ready"):
                await engine.flush_cache()
        finally:
            await engine.shutdown()

    run(scenario())


def test_worker_exit_detected(monkeypatch):
    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)

    async def scenario():
        engine = adapter.DeepInferEngine(config(), Policy(), None)
        await engine.start()
        try:
            with pytest.raises(RuntimeError, match="exited with code 7"):
                await anext(engine.generate(request("crash")))
            assert engine.health().status == HealthStatus.FAILED
        finally:
            await engine.shutdown()

    run(scenario())


@pytest.mark.parametrize("worker, error", [(failing_worker, RuntimeError), (silent_worker, TimeoutError)])
def test_failed_start_cleans_up(monkeypatch, worker, error):
    monkeypatch.setattr(adapter, "run_engine_worker", worker)

    async def scenario():
        engine = adapter.DeepInferEngine(config(env={"SUPERINFER_WORKER_START_TIMEOUT_S": ".4"}), Policy(), None)
        with pytest.raises(error):
            await engine.start()
        assert engine.health().status == HealthStatus.FAILED
        assert not engine._processes and engine._transport is None and engine._directory is None
        await engine.shutdown()

    run(scenario())


def test_shutdown_aborts_active_stream(monkeypatch):
    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)

    async def scenario():
        engine = adapter.DeepInferEngine(config(), Policy(), None)
        await engine.start()
        stream = engine.generate(request(budget=50))
        assert not (await anext(stream)).finished
        await engine.shutdown()
        rest = [d async for d in stream]
        assert len(rest) == 1 and rest[0].finish_reason == FinishReason.ABORT
        await engine.shutdown()
        assert await engine.abort("r") is False

    run(scenario())


def test_unported_family_fails_before_spawn():
    async def scenario():
        engine = adapter.DeepInferEngine(config(model_family="kimi_k3"), Policy(), None)
        with pytest.raises(ValueError, match="no DeepInfer engine architecture"):
            await engine.start()
        assert not engine._processes

    run(scenario())


def test_generate_before_ready():
    async def scenario():
        engine = adapter.DeepInferEngine(config(), Policy(), None)
        with pytest.raises(RuntimeError, match="not ready"):
            await anext(engine.generate(request()))
        await engine.shutdown()

    run(scenario())


def test_concurrent_requests_and_flush(monkeypatch):
    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)

    async def scenario():
        engine = adapter.DeepInferEngine(config(), Policy(), None)
        await engine.start()
        try:

            async def collect(rid):
                return [d async for d in engine.generate(request(rid, budget=5))]

            results = await asyncio.gather(*(collect(str(i)) for i in range(6)), engine.flush_cache(), engine.flush_cache())
            assert all(len(deltas) == 5 and deltas[-1].finished for deltas in results[:6])
            assert results[-2:] == [0, 0]
            assert engine.load().num_running == 0
        finally:
            await engine.shutdown()

    run(scenario())


def test_cancel_pending_stream_releases_request(monkeypatch):
    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)

    async def scenario():
        engine = adapter.DeepInferEngine(config(), Policy(), None)
        await engine.start()
        try:
            stream = engine.generate(request(budget=50))
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0.005)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert await engine.abort("r") is False
            assert engine.load().num_running == 0
            await stream.aclose()
        finally:
            await engine.shutdown()

    run(scenario())


def test_cancel_flush_does_not_mix_reply_rounds(monkeypatch):
    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)

    async def scenario():
        engine = adapter.DeepInferEngine(config(), Policy(), None)
        await engine.start()
        try:
            first = asyncio.create_task(engine.flush_cache())
            await asyncio.sleep(0)
            first.cancel()
            second = asyncio.create_task(engine.flush_cache())
            with pytest.raises(asyncio.CancelledError):
                await first
            assert await second == 0
        finally:
            await engine.shutdown()

    run(scenario())


def test_closing_finished_old_stream_does_not_abort_reused_id(monkeypatch):
    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)

    async def scenario():
        engine = adapter.DeepInferEngine(config(), Policy(), None)
        await engine.start()
        try:
            old = engine.generate(request(budget=2))
            await anext(old)
            await asyncio.sleep(0.1)
            current = engine.generate(request(budget=50))
            await anext(current)
            await old.aclose()
            assert await engine.abort("r") is True
            assert (await anext(current)).finish_reason == FinishReason.ABORT
            await current.aclose()
        finally:
            await engine.shutdown()

    run(scenario())


@pytest.mark.parametrize("env,ok,rejected", [({}, 5, 3), ({"DEEPINFER_USE_NEXTN_DECODE": "0"}, 0, 5)])
def test_draft_length_is_process_wide(monkeypatch, env, ok, rejected):
    from superinfer.engine.types import SpeculationSpec

    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)

    async def scenario():
        engine = adapter.DeepInferEngine(config(env=env), Policy(), None)
        await engine.start()
        try:
            deltas = [d async for d in engine.generate(replace(request("ok"), speculation=SpeculationSpec(ok)))]
            assert deltas[-1].finished
            with pytest.raises(ValueError, match="process-wide"):
                await anext(engine.generate(replace(request("no"), speculation=SpeculationSpec(rejected))))
        finally:
            await engine.shutdown()

    run(scenario())

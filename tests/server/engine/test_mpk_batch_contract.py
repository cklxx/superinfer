"""The shared Engine contract (tests/server/engine_contract.py) on MPKEngine, for both device boundaries.

A per-request step() backend runs through _StepAdapter; a batch backend returns logits rows
that the engine samples greedily. execute_step itself is checked for alignment and greedy values.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from superinfer.balance.policy import RoundRobinRankPolicy
from superinfer.engine import mpk
from superinfer.engine.deepinfer_adapter import DeepInferEngine, DeepInferEngineConfig
from superinfer.engine.types import EngineRequest, EngineRole, FinishReason, ParallelLayout, SamplingSpec
from tests.server.engine_contract import check_engine

VOCAB = 8


class StepBackend:
    def __init__(self):
        self.live = set()

    async def start(self):
        pass

    async def shutdown(self):
        assert not self.live

    async def submit(self, request):
        self.live.add(request.request_id)

    async def step(self, request_id):
        await asyncio.sleep(0)
        return mpk._Step(1)

    async def release(self, request_id):
        self.live.discard(request_id)


class LogitsBackend(StepBackend):
    """Row i of every batch prefers token (last + 1) % VOCAB."""

    async def execute_step(self, batch):
        await asyncio.sleep(0)
        rows = []
        for state in batch:
            last = state.token_ids[-1] if state.token_ids else state.request.input_ids[-1]
            row = [0.0] * VOCAB
            row[(last + 1) % VOCAB] = 2.0
            rows.append(row)
        return rows


def make(monkeypatch, backend, batch=1):
    monkeypatch.setattr(mpk, "_create_backend", lambda config: backend)
    return lambda: mpk.MPKEngine(mpk.MPKEngineConfig("unused-model", "unused-model", "deepseek_v4_1", 16, batch))


def test_mpk_contract_and_batch_outputs(monkeypatch):
    for backend in (StepBackend, LogitsBackend):
        try:
            with monkeypatch.context() as patch:
                asyncio.run(check_engine(make(patch, backend())))
        except BaseException as exc:
            exc.add_note(f"engine contract backend: {backend.__name__}")
            raise
    try:
        check_execute_step_aligns_rows_and_samples_greedily(monkeypatch)
    except BaseException as exc:
        exc.add_note("engine contract case: execute_step row alignment and greedy outputs")
        raise


def check_execute_step_aligns_rows_and_samples_greedily(monkeypatch):
    device = LogitsBackend()
    engine = make(monkeypatch, device, batch=2)()

    async def scenario():
        await engine.start()
        try:
            states = [
                mpk.RequestState(EngineRequest("a", (3,), SamplingSpec(2, return_logprobs=True, top_logprobs=2)), 1, 2),
                mpk.RequestState(EngineRequest("b", (6, 7), SamplingSpec(1)), 2, 1),
            ]
            for state in states:
                await device.submit(state.request)
            deltas = await engine.execute_step(states)
            assert [(d.request_id, d.token_ids, d.prompt_tokens, d.finish_reason) for d in deltas] == [
                ("a", (4,), 1, None), ("b", (0,), 2, FinishReason.LENGTH),
            ]
            norm = math.log(math.exp(2.0) + VOCAB - 1)
            assert deltas[0].logprobs == pytest.approx((2.0 - norm,))
            top = deltas[0].top_logprobs[0]
            assert [t.token_id for t in top] == [4, 0] and top[1].logprob == pytest.approx(-norm)
            assert deltas[1].logprobs is None
            deltas = await engine.execute_step(states[:1])
            assert deltas[0].token_ids == (5,) and deltas[0].prompt_tokens == 0
            assert deltas[0].finish_reason == FinishReason.LENGTH
            for state in states:
                await device.release(state.request.request_id)
        finally:
            await engine.shutdown()

    asyncio.run(scenario())


def check_misaligned_backend_batch_fails_the_engine(monkeypatch):
    class Short(LogitsBackend):
        async def execute_step(self, batch):
            return (await super().execute_step(batch))[:-1]

    engine = make(monkeypatch, Short())()

    async def scenario():
        await engine.start()
        with pytest.raises(RuntimeError, match="0 rows for a batch of 1"):
            [d async for d in engine.generate(EngineRequest("r", (1,), SamplingSpec(2)))]
        assert engine.health().status.value == "failed"
        await engine.shutdown()

    asyncio.run(scenario())


def check_abort_mid_batch_waits_for_the_shared_step(monkeypatch):
    """Releasing one row of a two-row batch never cancels the other row's device work."""
    gate = asyncio.Event()
    entered = asyncio.Event()

    class Slow(LogitsBackend):
        async def execute_step(self, batch):
            if len(batch) == 2:
                entered.set()
                await gate.wait()
            return await super().execute_step(batch)

    device = Slow()
    engine = make(monkeypatch, device, batch=2)()

    async def scenario():
        await engine.start()
        try:
            a = engine.generate(EngineRequest("a", (1,), SamplingSpec(3)))
            b = engine.generate(EngineRequest("b", (2,), SamplingSpec(3)))
            first_a, first_b = asyncio.create_task(anext(a)), asyncio.create_task(anext(b))
            await asyncio.wait_for(entered.wait(), timeout=1)
            aborted = asyncio.create_task(engine.abort("a"))
            await asyncio.sleep(0.01)
            assert not aborted.done()  # the shared device step has not completed
            gate.set()
            assert await aborted
            assert (await first_a).finish_reason == FinishReason.ABORT
            assert (await first_b).token_ids == (3,)
            rest = [d async for d in b]
            assert [t for d in rest for t in d.token_ids] == [4, 5]
            assert engine.load().num_running == 0
        finally:
            await engine.shutdown()

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


def check_abort_returns_while_the_other_row_keeps_streaming(monkeypatch):
    """Abort waits for the step its row is in, not for the other request to finish."""
    entered = asyncio.Event()

    class Slow(LogitsBackend):
        async def execute_step(self, batch):
            if len(batch) == 2:
                entered.set()
            await asyncio.sleep(0.005)
            return await super().execute_step(batch)

    device = Slow()
    engine = make(monkeypatch, device, batch=2)()

    async def scenario():
        await engine.start()
        try:
            async def drain(rid, budget):
                return [d async for d in engine.generate(EngineRequest(rid, (1,), SamplingSpec(budget)))]

            a = asyncio.create_task(drain("a", 14))
            b = asyncio.create_task(drain("b", 14))
            await asyncio.wait_for(entered.wait(), timeout=1)
            assert await asyncio.wait_for(engine.abort("a"), timeout=1)
            assert not b.done()
            assert (await a)[-1].finish_reason == FinishReason.ABORT
            assert len([t for d in await b for t in d.token_ids]) == 14
        finally:
            await engine.shutdown()

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


def check_deepinfer_explicit_startup_refusals(tmp_path: Path) -> None:
    """Constructor settings cross the real spawn/IPC boundary before any native imports."""
    base = DeepInferEngineConfig(
        model_path=str(tmp_path),
        served_model_name="fixture",
        model_family="deepseek_v4_1",
        role=EngineRole.UNIFIED,
        parallel=ParallelLayout(),
        worker_start_timeout_s=10,
    )
    profile = tmp_path / "profile.json"

    async def scenario():
        for name, data, overrides, expected in (
            ("unsupported precision", {"precision": "bf16"}, {}, "precision profile 'bf16' is not built"),
            ("unknown profile field", {"unknown": True}, {}, "profile accepts only"),
            ("profile boolean required", {"force_unfused_attention": "false"}, {}, "must be a boolean"),
            ("prefix cache requested", {}, {"prefix_cache": True}, "prefix reuse is unavailable"),
        ):
            profile.write_text(json.dumps(data))
            config = replace(base, profile=str(profile), **overrides)
            engine = DeepInferEngine(config, RoundRobinRankPolicy(), None)
            try:
                with pytest.raises(RuntimeError, match=expected):
                    await engine.start()
                assert engine.health().status.value == "failed"
            except BaseException as exc:
                exc.add_note(f"explicit engine configuration: {name}")
                raise
            finally:
                await engine.shutdown()

        # A tiny explicit deadline exercises startup cancellation and worker cleanup.
        engine = DeepInferEngine(replace(base, prefix_cache=True, worker_start_timeout_s=0.000001), RoundRobinRankPolicy(), None)
        try:
            with pytest.raises(TimeoutError):
                await engine.start()
            assert engine.health().status.value == "failed"
        finally:
            await engine.shutdown()

    asyncio.run(scenario())
    for overrides, expected in (
        ({"worker_start_timeout_s": 0}, "positive and finite"),
        ({"worker_start_timeout_s": float("nan")}, "positive and finite"),
        ({"force_unfused_attention": "false"}, "must be a boolean or None"),
        ({"prefix_cache": "false"}, "must be a boolean"),
        ({"draft_tokens": -1}, "nonnegative integer"),
    ):
        with pytest.raises(ValueError, match=expected):
            DeepInferEngine(replace(base, **overrides), RoundRobinRankPolicy(), None)


def test_engine_startup_batch_failure_and_abort_boundaries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for check in (
        check_misaligned_backend_batch_fails_the_engine,
        check_abort_mid_batch_waits_for_the_shared_step,
        check_abort_returns_while_the_other_row_keeps_streaming,
    ):
        try:
            with monkeypatch.context() as patch:
                check(patch)
        except BaseException as exc:
            exc.add_note(f"batch failure case: {check.__name__}")
            raise
    # A launcher-visible device identifier suffices: all cases refuse before native imports.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    check_deepinfer_explicit_startup_refusals(tmp_path)

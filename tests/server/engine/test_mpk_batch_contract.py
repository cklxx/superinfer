"""The shared Engine contract (tests/server/engine_contract.py) on MPKEngine, for both device boundaries.

A per-request step() backend runs through _StepAdapter; a batch backend returns logits rows
that the engine samples greedily. execute_step itself is checked for alignment and greedy values.
"""

from __future__ import annotations

import asyncio
import math

import pytest

from superinfer.engine import mpk
from superinfer.engine.types import EngineRequest, FinishReason, SamplingSpec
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
    """Row i of every batch prefers token (last + 1) % VOCAB; records each batch's request ids."""

    def __init__(self):
        super().__init__()
        self.batches = []

    async def execute_step(self, batch):
        await asyncio.sleep(0)
        self.batches.append([state.request.request_id for state in batch])
        rows = []
        for state in batch:
            last = state.token_ids[-1] if state.token_ids else state.request.input_ids[-1]
            row = [0.0] * VOCAB
            row[(last + 1) % VOCAB] = 2.0
            rows.append(row)
        return rows


def make(monkeypatch, backend, batch=1):
    monkeypatch.setattr(mpk, "_create_backend", lambda config: backend)
    return lambda: mpk.MPKEngine(mpk.MPKEngineConfig("fake", "fake", "deepseek_v4_1", 16, batch))


@pytest.mark.parametrize("backend", [StepBackend, LogitsBackend])
def test_mpk_contract_holds_for_step_and_batch_backends(monkeypatch, backend):
    asyncio.run(check_engine(make(monkeypatch, backend())))


def test_execute_step_aligns_rows_and_samples_greedily(monkeypatch):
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
            assert device.batches == [["a", "b"]]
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


def test_misaligned_backend_batch_fails_the_engine(monkeypatch):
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


def test_abort_mid_batch_waits_for_the_shared_step(monkeypatch):
    """Releasing one row of a two-row batch never cancels the other row's device work."""
    gate = asyncio.Event()

    class Slow(LogitsBackend):
        async def execute_step(self, batch):
            if len(batch) == 2:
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
            await asyncio.sleep(0.01)
            aborted = asyncio.create_task(engine.abort("a"))
            await asyncio.sleep(0.01)
            assert not aborted.done() and "a" in device.live  # the shared step is still on the device
            gate.set()
            assert await aborted
            assert (await first_a).finish_reason == FinishReason.ABORT
            assert (await first_b).token_ids == (3,)
            rest = [d async for d in b]
            assert [t for d in rest for t in d.token_ids] == [4, 5]
            assert device.batches == [["a", "b"], ["b"], ["b"]]
            assert not device.live
        finally:
            await engine.shutdown()

    asyncio.run(scenario())


def test_abort_returns_while_the_other_row_keeps_streaming(monkeypatch):
    """Abort waits for the step its row is in, not for the other request to finish."""
    class Slow(LogitsBackend):
        async def execute_step(self, batch):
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
            await asyncio.sleep(0.012)  # both rows are stepping together
            assert ["a", "b"] in device.batches
            assert await asyncio.wait_for(engine.abort("a"), timeout=1)
            assert not b.done()
            assert (await a)[-1].finish_reason == FinishReason.ABORT
            assert len([t for d in await b for t in d.token_ids]) == 14
            assert device.batches[-1] == ["b"]
        finally:
            await engine.shutdown()

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))

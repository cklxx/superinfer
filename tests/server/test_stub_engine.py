from __future__ import annotations

import asyncio

import pytest

from superinfer.engine.base import Engine
from superinfer.engine.stub import StubEngine
from superinfer.engine.types import EngineRequest, FinishReason, HealthStatus, SamplingSpec


def _run(coro):
    return asyncio.run(coro)


async def _collect(engine: StubEngine, request: EngineRequest):
    return [d async for d in engine.generate(request)]


def _req(ids, max_new_tokens=4, stop=(), rid="r"):
    return EngineRequest(rid, tuple(ids), SamplingSpec(max_new_tokens=max_new_tokens, stop_token_ids=tuple(stop)))


def test_satisfies_engine_protocol():
    assert isinstance(StubEngine(), Engine)


def test_lifecycle():
    e = StubEngine()
    assert e.health().status == HealthStatus.STARTING
    _run(e.start())
    assert e.health().status == HealthStatus.READY


def test_replays_prompt_until_length():
    e = StubEngine()
    deltas = _run(_collect(e, _req([7, 8, 9], max_new_tokens=5)))
    assert [t for d in deltas for t in d.token_ids] == [7, 8, 9, 7, 8]
    assert deltas[0].prompt_tokens == 3
    assert deltas[-1].finish_reason == FinishReason.LENGTH and deltas[-1].finished
    assert not any(d.finished for d in deltas[:-1])


def test_stop_token():
    deltas = _run(_collect(StubEngine(), _req([1, 2, 3], max_new_tokens=10, stop=[2])))
    assert [t for d in deltas for t in d.token_ids] == [1, 2]
    assert deltas[-1].finish_reason == FinishReason.STOP


def test_prompt_too_long():
    deltas = _run(_collect(StubEngine(max_model_len=4), _req([1, 2, 3, 4])))
    assert len(deltas) == 1 and deltas[0].finish_reason == FinishReason.PROMPT_TOO_LONG


def test_abort():
    async def scenario():
        e = StubEngine(step_delay_s=0.01)
        gen = e.generate(_req([1], max_new_tokens=1000))
        first = await anext(gen)
        assert await e.abort("r")
        rest = [d async for d in gen]
        return first, rest, await e.abort("r")

    first, rest, second_abort = _run(scenario())
    assert first.token_ids == (1,)
    assert rest[-1].finish_reason == FinishReason.ABORT
    assert second_abort is False


def test_duplicate_request_id():
    async def scenario():
        e = StubEngine(step_delay_s=0.01)
        gen = e.generate(_req([1], max_new_tokens=100))
        await anext(gen)
        with pytest.raises(ValueError):
            await anext(e.generate(_req([1])))
        await gen.aclose()

    _run(scenario())

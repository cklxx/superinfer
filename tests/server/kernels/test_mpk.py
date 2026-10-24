"""CPU conformance for MPK; no Mirage, torch, model files or GPU required.

The round-1 tree has no shared T-A1 check_engine helper yet. check_engine below
executes all six frozen Engine contract items, independently of fake token values.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from superinfer.engine import mpk
from superinfer.engine.base import Engine
from superinfer.engine.types import (
    DisaggSpec, EngineRequest, EngineRole, FinishReason, HealthStatus,
    SamplingSpec, StructuredOutputKind, StructuredOutputSpec, TopLogprob,
)


class FakeDevice:
    """Tracks allocations and cancellation; replays prompt tokens deterministically."""

    def __init__(self):
        self.requests = {}
        self.positions = {}
        self.released = []
        self.starts = 0
        self.stops = 0
        self.entered = asyncio.Event()
        self.proceed = asyncio.Event()
        self.proceed.set()
        self.submit_proceed = asyncio.Event()
        self.submit_proceed.set()
        self.submit_entered = asyncio.Event()
        self.failure = None
        self.eos = None

    async def start(self):
        self.starts += 1

    async def shutdown(self):
        self.stops += 1
        assert not self.requests

    async def submit(self, request):
        assert request.request_id not in self.requests
        self.requests[request.request_id] = request
        self.positions[request.request_id] = 0
        self.submit_entered.set()
        await self.submit_proceed.wait()

    async def step(self, request_id):
        self.entered.set()
        await self.proceed.wait()
        if self.failure:
            raise self.failure
        request = self.requests[request_id]
        index = self.positions[request_id]
        self.positions[request_id] += 1
        prompt = request.input_ids or (17,)
        token = prompt[index % len(prompt)]
        return mpk._Step(token, eos=token == self.eos, logprob=-0.25, top_logprobs=(TopLogprob(token, -0.25),))

    async def release(self, request_id):
        assert request_id not in self.released or request_id in self.requests
        self.released.append(request_id)
        self.requests.pop(request_id, None)
        self.positions.pop(request_id, None)


def request(rid="r", ids=(7, 8, 9), budget=5, **sampling):
    return EngineRequest(rid, ids, SamplingSpec(max_new_tokens=budget, **sampling))


async def collect(engine, req):
    return [delta async for delta in engine.generate(req)]


def assert_terminal(deltas, reason):
    assert deltas
    assert [delta.finish_reason for delta in deltas if delta.finished] == [reason]
    assert deltas[-1].finish_reason == reason
    assert all(delta.prompt_tokens == delta.cached_tokens == 0 for delta in deltas[1:])


@pytest.fixture
def device(monkeypatch):
    backend = FakeDevice()
    monkeypatch.setattr(mpk, "_create_backend", lambda config: backend)
    return backend


def engine(batch=1):
    return mpk.MPKEngine(mpk.MPKEngineConfig("fake", "fake-model", "deepseek_v4_1", 16, batch))


async def check_engine(e, device):
    """All six numbered items in docs/internal-api.md, section 2."""
    assert isinstance(e, Engine)
    assert e.info.engine == "mpk" and e.info.role == EngineRole.UNIFIED
    assert e.health().status == HealthStatus.STARTING
    await e.start()
    assert e.health().status == HealthStatus.READY
    try:
        # 1: exactly one terminal delta, at the end; first-delta-only usage.
        deltas = await collect(e, request())
        assert_terminal(deltas, FinishReason.LENGTH)
        assert deltas[0].prompt_tokens == 3
        assert not device.requests
        # 2: early close releases allocation without more output.
        stream = e.generate(request(budget=10))
        await anext(stream)
        assert e.load().num_running == 1 and device.requests
        await stream.aclose()
        assert not device.requests and e.load().num_running == 0
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        # 3: abort emits exactly one final ABORT and frees KV immediately.
        stream = e.generate(request())
        first = await anext(stream)
        assert await e.abort("r")
        assert not await e.abort("r")
        assert not device.requests and e.load().num_running == 0
        assert_terminal([first, *[d async for d in stream]], FinishReason.ABORT)
        assert not await e.abort("r") and not await e.abort("unknown")
        # 4: duplicate in-flight ids raise without disturbing the first stream.
        stream = e.generate(request())
        await anext(stream)
        with pytest.raises(ValueError, match="duplicate"):
            await anext(e.generate(request()))
        await stream.aclose()
        # 5: context-sized and larger prompts return an empty terminal, no submit.
        for size in (e.info.max_model_len, e.info.max_model_len + 1):
            before = len(device.released)
            deltas = await collect(e, request(ids=(1,) * size))
            assert len(deltas) == 1 and deltas[0].token_ids == ()
            assert_terminal(deltas, FinishReason.PROMPT_TOO_LONG)
            assert len(device.released) == before
        # 6: UNIFIED rejects disagg rather than ignoring it.
        with pytest.raises(ValueError, match="disagg"):
            await collect(e, replace(request(), disagg=DisaggSpec(1, "http://prefill")))
        assert await e.flush_cache() == 0
    finally:
        await e.shutdown()
        await e.shutdown()
    assert not device.requests and device.stops == 1


def test_engine_conformance(device):
    asyncio.run(check_engine(engine(), device))


def test_deterministic_logprobs_and_sampling_forwarding(device):
    async def scenario():
        e = engine()
        await e.start()
        req = request(return_logprobs=True, top_logprobs=1, seed=42, temperature=0.0)
        stream = e.generate(req)
        first = await anext(stream)
        assert device.requests["r"] is req
        deltas = [first, *[d async for d in stream]]
        assert [t for d in deltas for t in d.token_ids] == [7, 8, 9, 7, 8]
        assert all(d.logprobs == (-0.25,) and len(d.top_logprobs) == len(d.token_ids) for d in deltas)
        assert_terminal(deltas, FinishReason.LENGTH)
        await e.shutdown()
    asyncio.run(scenario())


@pytest.mark.parametrize("ignore_eos,explicit_stop,reason", [
    (False, False, FinishReason.STOP), (True, False, FinishReason.LENGTH), (True, True, FinishReason.STOP),
])
def test_eos_and_explicit_stop(device, ignore_eos, explicit_stop, reason):
    async def scenario():
        e = engine()
        await e.start()
        device.eos = 8
        deltas = await collect(e, request(ignore_eos=ignore_eos, stop_token_ids=(8,) if explicit_stop else ()))
        assert_terminal(deltas, reason)
        assert len(deltas) == (2 if reason == FinishReason.STOP else 5)
        await e.shutdown()
    asyncio.run(scenario())


@pytest.mark.parametrize("ids,budget,expected", [((1,) * 14, 10, 2), ((1,), 0, 0), ((), 3, 3)])
def test_context_budget_zero_budget_and_empty_prompt(device, ids, budget, expected):
    async def scenario():
        e = engine()
        await e.start()
        deltas = await collect(e, request(ids=ids, budget=budget))
        assert_terminal(deltas, FinishReason.LENGTH)
        assert sum(len(d.token_ids) for d in deltas) == expected
        assert not device.requests
        await e.shutdown()
    asyncio.run(scenario())


def test_shutdown_suspended_stream_and_idempotent_lifecycle(device):
    async def scenario():
        e = engine()
        await asyncio.gather(e.start(), e.start())
        assert device.starts == 1
        stream = e.generate(request())
        await anext(stream)
        await asyncio.gather(e.shutdown(), e.shutdown())
        assert e.health().status == HealthStatus.DRAINING
        assert e.load().num_running == 0 and not device.requests
        assert_terminal([d async for d in stream], FinishReason.ABORT)
        assert device.stops == 1
        with pytest.raises(RuntimeError, match="restart"):
            await e.start()
        with pytest.raises(RuntimeError, match="not ready"):
            await collect(e, request())
    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["submit", "step"])
@pytest.mark.parametrize("action", ["abort", "shutdown", "cancel"])
def test_interrupt_pending_device_work(device, phase, action):
    async def scenario():
        e = engine()
        await e.start()
        if phase == "submit":
            device.submit_proceed.clear()
            entered = device.submit_entered
        else:
            device.proceed.clear()
            entered = device.entered
        stream = e.generate(request())
        pending = asyncio.create_task(anext(stream))
        await asyncio.wait_for(entered.wait(), timeout=1)
        if action == "cancel":
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            if action == "abort":
                assert await e.abort("r")
            else:
                await e.shutdown()
            delta = await asyncio.wait_for(pending, timeout=1)
            assert delta.finish_reason == FinishReason.ABORT and delta.prompt_tokens == 3
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
        assert device.released == ["r"] and not device.requests
        assert e.load().num_running == 0
        await e.shutdown()
    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


def test_capacity_and_concurrent_request_isolation(device):
    async def scenario():
        e = engine(batch=2)
        await e.start()
        first = e.generate(request("a"))
        second = e.generate(request("b", ids=(4,)))
        await asyncio.gather(anext(first), anext(second))
        assert e.load().num_running == 2
        assert_terminal(await collect(e, request("overflow")), FinishReason.OUT_OF_RESOURCES)
        assert await e.abort("a")
        assert set(device.requests) == {"b"}
        assert_terminal([d async for d in first], FinishReason.ABORT)
        assert_terminal([d async for d in second], FinishReason.LENGTH)
        assert not device.requests
        await e.shutdown()
    asyncio.run(scenario())


def test_terminal_id_can_be_reused_before_old_iterator_closes(device):
    async def scenario():
        e = engine()
        await e.start()
        old = e.generate(request(budget=1))
        assert (await anext(old)).finished
        assert not await e.abort("r")
        new = e.generate(request())
        await anext(new)
        await old.aclose()
        assert e.load().num_running == 1
        await new.aclose()
        await e.shutdown()
    asyncio.run(scenario())


def test_device_failure_cleans_request_and_marks_health(device):
    async def scenario():
        e = engine()
        await e.start()
        device.failure = RuntimeError("device failed")
        with pytest.raises(RuntimeError, match="device failed"):
            await collect(e, request())
        assert e.health().status == HealthStatus.FAILED
        assert "device failed" in e.health().detail
        assert not device.requests and e.load().num_running == 0
        await e.shutdown()
    asyncio.run(scenario())


def test_unconfigured_backend_fails_clearly_without_importing_mirage():
    async def scenario():
        e = engine()
        with pytest.raises(RuntimeError, match="verified Mirage MPK model adapter"):
            await e.start()
        assert e.health().status == HealthStatus.FAILED
        await e.shutdown()
        await e.shutdown()
    asyncio.run(scenario())


def test_start_failure_closes_partial_backend(device, monkeypatch):
    async def fail():
        raise RuntimeError("compile failed")
    monkeypatch.setattr(device, "start", fail)
    async def scenario():
        e = engine()
        with pytest.raises(RuntimeError, match="compile failed"):
            await e.start()
        assert e.health().status == HealthStatus.FAILED
        assert device.stops == 1
        await e.shutdown()
        assert device.stops == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("extra", [
    {"images": (b"image",)},
    {"sampling": SamplingSpec(3, structured_output=StructuredOutputSpec(StructuredOutputKind.REGEX, ".*"))},
    {"sampling": SamplingSpec(-1)},
])
def test_unsupported_request_does_not_allocate(device, extra):
    async def scenario():
        e = engine()
        await e.start()
        with pytest.raises(ValueError):
            await collect(e, replace(request(), **extra))
        assert not device.requests and not device.released
        assert e.health().status == HealthStatus.READY
        await e.shutdown()
    asyncio.run(scenario())


def test_abort_during_terminal_release_wins_over_length(device, monkeypatch):
    async def scenario():
        e = engine()
        await e.start()
        entered = asyncio.Event()
        proceed = asyncio.Event()
        original = device.release
        async def release(rid):
            entered.set()
            await proceed.wait()
            await original(rid)
        monkeypatch.setattr(device, "release", release)
        stream = e.generate(request(budget=1))
        pending = asyncio.create_task(anext(stream))
        await entered.wait()
        abort = asyncio.create_task(e.abort("r"))
        await asyncio.sleep(0)
        proceed.set()
        assert await abort
        delta = await pending
        assert delta.finish_reason == FinishReason.ABORT
        assert delta.token_ids == ()
        assert not device.requests
        await stream.aclose()
        await e.shutdown()
    asyncio.run(asyncio.wait_for(scenario(), timeout=3))

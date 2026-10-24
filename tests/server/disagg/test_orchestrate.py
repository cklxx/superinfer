from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from superinfer.disagg import orchestrate
from superinfer.disagg.orchestrate import mint_room, run_pd
from superinfer.engine.stub import StubEngine
from superinfer.engine.types import EngineRequest, EngineRole, FinishReason, SamplingSpec, TokenDelta
from tests.server.disagg.stub_roles import EngineClient, RoleStub


def request(**sampling):
    return EngineRequest("r", (17, 22, 35), SamplingSpec(max_new_tokens=7, **sampling),
                         images=(b"image",), arrival_time=12.5)


def clients():
    return EngineClient(RoleStub(EngineRole.PREFILL)), EngineClient(RoleStub(EngineRole.DECODE))


async def collect(stream):
    return [delta async for delta in stream]


def test_mint_room_random_63_bit_ids():
    rooms = [mint_room() for _ in range(2000)]
    assert len(set(rooms)) == len(rooms)
    assert all(0 <= room < 1 << 63 for room in rooms)


@pytest.mark.parametrize("sampling", [
    {}, {"return_logprobs": True, "top_logprobs": 2, "seed": 19},
    {"stop_token_ids": (22,)}, {"stop_token_ids": (17,)},
    {"stop_token_ids": (17,), "ignore_eos": True},
])
def test_pd_output_equals_unified_stub_and_handoff_uses_host_buffers(sampling):
    async def check():
        prefill, decode = clients()
        original = request(**sampling)
        expected = await collect(StubEngine().generate(original))
        actual = await asyncio.wait_for(collect(run_pd(original, prefill, decode)), 1)
        assert actual == expected
        p, d = prefill.requests[0], decode.requests[0]
        assert p.disagg == d.disagg
        assert p.disagg.prefill_endpoint == prefill.engine.backend.endpoint
        assert p.sampling == replace(original.sampling, max_new_tokens=1)
        assert d == replace(original, disagg=p.disagg)
        assert p.images == original.images and p.arrival_time == original.arrival_time
        assert original.disagg is None and original.sampling.max_new_tokens == 7
        assert decode.engine.received == [(p.disagg.room, original.input_ids, original.input_ids[0])]
        assert sum(delta.finished for delta in actual) == 1
        assert actual[-1].finished
        assert prefill.aborts == decode.aborts == []
        for client in (prefill, decode):
            assert client.engine.load().num_running == 0
            with pytest.raises(KeyError):
                client.engine.backend.poll(p.disagg.room)
        assert p.disagg.room not in orchestrate._active_rooms
    asyncio.run(check())


def test_multiple_requests_share_backends_with_isolated_rooms(monkeypatch):
    async def check():
        prefill, decode = clients()
        values = iter([91, 91, 92, 93])
        monkeypatch.setattr(orchestrate.secrets, "randbits", lambda bits: next(values))
        requests = [replace(request(), request_id=f"r{i}") for i in range(3)]
        outputs = await asyncio.wait_for(asyncio.gather(*[
            collect(run_pd(item, prefill, decode)) for item in requests
        ]), 1)
        for item, output in zip(requests, outputs, strict=True):
            assert output == await collect(StubEngine().generate(item))
        assert {r.disagg.room for r in prefill.requests} == {91, 92, 93}
        assert not ({91, 92, 93} & orchestrate._active_rooms)
    asyncio.run(check())


class ScriptClient:
    def __init__(self, role, script):
        self.info = replace(StubEngine(role=role).info, kv_transfer_endpoint="loopback://test")
        self.script = script
        self.aborts = []
        self.closed = False
        self.started = asyncio.Event()
        self.requests = []

    async def server_info(self):
        return self.info, StubEngine().load()

    async def generate(self, item):
        self.requests.append(item)
        self.started.set()
        try:
            async for delta in self.script(item):
                yield delta
        finally:
            self.closed = True

    async def abort(self, request_id):
        self.aborts.append(request_id)
        return False


async def success(item):
    yield TokenDelta(item.request_id, (17,), finish_reason=FinishReason.LENGTH)


async def stall(item):
    await asyncio.Event().wait()
    yield TokenDelta(item.request_id, ())


async def fail(item):
    raise OSError("backend disappeared")
    yield TokenDelta(item.request_id, ())


async def empty(item):
    if False:
        yield TokenDelta(item.request_id, ())


@pytest.mark.parametrize("side", ["prefill", "decode"])
@pytest.mark.parametrize("failure", [fail, empty])
def test_failure_before_decode_aborts_both_even_when_other_side_hangs(side, failure):
    async def check():
        prefill = ScriptClient(EngineRole.PREFILL, failure if side == "prefill" else stall)
        decode = ScriptClient(EngineRole.DECODE, failure if side == "decode" else stall)
        with pytest.raises(RuntimeError, match="PD request") as error:
            await asyncio.wait_for(collect(run_pd(request(), prefill, decode)), 1)
        expected = "PD_PREFILL_FAILED" if side == "prefill" else (
            "PD_DECODE_FAILED" if failure == fail else "PD_DECODE_INCOMPLETE"
        )
        assert error.value.code == expected
        assert prefill.aborts == decode.aborts == ["r"]
        assert prefill.closed and decode.closed
    asyncio.run(check())


def test_prefill_failure_wins_when_decode_also_finishes():
    async def check():
        prefill = ScriptClient(EngineRole.PREFILL, fail)
        decode = ScriptClient(EngineRole.DECODE, success)
        with pytest.raises(RuntimeError, match="backend disappeared"):
            await collect(run_pd(request(), prefill, decode))
        assert prefill.aborts == decode.aborts == ["r"]
    asyncio.run(check())


@pytest.mark.parametrize("finish", [FinishReason.ABORT, FinishReason.PROMPT_TOO_LONG, FinishReason.OUT_OF_RESOURCES])
def test_prefill_error_delta_is_failure(finish):
    async def broken(item):
        yield TokenDelta(item.request_id, (), finish_reason=finish)

    async def check():
        prefill = ScriptClient(EngineRole.PREFILL, broken)
        decode = ScriptClient(EngineRole.DECODE, stall)
        with pytest.raises(RuntimeError, match="prefill failed"):
            await asyncio.wait_for(collect(run_pd(request(), prefill, decode)), 1)
        assert prefill.aborts == decode.aborts == ["r"]
    asyncio.run(check())


@pytest.mark.parametrize("finish", [FinishReason.ABORT, FinishReason.OUT_OF_RESOURCES])
def test_decode_error_before_first_delta_aborts_both(finish):
    async def broken(item):
        yield TokenDelta(item.request_id, (), finish_reason=finish)

    async def check():
        prefill = ScriptClient(EngineRole.PREFILL, stall)
        decode = ScriptClient(EngineRole.DECODE, broken)
        with pytest.raises(RuntimeError, match="decode failed"):
            await asyncio.wait_for(collect(run_pd(request(), prefill, decode)), 1)
        assert prefill.aborts == decode.aborts == ["r"]
    asyncio.run(check())


@pytest.mark.parametrize("fault", ["endpoint", "role", "server_info", "generate"])
def test_setup_failure_aborts_both_and_releases_room(fault, monkeypatch):
    async def check():
        prefill, decode = clients()
        if fault == "endpoint":
            prefill.engine._info = replace(prefill.engine.info, kv_transfer_endpoint=None)
        elif fault == "role":
            prefill.engine._info = replace(prefill.engine.info, role=EngineRole.UNIFIED)
        elif fault == "server_info":
            async def broken_info():
                raise OSError("server info failed")
            monkeypatch.setattr(prefill, "server_info", broken_info)
        else:
            def broken_generate(item):
                raise OSError("generate failed")
            monkeypatch.setattr(decode, "generate", broken_generate)
        active_before = set(orchestrate._active_rooms)
        with pytest.raises(RuntimeError) as error:
            await collect(run_pd(request(), prefill, decode))
        assert error.value.code == "PD_PEER_FAILED"
        assert prefill.aborts == decode.aborts == ["r"]
        assert orchestrate._active_rooms == active_before
    asyncio.run(check())


def test_aclose_aborts_both_and_reclaims_stub_slots():
    async def check():
        prefill, decode = clients()
        stream = run_pd(request(), prefill, decode)
        assert (await anext(stream)).token_ids == (17,)
        await stream.aclose()
        assert prefill.aborts == decode.aborts == ["r"]
        assert len(prefill.engine._slots) == len(decode.engine._slots) == 32
        assert prefill.engine.load().num_running == decode.engine.load().num_running == 0
    asyncio.run(check())


def test_cancellation_before_first_delta_aborts_and_joins_pending_tasks():
    async def check():
        prefill = ScriptClient(EngineRole.PREFILL, stall)
        decode = ScriptClient(EngineRole.DECODE, stall)
        baseline = asyncio.all_tasks()
        task = asyncio.create_task(collect(run_pd(request(), prefill, decode)))
        await asyncio.wait_for(asyncio.gather(prefill.started.wait(), decode.started.wait()), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert prefill.aborts == decode.aborts == ["r"]
        assert prefill.closed and decode.closed
        assert asyncio.all_tasks() == baseline
    asyncio.run(check())


def test_failure_after_first_delta_aborts_both():
    async def late_failure(item):
        yield TokenDelta(item.request_id, (17,))
        raise OSError("late decode failure")

    async def check():
        prefill = ScriptClient(EngineRole.PREFILL, success)
        decode = ScriptClient(EngineRole.DECODE, late_failure)
        stream = run_pd(request(), prefill, decode)
        assert (await anext(stream)).token_ids == (17,)
        with pytest.raises(RuntimeError, match="late decode failure"):
            await anext(stream)
        assert prefill.aborts == decode.aborts == ["r"]
    asyncio.run(check())


def test_prefill_failure_after_decode_starts_is_monitored():
    async def check():
        resume = asyncio.Event()

        async def late_failure(item):
            await resume.wait()
            raise OSError("late prefill failure")
            yield TokenDelta(item.request_id, ())

        async def partial_decode(item):
            yield TokenDelta(item.request_id, (17,))
            await asyncio.Event().wait()

        prefill = ScriptClient(EngineRole.PREFILL, late_failure)
        decode = ScriptClient(EngineRole.DECODE, partial_decode)
        stream = run_pd(request(), prefill, decode)
        assert (await anext(stream)).token_ids == (17,)
        resume.set()
        with pytest.raises(RuntimeError, match="late prefill failure"):
            await asyncio.wait_for(anext(stream), 1)
        assert prefill.aborts == decode.aborts == ["r"]
        assert prefill.closed and decode.closed
    asyncio.run(check())


def test_abort_failure_does_not_mask_original_error(monkeypatch):
    async def broken_abort(request_id):
        raise OSError("abort failed")

    async def check():
        prefill = ScriptClient(EngineRole.PREFILL, fail)
        decode = ScriptClient(EngineRole.DECODE, stall)
        monkeypatch.setattr(prefill, "abort", broken_abort)
        with pytest.raises(RuntimeError, match="backend disappeared"):
            await collect(run_pd(request(), prefill, decode))
        assert decode.aborts == ["r"]
    asyncio.run(check())

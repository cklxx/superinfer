"""CPU conformance for MPK; no Mirage native core, torch, model weights or GPU required.

The round-1 tree has no shared T-A1 check_engine helper yet. check_engine below
executes all six frozen Engine contract items, independently of fake token values.
"""
from __future__ import annotations

import ast
import asyncio
import importlib.util
import os
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from superinfer.engine import _mirage, mpk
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


async def check_engine(e, device, make=request):
    """All six numbered items in docs/internal-api.md, section 2."""
    assert isinstance(e, Engine)
    assert e.info.engine == "mpk" and e.info.role == EngineRole.UNIFIED
    assert e.health().status == HealthStatus.STARTING
    await e.start()
    assert e.health().status == HealthStatus.READY
    try:
        # 1: exactly one terminal delta, at the end; first-delta-only usage.
        deltas = await collect(e, make())
        assert_terminal(deltas, FinishReason.LENGTH)
        assert deltas[0].prompt_tokens == 3
        assert not device.requests
        # 2: early close releases allocation without more output.
        stream = e.generate(make(budget=10))
        await anext(stream)
        assert e.load().num_running == 1 and device.requests
        await stream.aclose()
        assert not device.requests and e.load().num_running == 0
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        # 3: abort emits exactly one final ABORT and frees KV immediately.
        stream = e.generate(make())
        first = await anext(stream)
        assert await e.abort("r")
        assert not await e.abort("r")
        assert not device.requests and e.load().num_running == 0
        assert_terminal([first, *[d async for d in stream]], FinishReason.ABORT)
        assert not await e.abort("r") and not await e.abort("unknown")
        # 4: duplicate in-flight ids raise without disturbing the first stream.
        stream = e.generate(make())
        await anext(stream)
        with pytest.raises(ValueError, match="duplicate"):
            await anext(e.generate(make()))
        await stream.aclose()
        # 5: context-sized and larger prompts return an empty terminal, no submit.
        for size in (e.info.max_model_len, e.info.max_model_len + 1):
            before = len(device.released)
            deltas = await collect(e, make(ids=(1,) * size))
            assert len(deltas) == 1 and deltas[0].token_ids == ()
            assert_terminal(deltas, FinishReason.PROMPT_TOO_LONG)
            assert len(device.released) == before
        # 6: UNIFIED rejects disagg rather than ignoring it.
        with pytest.raises(ValueError, match="disagg"):
            await collect(e, replace(make(), disagg=DisaggSpec(1, "http://prefill")))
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


# The vendored Mirage backend, on a double of upstream OnlinePinnedRuntime.

QWEN3 = str(Path(__file__).parent / "fixtures" / "qwen3-8b")
EOS = 151645


class FakeTokens(list):
    def tolist(self):
        return list(self)


class FakePinnedRuntime:
    """OnlinePinnedRuntime's API with upstream's row/step/completion rules, one iteration per poll.

    tokens[row][:prompt_len] is the prompt; each iteration writes tokens[step + 1] and the request
    completes at EOS or at max_seq_length - 1, as persistent_kernel.cuh step 1 does. A row is
    reclaimed only after release_request, or when an abandoned request completes.
    """

    def __init__(self, max_seq, eos_after=None):
        self.max_seq, self.eos_after = max_seq, eos_after
        self.lock = threading.Lock()
        self.rows = {}  # rid -> [tokens, prompt_len, step]
        self.completions, self.abandoned, self.released = {}, set(), []
        self.shutdown_requested = threading.Event()
        self.stops = 0
        self.resets = self.starts = 0

    def reset(self):
        self.resets += 1

    def start(self):
        self.starts += 1

    def submit(self, rid, token_ids):
        with self.lock:
            self.rows[rid] = [list(token_ids), len(token_ids), 0]
        return True

    def _iterate(self, rid):
        tokens, prompt_len, step = self.rows[rid]
        if rid in self.completions:
            return
        step = max(step, prompt_len - 1) + 1
        generated = step - prompt_len
        token = EOS if self.eos_after is not None and generated == self.eos_after else tokens[generated % prompt_len]
        tokens.append(token)
        self.rows[rid][2] = step
        if step + 1 >= self.max_seq or token == EOS:
            if rid in self.abandoned:
                self.abandoned.discard(rid)
                del self.rows[rid]
            else:
                self.completions[rid] = (rid, step)

    def get_completion(self, rid):
        with self.lock:
            return self.completions.get(rid)

    def find_row_for_rid(self, rid):
        with self.lock:
            return rid if rid in self.rows else -1

    def get_current_step_at_row(self, row):
        with self.lock:
            self._iterate(row)
            return self.rows[row][2]

    def read_tokens_range(self, row, start, end):
        with self.lock:
            return FakeTokens(self.rows[row][0][start:end + 1])

    def release_request(self, rid):
        with self.lock:
            if rid not in self.completions:
                return False
            del self.completions[rid], self.rows[rid]
            self.released.append(rid)
            return True

    def abandon_request(self, rid):
        with self.lock:
            self.released.append(rid)
            if rid in self.completions:
                del self.completions[rid], self.rows[rid]
            else:
                self.abandoned.add(rid)

    def request_shutdown(self):
        self.shutdown_requested.set()

    def stop(self):
        self.stops += 1

    def launch(self):
        """The kernel exits only when idle: abandoned requests run to completion first."""
        self.shutdown_requested.wait()
        with self.lock:
            while self.abandoned:
                self._iterate(next(iter(self.abandoned)))


class HostView:
    """check_engine's device: host-owned streams, plus the latest runtime's release/abandon calls."""

    def __init__(self, engine, fakes):
        self.engine, self.fakes = engine, fakes

    @property
    def requests(self):
        backend = self.engine._backend
        return backend._streams if backend is not None else {}

    @property
    def released(self):
        return self.fakes[-1].released if self.fakes else []

    @property
    def stops(self):
        return self.fakes[-1].stops


def greedy(rid="r", ids=(7, 8, 9), budget=5, **sampling):
    return request(rid, ids, budget, **{"temperature": 0.0, **sampling})


class Pinned(list):
    """Every runtime the backend loaded, newest last; eos_after makes the next one emit EOS."""

    eos_after = None


@pytest.fixture
def pinned(monkeypatch):
    fakes = Pinned()

    def load(config, plan):
        fakes.append(FakePinnedRuntime(plan.max_seq_length, fakes.eos_after))
        return _mirage._Runner(fakes[-1], fakes[-1].launch, tuple)

    monkeypatch.setattr(_mirage, "_load_runner", load)
    return fakes


def qwen3_engine(max_model_len=16, **changes):
    return mpk.MPKEngine(replace(mpk.MPKEngineConfig(QWEN3, "qwen3-8b", "qwen3", max_model_len), **changes))


def test_mirage_backend_engine_conformance(pinned):
    async def scenario():
        e = qwen3_engine()
        await check_engine(e, HostView(e, pinned), make=greedy)
        fake = pinned[-1]
        assert fake.resets == fake.starts == 1 and fake.shutdown_requested.is_set()
        # Aborted and closed streams were abandoned; the kernel finished them before exiting.
        assert not fake.rows and not fake.abandoned and not fake.completions
    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_mirage_backend_streams_device_tokens_and_stops_at_device_eos(pinned):
    async def scenario():
        e = qwen3_engine()
        await e.start()
        deltas = await collect(e, greedy(budget=5))
        assert [t for d in deltas for t in d.token_ids] == [7, 8, 9, 7, 8]
        assert_terminal(deltas, FinishReason.LENGTH)
        assert pinned[-1].abandoned == {0}  # budget hit first: the device still owns the row
        await e.shutdown()
        assert not pinned[-1].rows and not pinned[-1].abandoned

        pinned.eos_after = 2
        e = qwen3_engine()
        await e.start()
        deltas = await collect(e, greedy(budget=5, stop_token_ids=(99,)))
        assert [t for d in deltas for t in d.token_ids] == [7, 8, EOS]
        assert_terminal(deltas, FinishReason.STOP)
        fake = pinned[-1]
        assert fake.released == [0] and not fake.rows and not fake.abandoned  # completed row acknowledged
        await e.shutdown()
    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_mirage_backend_context_limit_is_device_limit(pinned):
    async def scenario():
        e = qwen3_engine()
        await e.start()
        deltas = await collect(e, greedy(ids=(1,) * 13, budget=10))
        assert sum(len(d.token_ids) for d in deltas) == 3  # max_seq_length 16: device completes at step 15
        assert_terminal(deltas, FinishReason.LENGTH)
        assert pinned[-1].released == [0] and not pinned[-1].rows
        await e.shutdown()
    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("sampling,what", [
    ({"temperature": 1.0}, "sampled decoding"),
    ({"temperature": 0.7, "top_k": 20}, "sampled decoding"),
    ({"return_logprobs": True}, "logprobs"),
    ({"top_logprobs": 2}, "logprobs"),
    ({"ignore_eos": True}, "ignore_eos"),
])
def test_mirage_backend_refuses_uncompiled_sampling_before_device(pinned, sampling, what):
    async def scenario():
        e = qwen3_engine()
        await e.start()
        with pytest.raises(ValueError, match=what):
            await collect(e, request(**{"temperature": 0.0, **sampling}))
        assert e.health().status == HealthStatus.READY and e.load().num_running == 0
        assert not pinned[-1].rows and not pinned[-1].released
        assert_terminal(await collect(e, request(top_k=1)), FinishReason.LENGTH)  # top_k 1 is greedy
        await e.shutdown()
    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_mirage_backend_refuses_empty_prompt(pinned):
    async def scenario():
        e = qwen3_engine()
        await e.start()
        with pytest.raises(ValueError, match="empty prompt"):
            await collect(e, greedy(ids=()))
        assert e.health().status == HealthStatus.READY and not pinned[-1].rows
        await e.shutdown()
    asyncio.run(scenario())


def test_mirage_backend_kernel_exit_fails_stream(pinned, monkeypatch):
    def crash():
        raise RuntimeError("illegal memory access")
    monkeypatch.setattr(FakePinnedRuntime, "launch", lambda self: crash())
    monkeypatch.setattr(FakePinnedRuntime, "get_current_step_at_row", lambda self, row: -1)

    async def scenario():
        e = qwen3_engine()
        await e.start()
        await asyncio.to_thread(e._backend._kernel.join)
        with pytest.raises(RuntimeError, match="kernel exited"):
            await collect(e, greedy())
        assert e.health().status == HealthStatus.FAILED
        await e.shutdown()
    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("changes,match", [
    ({"max_batch_size": 2}, "max_batch_size must be 1"),
    ({"device": 1}, "CUDA_VISIBLE_DEVICES"),
    ({"max_model_len": 8192}, "4096 RoPE rows"),
    ({"model_path": "/nonexistent"}, "config.json"),
    ({"model_family": "glm_5_3"}, "no verified Mirage MPK model adapter for model family 'glm_5_3'"),
])
def test_mirage_backend_unsupported_configuration_fails_start(pinned, changes, match):
    async def scenario():
        e = qwen3_engine(**changes)
        with pytest.raises(RuntimeError, match=match):
            await e.start()
        assert e.health().status == HealthStatus.FAILED and not pinned
        await e.shutdown()
    asyncio.run(scenario())


def test_mirage_backend_checks_checkpoint_model_type(tmp_path, pinned):
    (tmp_path / "config.json").write_text('{"model_type": "llama"}')
    with pytest.raises(RuntimeError, match="model_type 'llama'"):
        _mirage._MirageBackend(mpk.MPKEngineConfig(str(tmp_path), "m", "qwen3", 16))


def test_mirage_dry_run_plan_comes_from_vendored_builder():
    plan = _mirage._plan(mpk.MPKEngineConfig(QWEN3, "qwen3-8b", "qwen3", 4096))
    assert (plan.builder, plan.num_layers, plan.eos_token_id) == ("Qwen3", 36, EOS)
    assert [name for name, _ in plan.layer] == [
        "rmsnorm_layer", "linear_layer", "paged_attention_layer", "linear_with_residual_layer",
        "rmsnorm_layer", "linear_layer", "silu_mul_layer", "linear_with_residual_layer",
    ]
    assert plan.tasks_per_layer == 392
    assert [name for name, _ in plan.before_layers] == ["embed_layer"]
    assert [name for name, _ in plan.after_layers] == [
        "rmsnorm_layer", "linear_layer", "argmax_partial_layer", "argmax_reduce_layer"]
    assert (plan.num_workers, plan.num_schedulers, plan.max_num_pages) == (128, 16, 1)
    assert "-gencode=arch=compute_90a,code=sm_90a" in plan.arch_flags
    assert {"-DMODE_ONLINE_PINNED", "-DMPK_MAX_NUM_BATCHED_REQUESTS=1", "-DMPK_MAX_SEQ_LENGTH=4096"} <= set(plan.nvcc)
    assert plan.capabilities["sampling_values"] == {"do_sample": False} and not plan.capabilities["logprobs"]


def test_mirage_dry_run_command_prints_plan():
    out = subprocess.run([sys.executable, "-m", "superinfer.engine._mirage", QWEN3], capture_output=True, text=True,
                         check=True, cwd=Path(__file__).parents[3]).stdout
    assert "layers: 36" in out and "per layer (392 tasks):" in out and "compute_90a" in out


VENDORED = Path(_mirage.VENDOR_ROOT)
UPSTREAM = Path.home() / "projects" / "mirage-mpk"


def _vendored_files():
    return sorted(p for p in VENDORED.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def test_mirage_vendored_files_carry_one_source_line():
    headers = {p.read_text().splitlines()[0].lstrip("#/ ") for p in _vendored_files()}
    assert len(headers) == 1
    repo, branch, commit = headers.pop().split()
    assert (repo, branch, len(commit)) == ("mirage-project/mirage", "mpk", 40)


@pytest.mark.skipif(not (UPSTREAM / ".git").exists(), reason="upstream clone ~/projects/mirage-mpk not present")
def test_mirage_vendored_tree_is_upstream_plus_header():
    for path in _vendored_files():
        upstream = UPSTREAM / path.relative_to(VENDORED)
        assert path.read_bytes().split(b"\n", 1)[1] == upstream.read_bytes(), path


def test_mirage_vendored_python_parses_and_registry_imports():
    for path in VENDORED.rglob("*.py"):
        ast.parse(path.read_text(), str(path))
    spec = importlib.util.spec_from_file_location("mirage_model_registry", VENDORED / "python/mirage/mpk/model_registry.py")
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    registry.register_model_builder("/models/qwen3")(object)
    assert registry.get_builder("/models/qwen3") is object


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("SUPERINFER_RUN_GPU") != "1", reason="requires opt-in SM90 GPU, Qwen3 checkpoint and built Mirage core")
def test_mirage_qwen3_greedy_matches_transformers_on_sm90(tmp_path):
    """SUPERINFER_RUN_GPU=1 SUPERINFER_MPK_QWEN3=/path/to/Qwen3-8B; see docs/reports/mpk-vendor.md."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("requires SM90")
    model = os.environ.get("SUPERINFER_MPK_QWEN3", "")
    assert (Path(model) / "config.json").is_file(), "set SUPERINFER_MPK_QWEN3 to a local Qwen3 checkpoint"
    tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    ids = tuple(tokenizer.apply_chat_template([{"role": "user", "content": "Name the largest planet."}],
                                              add_generation_prompt=True))
    budget = 32
    reference = transformers.AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        out = reference.generate(torch.tensor([ids], device="cuda"), max_new_tokens=budget, do_sample=False)
    expected = out[0, len(ids):].tolist()
    del reference, out
    torch.cuda.empty_cache()

    async def scenario():
        e = mpk.MPKEngine(mpk.MPKEngineConfig(model, "qwen3", "qwen3", 4096, kernel_cache_dir=str(tmp_path)))
        await e.start()
        try:
            deltas = await collect(e, EngineRequest("r", ids, SamplingSpec(budget, temperature=0.0)))
        finally:
            await e.shutdown()
        return [t for d in deltas for t in d.token_ids]
    got = asyncio.run(scenario())
    agree = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b), min(len(got), len(expected)))
    print(f"[mpk] greedy agreement {agree}/{len(expected)} tokens: {tokenizer.decode(got)!r}")
    assert agree >= 8, (got, expected)

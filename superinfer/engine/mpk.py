"""MPK lifecycle and streaming behind the frozen Engine seam (decision D-13).

The device boundary is a batch call (seam doc, handoff 1): one
`execute_step` advances every running request by one token. A per-request
`step(request_id)` backend still plugs in through `_StepAdapter`. Sampling is
greedy and happens here, per request (handoff 4). DeepSeek-V4.1 binds the V41BUILD
graph (`superinfer.engine._mpk_v41`); other families reach whichever adapter behind
`superinfer.mpk.port` serves them (`port.family_backend`). Neither is validated on SM90
until an H200 run. The private device boundary is injectable in CPU tests.
Importing and construction need no GPU stack.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator, Awaitable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from superinfer.engine.types import (
    EngineHealth, EngineInfo, EngineLoad, EngineRequest, EngineRole,
    FinishReason, HealthStatus, TokenDelta, TopLogprob,
)
from superinfer.observability import emit

KERNEL_REPORT_STEPS = 64  # mpk_kernels cadence (I-3, docs/mpk-v41-run.md §10)


@dataclass(frozen=True, slots=True)
class MPKEngineConfig:
    model_path: str
    served_model_name: str
    model_family: str
    max_model_len: int
    max_batch_size: int = 1
    device: int = 0
    kernel_cache_dir: str = "/tmp/superinfer/mpk"
    eos_token_ids: tuple[int, ...] = ()  # applied to logits rows; a _Step row carries its own eos flag
    ranks: int = 1  # V4.1: the (ranks, ranks, ranks) tensor- and expert-parallel cut (builders.tp_shard)
    pipeline_ranks: int = 1  # V4.1 on CPU only: processes, one pipeline shard of the plan each (_mpk_ranks)
    rank_start_timeout_s: float = 600.0  # every rank loaded and at the rendezvous within this
    drop_engram_layers: bool | tuple[int, ...] = False  # explicit subset, recorded by the plan and run log


class _MPKUnavailable(RuntimeError):
    """The MPK path cannot run here; the message is one line naming what is missing."""


class _Unsupported(ValueError):
    """Raised by submit before the device is touched; the engine stays READY."""


@dataclass(frozen=True, slots=True)
class _Step:
    token_id: int
    eos: bool = False
    logprob: float | None = None
    top_logprobs: tuple[TopLogprob, ...] | None = None


class _DeviceBackend(Protocol):
    """Private async boundary; release must handle partially submitted requests.

    submit consumes the complete sampling spec. execute_step runs one forward for
    the whole batch and returns one row per request, aligned with `batch`: either
    a sampled `_Step` or that request's logits (a float sequence or a device
    tensor), which the engine samples greedily. Operations must be cancellable
    and must not block the event loop. No prefix retention or block allocator is
    exposed by this preliminary boundary.
    """

    async def start(self) -> None: ...
    async def shutdown(self) -> None: ...
    async def submit(self, request: EngineRequest) -> None: ...
    async def execute_step(self, batch: list[RequestState]) -> Sequence[_Step | Any]: ...
    async def release(self, request_id: str) -> None: ...


class _PerRequestBackend(Protocol):
    """The pre-batch boundary: step returns one sampled token for one request."""

    async def start(self) -> None: ...
    async def shutdown(self) -> None: ...
    async def submit(self, request: EngineRequest) -> None: ...
    async def step(self, request_id: str) -> _Step: ...
    async def release(self, request_id: str) -> None: ...


class _StepAdapter:
    """Thin adapter: drives a per-request `step()` backend through `execute_step`."""

    def __init__(self, backend: _PerRequestBackend) -> None:
        self._backend = backend

    def __getattr__(self, name: str) -> Any:  # backend-private state stays reachable through the adapter
        return getattr(self._backend, name)

    async def start(self) -> None:
        await self._backend.start()

    async def shutdown(self) -> None:
        await self._backend.shutdown()

    async def submit(self, request: EngineRequest) -> None:
        await self._backend.submit(request)

    async def execute_step(self, batch: list[RequestState]) -> list[_Step]:
        try:
            async with asyncio.TaskGroup() as group:  # one failed row cancels its siblings
                steps = [group.create_task(self._backend.step(state.request.request_id)) for state in batch]
        except ExceptionGroup as group_error:
            raise group_error.exceptions[0] from None
        return [step.result() for step in steps]

    async def release(self, request_id: str) -> None:
        await self._backend.release(request_id)


def _greedy(row: _Step | Any, top_logprobs: int) -> _Step:
    """Argmax of one logits row; logprobs come from the same row's log-softmax."""
    if isinstance(row, _Step):
        return row
    if hasattr(row, "log_softmax"):  # a device tensor: reduce on the device, copy back scalars only
        logp = row.float().log_softmax(-1)
        token = int(logp.argmax())
        top = None
        if top_logprobs:
            values, ids = logp.topk(top_logprobs)
            top = tuple(TopLogprob(int(i), float(v)) for i, v in zip(ids.tolist(), values.tolist()))
        return _Step(token, logprob=float(logp[token]), top_logprobs=top)
    values = [float(value) for value in row]
    if not values:
        raise RuntimeError("MPK backend returned an empty logits row")
    peak = max(values)
    norm = peak + math.log(sum(math.exp(value - peak) for value in values))
    token = values.index(peak)
    top = None
    if top_logprobs:
        best = sorted(range(len(values)), key=lambda i: (-values[i], i))[:top_logprobs]
        top = tuple(TopLogprob(i, values[i] - norm) for i in best)
    return _Step(token, logprob=peak - norm, top_logprobs=top)


def _create_backend(config: MPKEngineConfig) -> _DeviceBackend | _PerRequestBackend:
    """The device runtime for `config.model_family`; never a silent substitute."""
    if max(config.ranks, config.pipeline_ranks) > 1 and config.model_family != "deepseek_v4_1":
        ranks = max(config.ranks, config.pipeline_ranks)
        raise _MPKUnavailable(f"MPK device backend is not configured: {ranks} ranks are a DeepSeek-V4.1 "
                              f"plan cut into shards; model family {config.model_family!r} runs on one device")
    if config.model_family == "deepseek_v4_1":
        from superinfer.engine._mpk_v41 import V41Backend, require_builder

        try:
            require_builder()
            if config.pipeline_ranks > 1:
                from superinfer.engine._mpk_ranks import RankedV41Backend

                return RankedV41Backend(config)
            return V41Backend(config)
        except _MPKUnavailable as exc:  # the status row's missing piece, then the V4.1 reason
            raise _MPKUnavailable(
                f"MPK device backend is not configured: no verified MPK model adapter for "
                f"{config.model_family}: {exc}") from exc
    from superinfer.mpk import port

    backend = port.family_backend(config.model_family)
    if backend is None:
        raise _MPKUnavailable(f"MPK device backend is not configured: no adapter under {port.ADAPTERS_PACKAGE} "
                              f"serves model family {config.model_family!r}")
    # Construction only plans (no device); a plan refusal is the status row's missing piece.
    try:
        return backend(config)
    except RuntimeError as exc:
        raise _MPKUnavailable(f"MPK device backend is not configured: {exc}") from exc


def _preflight(config: MPKEngineConfig) -> None:
    """V4.1: fail before the tokenizer and server load: checkpoint shards, the builder, then the mapping.

    Raises _MPKUnavailable with one line naming the missing piece.
    """
    if config.model_family != "deepseek_v4_1":
        return  # other families fail in start(), as before V4.1 scope
    from superinfer.engine._mpk_v41 import map_checkpoint, require_builder
    from superinfer.engine._safetensors import shard_paths

    shard_paths(config.model_path)
    map_checkpoint(config, require_builder())


@dataclass(eq=False, slots=True)
class RequestState:
    """One running request: what the batch call needs, plus its cancellation handles."""

    request: EngineRequest
    prompt_tokens: int
    budget: int
    token_ids: list[int] = field(default_factory=list)  # sampled so far; the backend feeds the last one
    aborted: bool = False
    pending: asyncio.Future | None = None
    cleanup: asyncio.Task | None = None


_T = TypeVar("_T")


class MPKEngine:
    def __init__(self, config: MPKEngineConfig) -> None:
        if (
            isinstance(config.max_batch_size, bool)
            or not isinstance(config.max_batch_size, int)
            or config.max_model_len < 1
            or config.max_batch_size < 1
            or config.device < 0
            or isinstance(config.ranks, bool)
            or not isinstance(config.ranks, int)
            or config.ranks < 1
            or isinstance(config.pipeline_ranks, bool)
            or not isinstance(config.pipeline_ranks, int)
            or config.pipeline_ranks < 1
        ):
            raise ValueError("MPK requires positive context/batch/rank limits and a nonnegative device")
        if config.ranks > 1 and config.pipeline_ranks > 1:
            raise ValueError("MPK runs either the tensor-parallel cut (ranks) or CPU pipeline shards "
                             "(pipeline_ranks), not both")
        self._config = config
        self._info = EngineInfo(
            engine="mpk", role=EngineRole.UNIFIED,
            model_id=config.served_model_name, model_family=config.model_family,
            max_model_len=config.max_model_len, block_size=1,
        )
        self._health = EngineHealth(HealthStatus.STARTING)
        self._backend: _DeviceBackend | None = None
        self._running: dict[str, RequestState] = {}
        self._lifecycle = asyncio.Lock()
        self._stopped = False
        # Rows waiting for the next batch, the batch on the device, its step, and the loop running batches.
        self._ready: list[tuple[RequestState, asyncio.Future]] = []
        self._inflight: list[RequestState] = []
        self._step: asyncio.Task | None = None
        self._batcher: asyncio.Task | None = None
        self._steps = 0  # execute_step calls that returned, for mpk_step / mpk_kernels

    @property
    def info(self) -> EngineInfo:
        return self._info

    async def start(self) -> None:
        async with self._lifecycle:
            if self._health.status == HealthStatus.READY:
                return
            if self._stopped or self._health.status == HealthStatus.FAILED:
                raise RuntimeError("MPK engine cannot restart; construct a new instance")
            try:
                backend = _create_backend(self._config)
                self._backend = backend if hasattr(backend, "execute_step") else _StepAdapter(backend)
                await self._backend.start()
            except BaseException as exc:
                self._health = EngineHealth(HealthStatus.FAILED, str(exc))
                if self._backend is not None:
                    try:
                        await self._backend.shutdown()
                    finally:
                        self._backend = None
                raise
            self._health = EngineHealth(HealthStatus.READY)

    async def shutdown(self) -> None:
        async with self._lifecycle:
            if self._stopped:
                return
            self._health = EngineHealth(HealthStatus.DRAINING)
            states = list(self._running.values())
            for state in states:
                state.aborted = True
            try:
                await asyncio.gather(*(self._release(state) for state in states))
            finally:
                try:
                    if self._backend is not None:
                        self._emit_kernels()
                        await self._backend.shutdown()
                finally:
                    self._stopped = True
                    self._backend = None

    async def execute_step(self, batch: list[RequestState]) -> list[TokenDelta]:
        """One device forward for `batch`; greedy-sample each row; one delta per request.

        A delta carries `finish_reason` STOP or LENGTH when that request is done.
        `prompt_tokens` is set on each request's first token.
        """
        assert self._backend is not None
        began = time.perf_counter()
        rows = await self._backend.execute_step(batch)
        latency_us = round((time.perf_counter() - began) * 1e6)
        if len(rows) != len(batch):
            raise RuntimeError(f"MPK backend returned {len(rows)} rows for a batch of {len(batch)}")
        deltas = []
        for state, row in zip(batch, rows):
            sampling = state.request.sampling
            step = _greedy(row, sampling.top_logprobs)
            if sampling.return_logprobs and step.logprob is None:
                raise RuntimeError("MPK backend omitted requested logprobs")
            if sampling.top_logprobs and step.top_logprobs is None:
                raise RuntimeError("MPK backend omitted requested top_logprobs")
            eos = step.eos or step.token_id in self._config.eos_token_ids
            first = not state.token_ids
            state.token_ids.append(step.token_id)
            finish = None
            if step.token_id in sampling.stop_token_ids or (eos and not sampling.ignore_eos):
                finish = FinishReason.STOP
            elif len(state.token_ids) >= state.budget:
                finish = FinishReason.LENGTH
            deltas.append(TokenDelta(
                state.request.request_id, (step.token_id,),
                logprobs=(step.logprob,) if sampling.return_logprobs else None,
                top_logprobs=(step.top_logprobs,) if sampling.top_logprobs else None,
                finish_reason=finish, prompt_tokens=state.prompt_tokens if first else 0,
            ))
        self._steps += 1
        metrics = self._metrics()
        emit("mpk_step", step=self._steps, request_ids=[state.request.request_id for state in batch],
             token_ids=[delta.token_ids[0] for delta in deltas],
             positions=[state.prompt_tokens + len(state.token_ids) - 1 for state in batch],
             latency_us=latency_us, peak_hbm_bytes=metrics.get("peak_hbm_bytes") if metrics else None)
        if self._steps % KERNEL_REPORT_STEPS == 0:
            self._emit_kernels(metrics)
        return deltas

    def _metrics(self) -> dict[str, Any] | None:
        """The bound runtime's metrics() when the backend exposes them (V4.1), else None."""
        metrics = getattr(self._backend, "metrics", None)
        return metrics() if callable(metrics) else None

    def _emit_kernels(self, metrics: dict[str, Any] | None = None) -> None:
        metrics = metrics or self._metrics()
        if metrics:
            emit("mpk_kernels", step=self._steps, kernels=metrics["kernels"])

    def _next_token(self, state: RequestState) -> asyncio.Future:
        """Queue `state` for the next batch; the future resolves to its TokenDelta."""
        future = asyncio.get_running_loop().create_future()
        self._ready.append((state, future))
        if self._batcher is None:
            self._batcher = asyncio.create_task(self._run_batches())
        return future

    async def _run_batches(self) -> None:
        # One batch on the device at a time; rows that become ready while it runs join the next.
        try:
            while True:
                await asyncio.sleep(0)  # rows resuming in this loop iteration join the batch
                ready = [(state, future) for state, future in self._ready if not future.done()]
                self._ready.clear()
                if not ready:
                    return
                self._inflight = [state for state, _ in ready]
                self._step = step = asyncio.create_task(self.execute_step(self._inflight))
                try:
                    await asyncio.wait([step])  # _release may cancel the step, never this loop
                finally:
                    self._inflight = []
                    self._step = None
                if step.cancelled():
                    for _, future in ready:
                        future.cancel()
                    continue
                if (error := step.exception()) is not None:
                    for _, future in ready:
                        if not future.done():
                            future.set_exception(error)
                    continue
                for (_, future), delta in zip(ready, step.result()):
                    if not future.done():
                        future.set_result(delta)
        finally:
            self._batcher = None
            if self._ready:
                self._batcher = asyncio.create_task(self._run_batches())

    async def _call(self, state: RequestState, operation: Awaitable[_T]) -> _T | None:
        state.pending = asyncio.ensure_future(operation)
        try:
            return await state.pending
        except asyncio.CancelledError:
            if not state.aborted:
                raise
            return None
        finally:
            state.pending = None

    async def _release(self, state: RequestState) -> None:
        if state.cleanup is None:
            backend = self._backend

            async def cleanup() -> None:
                if state.pending is not None:
                    state.pending.cancel()
                    await asyncio.gather(state.pending, return_exceptions=True)
                # Never free a row the device is still computing. A batch whose rows are
                # all being released is cancelled; otherwise it finishes first.
                step = self._step
                if step is not None and state in self._inflight:
                    if all(row.cleanup is not None for row in self._inflight):
                        step.cancel()
                    await asyncio.wait([step])
                if backend is not None:
                    await backend.release(state.request.request_id)

            state.cleanup = asyncio.create_task(cleanup())
        await asyncio.shield(state.cleanup)

    async def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        if request.disagg is not None:
            raise ValueError("MPK supports UNIFIED only; disagg requests require PREFILL or DECODE")
        if request.request_id in self._running:
            raise ValueError(f"duplicate request_id {request.request_id!r}")
        if self._health.status != HealthStatus.READY:
            raise RuntimeError("MPK engine is not ready")
        if request.images:
            raise ValueError("preliminary MPK backend does not support images")
        if request.sampling.structured_output is not None:
            raise ValueError("preliminary MPK backend does not support structured output")
        if request.sampling.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        if request.speculation is not None and request.speculation.draft_tokens:
            raise ValueError("preliminary MPK backend has no draft model; speculation.draft_tokens must be 0")
        prompt_tokens = len(request.input_ids)
        if prompt_tokens >= self.info.max_model_len:
            yield TokenDelta(request.request_id, (), finish_reason=FinishReason.PROMPT_TOO_LONG, prompt_tokens=prompt_tokens)
            return
        budget = min(request.sampling.max_new_tokens, self.info.max_model_len - prompt_tokens)
        if budget == 0:
            yield TokenDelta(request.request_id, (), finish_reason=FinishReason.LENGTH, prompt_tokens=prompt_tokens)
            return
        if sum(not state.aborted for state in self._running.values()) >= self._config.max_batch_size:
            yield TokenDelta(request.request_id, (), finish_reason=FinishReason.OUT_OF_RESOURCES, prompt_tokens=prompt_tokens)
            return
        state = RequestState(request, prompt_tokens, budget)
        self._running[request.request_id] = state
        backend = self._backend
        assert backend is not None
        first = True
        try:
            await self._call(state, backend.submit(request))
            while True:
                delta = None if state.aborted else await self._call(state, self._next_token(state))
                if state.aborted:
                    await self._release(state)
                    self._running.pop(request.request_id, None)
                    yield TokenDelta(request.request_id, (), finish_reason=FinishReason.ABORT, prompt_tokens=prompt_tokens if first else 0)
                    return
                assert delta is not None
                if delta.finished:
                    await self._release(state)
                    self._running.pop(request.request_id, None)
                    if state.aborted:
                        yield TokenDelta(
                            request.request_id, (), finish_reason=FinishReason.ABORT,
                            prompt_tokens=prompt_tokens if first else 0,
                        )
                        return
                yield delta
                first = False
                if delta.finished:
                    return
        except _Unsupported:
            raise
        except Exception as exc:
            self._health = EngineHealth(HealthStatus.FAILED, str(exc))
            raise
        finally:
            # The id may already be reused after the terminal delta.
            if self._running.get(request.request_id) is state:
                self._running.pop(request.request_id)
            await self._release(state)
    async def abort(self, request_id: str) -> bool:
        state = self._running.get(request_id)
        if state is None or state.aborted:
            return False
        state.aborted = True
        await self._release(state)
        return True

    async def flush_cache(self) -> int:
        return 0

    def health(self) -> EngineHealth:
        return self._health

    def load(self) -> EngineLoad:
        return EngineLoad(
            num_running=sum(not state.aborted for state in self._running.values()),
            num_waiting=0, kv_blocks_used=0, kv_blocks_total=0,
        )

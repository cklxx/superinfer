"""MPK lifecycle and streaming behind the frozen Engine seam (decision D-13).

The private device boundary is injectable in CPU tests. The device backend is the
vendored Mirage runtime (`superinfer.engine._mirage`), qwen3 only, unvalidated on
SM90 until an H200 run. Importing and construction need no GPU stack.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable
from dataclasses import dataclass
from typing import Protocol, TypeVar

from superinfer.engine.types import (
    EngineHealth, EngineInfo, EngineLoad, EngineRequest, EngineRole,
    FinishReason, HealthStatus, TokenDelta, TopLogprob,
)


@dataclass(frozen=True, slots=True)
class MPKEngineConfig:
    model_path: str
    served_model_name: str
    model_family: str
    max_model_len: int
    max_batch_size: int = 1
    device: int = 0
    kernel_cache_dir: str = "/tmp/superinfer/mpk"


@dataclass(frozen=True, slots=True)
class _Step:
    token_id: int
    eos: bool = False
    logprob: float | None = None
    top_logprobs: tuple[TopLogprob, ...] | None = None


class _DeviceBackend(Protocol):
    """Private async boundary; release must handle partially submitted requests.

    submit consumes the complete sampling spec; step returns one sampled token.
    Operations must be cancellable and must not block the event loop. No prefix
    retention or block allocator is exposed by this preliminary boundary.
    """

    async def start(self) -> None: ...
    async def shutdown(self) -> None: ...
    async def submit(self, request: EngineRequest) -> None: ...
    async def step(self, request_id: str) -> _Step: ...
    async def release(self, request_id: str) -> None: ...


class _Unsupported(ValueError):
    """Raised by submit before the device is touched; the engine stays READY."""


def _create_backend(config: MPKEngineConfig) -> _DeviceBackend:
    from superinfer.engine._mirage import _MirageBackend

    # Construction only plans (no device); a plan refusal is the status row's missing piece.
    try:
        return _MirageBackend(config)
    except RuntimeError as exc:
        raise RuntimeError(f"MPK device backend is not configured: {exc}") from exc


@dataclass(slots=True)
class _Request:
    request_id: str
    aborted: bool = False
    pending: asyncio.Task | None = None
    cleanup: asyncio.Task | None = None


_T = TypeVar("_T")


class MPKEngine:
    def __init__(self, config: MPKEngineConfig) -> None:
        if config.max_model_len < 1 or config.max_batch_size < 1 or config.device < 0:
            raise ValueError("MPK requires positive context/batch limits and a nonnegative device")
        self._config = config
        self._info = EngineInfo(
            engine="mpk", role=EngineRole.UNIFIED,
            model_id=config.served_model_name, model_family=config.model_family,
            max_model_len=config.max_model_len, block_size=1,
        )
        self._health = EngineHealth(HealthStatus.STARTING)
        self._backend: _DeviceBackend | None = None
        self._running: dict[str, _Request] = {}
        self._lifecycle = asyncio.Lock()
        self._stopped = False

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
                self._backend = _create_backend(self._config)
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
                        await self._backend.shutdown()
                finally:
                    self._stopped = True
                    self._backend = None

    async def _call(self, state: _Request, operation: Awaitable[_T]) -> _T | None:
        state.pending = asyncio.create_task(operation)
        try:
            return await state.pending
        except asyncio.CancelledError:
            if not state.aborted:
                raise
            return None
        finally:
            state.pending = None

    async def _release(self, state: _Request) -> None:
        if state.cleanup is None:
            backend = self._backend

            async def cleanup() -> None:
                if state.pending is not None:
                    state.pending.cancel()
                    await asyncio.gather(state.pending, return_exceptions=True)
                if backend is not None:
                    await backend.release(state.request_id)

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
        state = _Request(request.request_id)
        self._running[request.request_id] = state
        backend = self._backend
        assert backend is not None
        first = True
        try:
            await self._call(state, backend.submit(request))
            for index in range(budget):
                step = None if state.aborted else await self._call(state, backend.step(request.request_id))
                if state.aborted:
                    await self._release(state)
                    self._running.pop(request.request_id, None)
                    yield TokenDelta(request.request_id, (), finish_reason=FinishReason.ABORT, prompt_tokens=prompt_tokens if first else 0)
                    return
                assert step is not None
                if request.sampling.return_logprobs and step.logprob is None:
                    raise RuntimeError("MPK backend omitted requested logprobs")
                if request.sampling.top_logprobs and step.top_logprobs is None:
                    raise RuntimeError("MPK backend omitted requested top_logprobs")
                finish = None
                if step.token_id in request.sampling.stop_token_ids or (step.eos and not request.sampling.ignore_eos):
                    finish = FinishReason.STOP
                elif index == budget - 1:
                    finish = FinishReason.LENGTH
                if finish is not None:
                    await self._release(state)
                    self._running.pop(request.request_id, None)
                    if state.aborted:
                        yield TokenDelta(
                            request.request_id, (), finish_reason=FinishReason.ABORT,
                            prompt_tokens=prompt_tokens if first else 0,
                        )
                        return
                yield TokenDelta(
                    request.request_id, (step.token_id,),
                    logprobs=(step.logprob,) if request.sampling.return_logprobs else None,
                    top_logprobs=(step.top_logprobs,) if request.sampling.top_logprobs else None,
                    finish_reason=finish, prompt_tokens=prompt_tokens if first else 0,
                )
                first = False
                if finish is not None:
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

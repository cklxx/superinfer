"""A deterministic engine with no hardware dependency.

It replays the prompt's token ids cyclically, one token per delta, until `max_new_tokens` or a stop
token. This is enough to exercise streaming, abort, stop handling and usage accounting in tests.

With a draft length k > 0 (constructor policy or `EngineRequest.speculation`) every decode step after
the first drafts min(k, budget - emitted - 1) positions and emits the accepted prefix plus one bonus
token, as a draft-and-verify engine does. The drafter misses every `miss_period`-th output position,
so acceptance is deterministic and below 1; the tokens are identical to k = 0.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from superinfer.engine.types import (
    EngineHealth,
    EngineInfo,
    EngineLoad,
    EngineRequest,
    EngineRole,
    FinishReason,
    HealthStatus,
    TokenDelta,
    TopLogprob,
)


class StubEngine:
    def __init__(
        self,
        model_id: str = "stub",
        model_family: str = "deepseek_v4_1",
        role: EngineRole = EngineRole.UNIFIED,
        max_model_len: int = 4096,
        block_size: int = 128,
        step_delay_s: float = 0.0,
        draft_tokens: int = 0,
        miss_period: int = 4,
    ) -> None:
        if draft_tokens < 0 or miss_period < 1:
            raise ValueError("draft_tokens must be >= 0 and miss_period >= 1")
        self._info = EngineInfo(
            engine="stub",
            role=role,
            model_id=model_id,
            model_family=model_family,
            max_model_len=max_model_len,
            block_size=block_size,
        )
        self._step_delay_s = step_delay_s
        self._draft_tokens = draft_tokens
        self._miss_period = miss_period
        self._running: set[str] = set()
        self._aborted: set[str] = set()
        self._status = HealthStatus.STARTING

    @property
    def info(self) -> EngineInfo:
        return self._info

    async def start(self) -> None:
        self._status = HealthStatus.READY

    async def shutdown(self) -> None:
        self._status = HealthStatus.DRAINING
        self._aborted |= self._running

    async def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        if request.request_id in self._running:
            raise ValueError(f"duplicate request_id {request.request_id!r}")
        if request.disagg is not None and self.info.role not in (EngineRole.PREFILL, EngineRole.DECODE):
            raise ValueError("disaggregation requires a prefill or decode engine")
        prompt = request.input_ids
        if not prompt or request.sampling.max_new_tokens < 1:
            raise ValueError("input_ids and a positive token budget are required")
        if len(prompt) >= self._info.max_model_len:
            yield TokenDelta(request.request_id, (), finish_reason=FinishReason.PROMPT_TOO_LONG, prompt_tokens=len(prompt))
            return
        budget = min(request.sampling.max_new_tokens, self._info.max_model_len - len(prompt))
        draft = self._draft_tokens if request.speculation is None else request.speculation.draft_tokens
        if draft < 0:
            raise ValueError("speculation.draft_tokens must be >= 0")
        self._running.add(request.request_id)
        try:
            emitted = 0
            while emitted < budget:
                await asyncio.sleep(self._step_delay_s)
                if request.request_id in self._aborted:
                    yield TokenDelta(
                        request.request_id, (), finish_reason=FinishReason.ABORT,
                        prompt_tokens=len(prompt) if emitted == 0 else 0,
                    )
                    return
                # Prefill emits one token; a decode step never drafts past the budget (the bonus
                # token takes the last slot), so a step can never overshoot max_new_tokens.
                drafted = min(draft, budget - emitted - 1) if emitted else 0
                accepted = next((j for j in range(drafted) if (emitted + j + 1) % self._miss_period == 0), drafted)
                tokens = tuple(prompt[(emitted + j) % len(prompt)] for j in range(accepted + 1))
                finish: FinishReason | None = None
                stop = next((j for j, token in enumerate(tokens) if token in request.sampling.stop_token_ids), None)
                if stop is not None:
                    tokens, finish = tokens[:stop + 1], FinishReason.STOP
                elif emitted + len(tokens) == budget:
                    finish = FinishReason.LENGTH
                yield TokenDelta(
                    request.request_id,
                    tokens,
                    logprobs=(0.0,) * len(tokens) if request.sampling.return_logprobs else None,
                    top_logprobs=tuple((TopLogprob(token, 0.0),) for token in tokens)
                    if request.sampling.return_logprobs and request.sampling.top_logprobs else None,
                    finish_reason=finish,
                    prompt_tokens=len(prompt) if emitted == 0 else 0,
                    drafted_tokens=drafted,
                    accepted_tokens=accepted,
                )
                if finish is not None:
                    return
                emitted += len(tokens)
        finally:
            self._running.discard(request.request_id)
            self._aborted.discard(request.request_id)

    async def abort(self, request_id: str) -> bool:
        if request_id not in self._running:
            return False
        self._aborted.add(request_id)
        return True

    async def flush_cache(self) -> int:
        return 0

    def health(self) -> EngineHealth:
        return EngineHealth(self._status)

    def load(self) -> EngineLoad:
        return EngineLoad(num_running=len(self._running), num_waiting=0, kv_blocks_used=0, kv_blocks_total=0)

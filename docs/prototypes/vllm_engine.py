"""Prototype: vLLM's `AsyncLLM` behind superinfer's `Engine` protocol (docs/brief-arch-intent.md, claim 3).

Not a production backend and not imported by `superinfer`. It exists to answer one question: can the
frozen `Engine` protocol (superinfer/engine/base.py) express vLLM without a change? It is written against
vllm-project/vllm@e4a5b5537344b103ed10de7764378ef09604ef3d (main, 2026-10-25):

    vllm/v1/engine/async_llm.py:279   AsyncLLM.from_engine_args(engine_args, ..., stat_loggers=)
    vllm/v1/engine/async_llm.py:726   AsyncLLM.generate(prompt, sampling_params, request_id) -> RequestOutput stream
    vllm/v1/engine/async_llm.py:948   AsyncLLM.abort(request_id) -> None; the stream ends with finish_reason "abort"
    vllm/v1/engine/async_llm.py:1188  AsyncLLM.reset_prefix_cache() -> bool
    vllm/v1/engine/async_llm.py:1385  AsyncLLM.errored (sync property)
    vllm/v1/metrics/loggers.py:54     StatLoggerBase.record(scheduler_stats, ...): the only load feed (push, per step)
    vllm/sampling_params.py:271       SamplingParams; :208 RequestOutputKind.DELTA
    vllm/outputs.py:59,137            CompletionOutput / RequestOutput
    vllm/v1/engine/__init__.py:49     FinishReason: stop, length, abort, error, repetition

vLLM is never imported at module level; `start()` imports it unless a namespace is injected, so the CPU
contract test (docs/prototypes/test_vllm_engine.py) runs against a fake with vLLM absent.

Every place where the protocol cannot carry vLLM's semantics exactly is marked `GAP(<id>)`; the ids are
listed in docs/reports/arch-intent.md §4.
"""

from __future__ import annotations

import io
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

from superinfer.engine.types import (
    EngineHealth,
    EngineInfo,
    EngineLoad,
    EngineRequest,
    EngineRole,
    FinishReason,
    HealthStatus,
    ParallelLayout,
    SamplingSpec,
    StructuredOutputKind,
    TokenDelta,
    TopLogprob,
)

_FINISH = {"stop": FinishReason.STOP, "length": FinishReason.LENGTH, "abort": FinishReason.ABORT}


@dataclass(frozen=True, slots=True)
class VLLMEngineConfig:
    model_path: str
    served_model_name: str
    model_family: str
    role: EngineRole = EngineRole.UNIFIED
    max_model_len: int | None = None
    num_speculative_tokens: int = 0  # vLLM speculation is engine-wide (speculative_config), like DeepInfer's
    engine_args: Mapping[str, Any] = field(default_factory=dict)  # passed through to AsyncEngineArgs


def _import_vllm() -> SimpleNamespace:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind, SamplingParams, StructuredOutputsParams
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.loggers import StatLoggerBase

    return SimpleNamespace(
        AsyncLLM=AsyncLLM,
        AsyncEngineArgs=AsyncEngineArgs,
        SamplingParams=SamplingParams,
        RequestOutputKind=RequestOutputKind,
        StructuredOutputsParams=StructuredOutputsParams,
        StatLoggerBase=StatLoggerBase,
    )


@dataclass(slots=True)
class _Inflight:
    aborted: bool = False


class VLLMEngine:
    """`Engine` over one vLLM `AsyncLLM` (which itself owns tokenizer, scheduler, KV manager and DP)."""

    def __init__(self, config: VLLMEngineConfig, vllm: SimpleNamespace | None = None) -> None:
        if config.role != EngineRole.UNIFIED:
            # GAP(PD): vLLM PD hands the prefill's RequestOutput.kv_transfer_params to the decode request
            # (vllm/v1/request.py:120 reads it from SamplingParams.extra_args). DisaggSpec carries only
            # (room, prefill_endpoint) minted before prefill runs, and TokenDelta has no field to return it.
            raise NotImplementedError("PREFILL/DECODE need a kv_transfer_params field on TokenDelta and DisaggSpec")
        self._config = config
        self._vllm = vllm
        self._info = EngineInfo(
            engine="vllm", role=config.role, model_id=config.served_model_name,
            model_family=config.model_family, max_model_len=config.max_model_len or 0, block_size=0,
        )
        self._health = EngineHealth(HealthStatus.STARTING)
        self._llm: Any = None
        self._inflight: dict[str, _Inflight] = {}
        self._stats: dict[int, Any] = {}  # engine_idx -> last SchedulerStats
        self._num_gpu_blocks = 0
        self._closed = False

    @property
    def info(self) -> EngineInfo:
        return self._info

    async def start(self) -> None:
        if self._health.status == HealthStatus.READY:
            return
        if self._closed:
            raise RuntimeError("vLLM engine cannot be restarted")
        vllm = self._vllm = self._vllm or _import_vllm()
        config = self._config
        args = dict(config.engine_args)
        args.update(model=config.model_path, served_model_name=[config.served_model_name])
        if config.max_model_len is not None:
            args["max_model_len"] = config.max_model_len
        if config.num_speculative_tokens:
            args.setdefault("speculative_config", {})["num_speculative_tokens"] = config.num_speculative_tokens
        try:
            # AsyncLLM builds asyncio ZMQ clients, so it is constructed on this loop (it blocks while loading).
            self._llm = vllm.AsyncLLM.from_engine_args(
                vllm.AsyncEngineArgs(**args), stat_loggers=[self._load_tap(vllm.StatLoggerBase)]
            )
        except BaseException as exc:
            self._health = EngineHealth(HealthStatus.FAILED, str(exc))
            raise
        vc = self._llm.vllm_config
        pc = vc.parallel_config
        # GAP(TP): ParallelLayout has no tensor/pipeline axis; vLLM's tensor_parallel_size is dropped here.
        parallel = ParallelLayout(
            data_parallel_size=pc.data_parallel_size,
            expert_parallel_size=pc.data_parallel_size * pc.tensor_parallel_size if pc.enable_expert_parallel else 1,
        )
        self._info = replace(
            self._info, max_model_len=vc.model_config.max_model_len, block_size=vc.cache_config.block_size,
            parallel=parallel,
        )
        # Summed over DP engines by the client (vllm/v1/engine/core_client.py:874-877).
        self._num_gpu_blocks = vc.cache_config.num_gpu_blocks or 0
        self._health = EngineHealth(HealthStatus.READY)

    async def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._health.status != HealthStatus.FAILED:
            self._health = EngineHealth(HealthStatus.DRAINING)
        if self._llm is not None:
            for state in self._inflight.values():
                state.aborted = True
            if self._inflight:
                await self._llm.abort(list(self._inflight))
            self._llm.shutdown()

    async def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        rid = request.request_id
        if self.health().status != HealthStatus.READY:
            raise RuntimeError(f"engine is not ready: {self._health.detail}")
        if request.disagg is not None:
            raise ValueError("disagg requires a PREFILL or DECODE engine")
        # vLLM accepts duplicate external ids (output_processor.py:627 maps one external id to many).
        if rid in self._inflight:
            raise ValueError(f"duplicate request_id {rid!r}")
        if not request.input_ids:
            raise ValueError("prompt must not be empty")
        prompt_tokens = len(request.input_ids)
        # vLLM raises VLLMValidationError (not a ValueError) for len >= max_model_len
        # (vllm/v1/engine/input_processor.py:574-595); the protocol wants a terminal delta instead.
        if prompt_tokens >= self.info.max_model_len:
            yield TokenDelta(rid, (), finish_reason=FinishReason.PROMPT_TOO_LONG, prompt_tokens=prompt_tokens)
            return
        if request.speculation is not None and request.speculation.draft_tokens != self._config.num_speculative_tokens:
            raise ValueError("vLLM's draft length is engine-wide (speculative_config); omit speculation")
        params = self._sampling_params(request.sampling)
        prompt: dict[str, Any] = {"prompt_token_ids": list(request.input_ids)}
        if request.images:
            # Unverified: vLLM wants decoded images; placeholder expansion is its multimodal processor's job.
            from PIL import Image

            prompt["multi_modal_data"] = {"image": [Image.open(io.BytesIO(b)) for b in request.images]}
        state = _Inflight()
        self._inflight[rid] = state
        stream = self._llm.generate(prompt, params, rid)
        first = True
        try:
            async for output in stream:
                delta = self._to_delta(output, rid, first, request.sampling)
                first = False
                if delta.finished and self._inflight.get(rid) is state:
                    self._inflight.pop(rid)
                yield delta
                if delta.finished:
                    return
        finally:
            if self._inflight.get(rid) is state:
                self._inflight.pop(rid)
            # Closing vLLM's generator aborts the request inside vLLM (async_llm.py:805-809).
            await stream.aclose()

    async def abort(self, request_id: str) -> bool:
        state = self._inflight.get(request_id)
        if state is None or state.aborted:
            return False
        state.aborted = True
        # Returns None; the request's stream then yields a final output with finish_reason "abort"
        # (output_processor.py:637-646), which generate() turns into the ABORT delta.
        await self._llm.abort(request_id)
        return True

    async def flush_cache(self) -> int:
        if self.health().status != HealthStatus.READY:
            raise RuntimeError("engine is not ready")
        if not await self._llm.reset_prefix_cache():
            raise RuntimeError("vLLM refused to reset the prefix cache (requests are running)")
        return 0  # GAP(FLUSH): vLLM reports success as a bool, never the number of blocks freed.

    def health(self) -> EngineHealth:
        if self._health.status == HealthStatus.READY and self._llm is not None and self._llm.errored:
            self._health = EngineHealth(HealthStatus.FAILED, "vLLM engine core is dead")
        return self._health

    def load(self) -> EngineLoad:
        # GAP(LOAD): SchedulerStats is pushed once per engine step; there is no synchronous pull. The
        # frontend's own in-flight set is fresh, so the stale per-step snapshot is clamped to it.
        local = len(self._inflight)
        stats = [self._stats[i] for i in sorted(self._stats)]
        running = min(local, sum(s.num_running_reqs for s in stats))
        waiting = min(local - running, sum(s.num_waiting_reqs for s in stats))
        usage = max((s.kv_cache_usage for s in stats), default=0.0) if local else 0.0
        return EngineLoad(
            num_running=running, num_waiting=waiting,
            kv_blocks_used=round(usage * self._num_gpu_blocks), kv_blocks_total=self._num_gpu_blocks,
            per_dp_rank_running=tuple(min(local, s.num_running_reqs) for s in stats),
        )

    def _load_tap(self, base: type) -> type:
        stats = self._stats

        class _LoadTap(base):  # type: ignore[misc, valid-type]
            def __init__(self, vllm_config: Any, engine_index: int = 0) -> None:
                self.engine_index = engine_index

            def record(self, scheduler_stats: Any, iteration_stats: Any, mm_cache_stats: Any = None, engine_idx: int = 0) -> None:
                if scheduler_stats is not None:
                    stats[engine_idx] = scheduler_stats

            def log_engine_initialized(self) -> None:
                pass

        return _LoadTap

    def _sampling_params(self, spec: SamplingSpec) -> Any:
        vllm = self._vllm
        assert vllm is not None
        structured = None
        if spec.structured_output is not None:
            key = {StructuredOutputKind.JSON_SCHEMA: "json", StructuredOutputKind.REGEX: "regex",
                   StructuredOutputKind.EBNF: "grammar"}[spec.structured_output.kind]
            structured = vllm.StructuredOutputsParams(**{key: spec.structured_output.schema})
        return vllm.SamplingParams(
            max_tokens=spec.max_new_tokens,
            temperature=spec.temperature,
            top_p=spec.top_p,
            top_k=0 if spec.top_k == -1 else spec.top_k,
            ignore_eos=spec.ignore_eos,
            seed=spec.seed,
            stop_token_ids=list(spec.stop_token_ids),
            # logprobs=k returns the sampled token's logprob plus the top k (vllm/sampling_params.py:342);
            # in DELTA mode only the new positions come back (output_processor.py:491-498).
            logprobs=spec.top_logprobs if spec.return_logprobs else None,
            # Text stays in the server layer: no detokenization, no stop strings inside vLLM.
            detokenize=False,
            skip_special_tokens=False,
            output_kind=vllm.RequestOutputKind.DELTA,
            structured_outputs=structured,
        )

    def _to_delta(self, output: Any, rid: str, first: bool, spec: SamplingSpec) -> TokenDelta:
        completion = output.outputs[0]
        tokens = tuple(int(t) for t in completion.token_ids)
        logprobs = top = None
        if spec.return_logprobs and tokens:
            positions = completion.logprobs or ()
            if len(positions) != len(tokens):
                raise RuntimeError("vLLM returned logprobs misaligned with token_ids")
            logprobs = tuple(float(p[t].logprob) for p, t in zip(positions, tokens, strict=True))
            if spec.top_logprobs:
                top = tuple(
                    tuple(TopLogprob(int(i), float(lp.logprob))
                          for i, lp in sorted(p.items(), key=lambda kv: kv[1].rank) if lp.rank <= spec.top_logprobs)
                    for p in positions
                )
        finish = None
        if output.finished:
            reason = completion.finish_reason
            if reason not in _FINISH:
                # GAP(FINISH): FinishReason has no ERROR (vLLM: retryable internal error -> HTTP 500) and no
                # REPETITION; neither can be represented as a terminal delta.
                raise RuntimeError(f"vLLM finish_reason {reason!r} has no superinfer FinishReason")
            finish = _FINISH[reason]
        drafted = accepted = 0
        metrics = getattr(completion, "spec_decode_metrics", None)
        if metrics is not None:
            # GAP(SPEC): vLLM attaches draft statistics only to the terminal output, and only with
            # --per-request-spec-decode-metrics (output_processor.py:527); TokenDelta wants them per step.
            drafted = metrics.num_draft_tokens
            accepted = sum(j * n for j, n in enumerate(metrics.histogram))
        return TokenDelta(
            request_id=rid,
            token_ids=tokens,
            logprobs=logprobs,
            top_logprobs=top,
            finish_reason=finish,
            prompt_tokens=len(output.prompt_token_ids or ()) if first else 0,
            cached_tokens=int(output.num_cached_tokens or 0) if first else 0,
            drafted_tokens=drafted,
            accepted_tokens=accepted,
        )

"""CPU proof for docs/prototypes/vllm_engine.py: the shared engine contract against a fake vLLM.

Run: .venv/bin/python -m pytest -q docs/prototypes
The fake mirrors the AsyncLLM behaviour the prototype relies on (vllm@e4a5b55): DELTA outputs, abort ->
a final "abort" output, closing the stream aborts, duplicate external ids accepted, prompt length checked
with a non-ValueError exception, stats pushed per step to stat loggers.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

from vllm_engine import VLLMEngine, VLLMEngineConfig  # noqa: E402

from superinfer.engine.base import Engine  # noqa: E402
from superinfer.engine.types import (  # noqa: E402
    EngineRequest,
    EngineRole,
    FinishReason,
    SamplingSpec,
    StructuredOutputKind,
    StructuredOutputSpec,
)
from tests.server.engine_contract import check_engine  # noqa: E402


class FakeValidationError(Exception):
    """Like vllm.exceptions.VLLMValidationError: not a ValueError."""


class FakeStatLoggerBase:
    pass


class FakeAsyncLLM:
    def __init__(self, args, stat_loggers):
        self.vllm_config = NS(
            model_config=NS(max_model_len=args.kwargs.get("max_model_len", 16)),
            cache_config=NS(block_size=16, num_gpu_blocks=64),
            parallel_config=NS(data_parallel_size=1, tensor_parallel_size=1, enable_expert_parallel=False),
        )
        self.args = args
        self.loggers = [f(self.vllm_config, 0) for f in stat_loggers]
        self.live: dict[str, list[NS]] = {}
        self.errored = False
        self.shutdowns = 0
        self.params = []

    @classmethod
    def from_engine_args(cls, args, stat_loggers=None, **_):
        return cls(args, stat_loggers or [])

    def _record(self):
        running = sum(len(v) for v in self.live.values())
        for logger in self.loggers:
            logger.record(NS(num_running_reqs=running, num_waiting_reqs=0, kv_cache_usage=running / 64), None)

    async def generate(self, prompt, sampling_params, request_id, **_):
        ids = prompt["prompt_token_ids"]
        if not ids or len(ids) >= self.vllm_config.model_config.max_model_len:
            raise FakeValidationError("prompt too long")
        self.params.append(sampling_params)
        state = NS(aborted=False)
        self.live.setdefault(request_id, []).append(state)
        try:
            for i in range(sampling_params.max_tokens):
                await asyncio.sleep(0)
                if state.aborted:
                    yield self._output(request_id, ids, [], "abort", i == 0, None)
                    return
                token = ids[i % len(ids)]
                last = i == sampling_params.max_tokens - 1
                lp = [{token: NS(logprob=-0.5, rank=1)}] if sampling_params.logprobs is not None else None
                self._record()
                yield self._output(request_id, ids, [token], "length" if last else None, i == 0, lp)
        except (asyncio.CancelledError, GeneratorExit):
            await self.abort(request_id)
            raise
        finally:
            states = self.live.get(request_id, [])
            if state in states:
                states.remove(state)
            if not states:
                self.live.pop(request_id, None)
            # No record() here: like vLLM, stats arrive only with a step's outputs, so the last
            # snapshot a finished or aborted request leaves behind is stale.

    @staticmethod
    def _output(rid, ids, tokens, reason, first, logprobs):
        completion = NS(token_ids=tokens, logprobs=logprobs, finish_reason=reason, spec_decode_metrics=None)
        return NS(request_id=rid, prompt_token_ids=ids if first else None, outputs=[completion],
                  finished=reason is not None, num_cached_tokens=0)

    async def abort(self, request_id, internal=False):
        for rid in [request_id] if isinstance(request_id, str) else request_id:
            for state in self.live.get(rid, []):
                state.aborted = True

    async def reset_prefix_cache(self, *_):
        return True

    def shutdown(self, timeout=None):
        self.shutdowns += 1


class Args:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class Params:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def fake_vllm():
    return NS(AsyncLLM=FakeAsyncLLM, AsyncEngineArgs=Args, SamplingParams=Params,
              RequestOutputKind=NS(DELTA="delta"), StructuredOutputsParams=Params, StatLoggerBase=FakeStatLoggerBase)


def make(**overrides):
    config = VLLMEngineConfig("/models/m", "m", "deepseek_v4_1", max_model_len=8, **overrides)
    return VLLMEngine(config, vllm=fake_vllm())


def test_vllm_is_absent_and_prototype_satisfies_protocol():
    assert importlib.util.find_spec("vllm") is None
    assert isinstance(make(), Engine)


def test_check_engine_unified():
    asyncio.run(check_engine(make))


@pytest.mark.parametrize("role", [EngineRole.PREFILL, EngineRole.DECODE])
def test_pd_roles_are_the_missing_surface(role):
    with pytest.raises(NotImplementedError, match="kv_transfer_params"):
        make(role=role)


def test_sampling_mapping_and_logprobs():
    async def run():
        engine = make()
        await engine.start()
        try:
            spec = SamplingSpec(2, top_k=-1, return_logprobs=True, top_logprobs=1, stop_token_ids=(5,),
                                structured_output=StructuredOutputSpec(StructuredOutputKind.REGEX, "a+"))
            deltas = [d async for d in engine.generate(EngineRequest("r", (3, 4), spec))]
            params = engine._llm.params[-1]
            assert (params.top_k, params.logprobs, params.detokenize, params.output_kind) == (0, 1, False, "delta")
            assert params.structured_outputs.regex == "a+" and params.stop_token_ids == [5]
            assert [d.token_ids for d in deltas] == [(3,), (4,)]
            assert deltas[0].prompt_tokens == 2 and deltas[-1].finish_reason == FinishReason.LENGTH
            assert deltas[0].logprobs == (-0.5,) and deltas[0].top_logprobs[0][0].token_id == 3
            assert engine.info.block_size == 16 and engine.load().kv_blocks_total == 64
        finally:
            await engine.shutdown()

    asyncio.run(run())

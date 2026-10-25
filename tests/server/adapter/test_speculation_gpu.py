"""Opt-in: speculation x DEEPINFER_BATCH_INVARIANT=1 on the real engine (docs/reports/spec.md §4).

Same seed and prompt, alone and next to batch neighbours, free-running (no golden_token_ids teacher
forcing, unlike tests/models/test_batch_invariant.py). Requires SUPERINFER_RUN_GPU=1,
SUPERINFER_GPU_MODEL, DEEPINFER_BATCH_INVARIANT=1 and DEEPINFER_USE_NEXTN_DECODE>0 in the environment;
DEEPINFER_ENABLE_MTP_VARLEN must be off (its draft lengths follow batch acceptance and measured step
time, csrc/engine/mtp_varlen.hpp:150).
"""

import asyncio
import os

import pytest

from superinfer.engine.deepinfer_adapter import DeepInferEngine
from superinfer.engine.types import EngineRequest, SamplingSpec
from tests.server.adapter.fakes import Policy
from tests.server.adapter.test_deepseek_unified import gpu_config

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.environ.get("SUPERINFER_RUN_GPU") != "1", reason="requires opt-in H200 checkpoint/runtime"),
]


@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_speculative_tokens_invariant_to_batch_neighbours(temperature):
    config = gpu_config()
    assert config.env.get("DEEPINFER_BATCH_INVARIANT") == "1", "set DEEPINFER_BATCH_INVARIANT=1"
    assert int(config.env.get("DEEPINFER_USE_NEXTN_DECODE") or 5) > 0, "speculation must be on"
    assert config.env.get("DEEPINFER_ENABLE_MTP_VARLEN", "0") in ("0", ""), "MTP varlen is batch-dependent"
    prompt = tuple(range(1000, 1512))
    spec = SamplingSpec(128, temperature=temperature, top_p=0.9, seed=4242, ignore_eos=True)

    async def collect(engine, request):
        deltas = [d async for d in engine.generate(request)]
        return [t for d in deltas for t in d.token_ids], sum(d.drafted_tokens for d in deltas)

    async def scenario():
        engine = DeepInferEngine(config, Policy(), None)
        await engine.start()
        try:
            alone, drafted = await collect(engine, EngineRequest("alone", prompt, spec))
            neighbours = [EngineRequest(f"n{i}", tuple(range(2000 + 97 * i, 2300 + 131 * i)),
                                        SamplingSpec(128, temperature=1.0, seed=i, ignore_eos=True)) for i in range(15)]
            results = await asyncio.gather(collect(engine, EngineRequest("batched", prompt, spec)),
                                           *(collect(engine, n) for n in neighbours))
            return alone, drafted, results[0][0]
        finally:
            await engine.shutdown()

    alone, drafted, batched = asyncio.run(scenario())
    assert drafted > 0, "the engine drafted nothing: speculation was not exercised"
    assert batched == alone

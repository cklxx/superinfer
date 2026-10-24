"""Opt-in H200 checks. A passing CPU run does not establish native model support.

Set SUPERINFER_RUN_GPU=1 and SUPERINFER_GPU_MODEL to a local checkpoint.
The greedy check also requires SUPERINFER_GREEDY_REFERENCE, an offline token-id
capture with the schema described in docs/reports/group-C.md.
"""

import asyncio
import json
import os
from pathlib import Path

import pytest

from superinfer.engine.deepinfer_adapter import DeepInferEngine, DeepInferEngineConfig, to_sampling_params
from superinfer.engine.types import EngineRequest, EngineRole, ParallelLayout, SamplingSpec
from tests.server.adapter.fakes import Policy

try:
    from tests.server.engine_contract import check_engine
except ModuleNotFoundError as exc:
    if exc.name != "tests.server.engine_contract":
        raise
    from tests.server.adapter._contract_snapshot import check_engine

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.environ.get("SUPERINFER_RUN_GPU") != "1", reason="requires opt-in H200 checkpoint/runtime"),
]


def gpu_config():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    model = os.environ.get("SUPERINFER_GPU_MODEL")
    assert model and (Path(model) / "config.json").is_file(), "set SUPERINFER_GPU_MODEL to a local checkpoint"
    dp = int(os.environ.get("SUPERINFER_GPU_DP", "8"))
    return DeepInferEngineConfig(
        model_path=model,
        served_model_name="deepseek",
        model_family="deepseek_v4_1",
        role=EngineRole.UNIFIED,
        parallel=ParallelLayout(dp, dp),
        max_model_len=32768,
        env={key: value for key, value in os.environ.items() if key.startswith(("DEEPINFER_", "SUPERINFER_"))},
    )


def test_deepseek_conformance():
    config = gpu_config()
    asyncio.run(check_engine(lambda: DeepInferEngine(config, Policy(), None)))


def test_native_sampling_conversion():
    gpu_config()
    from deepinfer.sampling_params import SamplingParams

    params = to_sampling_params(SamplingSpec(8, temperature=0, seed=123))
    assert isinstance(params, SamplingParams)
    assert params.max_tokens == 8 and params.seq_seed == 123


def test_greedy_matches_offline_reference():
    config = gpu_config()
    reference_path = os.environ.get("SUPERINFER_GREEDY_REFERENCE")
    assert reference_path, "set SUPERINFER_GREEDY_REFERENCE to a greedy offline_inference.py token-id capture"
    reference = json.loads(Path(reference_path).read_text())
    assert reference["source"] == "examples/offline_inference.py" and reference["temperature"] == 0
    assert reference["model_path"] == str(Path(config.model_path).resolve())
    assert reference["prompts"], "offline reference must contain prompts"

    async def scenario():
        engine = DeepInferEngine(config, Policy(), None)
        await engine.start()
        try:
            for index, prompt in enumerate(reference["prompts"]):
                request = EngineRequest(
                    str(index),
                    tuple(prompt["input_ids"]),
                    SamplingSpec(
                        reference["max_new_tokens"],
                        temperature=0,
                        seed=0,
                    ),
                )
                actual = [token async for delta in engine.generate(request) for token in delta.token_ids]
                assert actual == prompt["token_ids"]
        finally:
            await engine.shutdown()

    asyncio.run(scenario())

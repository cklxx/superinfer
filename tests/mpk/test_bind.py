"""V4.1 on MPK through bind_runtime: the real builder, the real loader, FakeRuntime on CPU."""

from __future__ import annotations

import asyncio
import json
import logging

import pytest

from superinfer.engine.mpk import MPKEngine, MPKEngineConfig
from superinfer.engine.types import EngineRequest, FinishReason, SamplingSpec
from superinfer.mpk.builders.bind import RUNTIME_ENV, bind_runtime
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from tests.mpk._checkpoint import CONFIG, stub_weights, write_checkpoint

MAX_LEN = 64


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setenv(RUNTIME_ENV, "fake")  # FakeRuntime on a device node too
    stub_weights(monkeypatch)
    return write_checkpoint(tmp_path / "DeepSeek-V4.1-Flash")


def generate(model, prompts, max_new_tokens, *, batch=1):
    """Start an engine, run every prompt concurrently, shut down; one delta list per prompt."""
    engine = MPKEngine(MPKEngineConfig(str(model), "v41", "deepseek_v4_1", MAX_LEN, max_batch_size=batch))

    async def scenario():
        await engine.start()
        try:
            async def collect(rid, ids):
                return [d async for d in engine.generate(EngineRequest(rid, ids, SamplingSpec(max_new_tokens)))]

            return await asyncio.gather(*(collect(f"r{i}", ids) for i, ids in enumerate(prompts)))
        finally:
            await engine.shutdown()

    return asyncio.run(scenario())


def test_engine_starts_on_fake_runtime_one_delta_per_request(model):
    a, b = generate(model, [(1, 2, 3), (40,)], 1, batch=2)
    for deltas, prompt_tokens in ((a, 3), (b, 1)):
        assert len(deltas) == 1, deltas
        assert len(deltas[0].token_ids) == 1
        assert deltas[0].finish_reason == FinishReason.LENGTH
        assert deltas[0].prompt_tokens == prompt_tokens


def test_ids_are_stable_across_runs_with_the_same_seed(model):
    first = [t for d in generate(model, [(7, 8, 9)], 5)[0] for t in d.token_ids]
    second = [t for d in generate(model, [(7, 8, 9)], 5)[0] for t in d.token_ids]
    assert first == second and len(first) == 5
    vocab = json.loads(CONFIG.read_text())["text_config"]["vocab_size"]
    assert all(0 <= t < vocab for t in first)

    plan = build_v41_graph(json.loads(CONFIG.read_text()), seq_len=MAX_LEN, max_new=MAX_LEN)
    runs = [bind_runtime(plan, device="fake", max_batch_size=1, max_model_len=MAX_LEN, seed=seed).run_decode([7])
            for seed in (0, 0, 1)]
    assert runs[0] == runs[1] != runs[2]


def test_metrics_name_the_runtime_that_ran(model, monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="superinfer.observability"):
        (deltas,) = generate(model, [(5, 6)], 3)
    events = {}
    for record in caplog.records:
        events.setdefault(record.getMessage(), []).append(record.fields)
    (bound,) = events["mpk_runtime_bound"]
    assert bound["runtime"] == "fake" and bound["device"] == "cpu" and bound["plan_ops"] > 0
    assert [s["token_ids"][0] for s in events["mpk_step"]] == [t for d in deltas for t in d.token_ids]
    assert events["mpk_kernels"][-1]["kernels"], "shutdown reports the plan's kernels"

    plan = build_v41_graph(json.loads(CONFIG.read_text()), seq_len=MAX_LEN, max_new=MAX_LEN)
    monkeypatch.delenv(RUNTIME_ENV)
    try:
        auto = bind_runtime(plan, max_batch_size=1, max_model_len=MAX_LEN)
    except RuntimeError as exc:  # a device node: auto picked Mirage, which refuses the full plan by name
        assert "Mirage runtime" in str(exc)
    else:
        auto.run_decode([1])
        metrics = auto.metrics()
        assert {"runtime", "device", "plan_ops", "steps", "peak_hbm_bytes", "kernels"} <= metrics.keys()
        assert (metrics["runtime"], metrics["device"], metrics["steps"]) == ("fake", "cpu", 1)
        monkeypatch.setenv(RUNTIME_ENV, "mirage")  # forced Mirage without a device never falls back
        with pytest.raises(RuntimeError, match="forced but unavailable"):
            bind_runtime(plan, max_batch_size=1, max_model_len=MAX_LEN)

"""--engine mpk --model <V4.1 dir> end to end on CPU: a fake V41BUILD builder, a real loader, the real app.

The fake runner's logits make token t follow token t-1 (+1 mod 257), so every id on the
wire is predictable from the prompt. Nothing here imports torch, Mirage or a GPU stack.
"""

from __future__ import annotations

import asyncio
import types

import pytest
from fastapi.testclient import TestClient

from superinfer.engine import _mpk_v41, deepinfer_adapter
from superinfer.engine.mpk import MPKEngine
from superinfer.engine.types import EngineRequest, FinishReason, SamplingSpec
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app, route_table
from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime
from tests.mpk._checkpoint import SHARDS, payload_bytes, write_checkpoint

VOCAB = 300


class FakeRunner:
    def __init__(self, plan, *, device, max_batch_size, max_model_len):
        self.plan = plan
        self.limits = (device, max_batch_size, max_model_len)
        self.weights = {}
        self.calls = []
        self.freed = []
        self.closed = False

    def load_weight(self, name, dtype, shape, data):
        self.weights[name] = (dtype, shape, bytes(data))

    @staticmethod
    def _row(last):
        row = [0.0] * VOCAB
        row[(last + 1) % 257] = 4.0  # 255 -> 256, ByteTokenizer's EOS
        return row

    def prefill(self, slot, input_ids):
        self.calls.append(("prefill", slot, tuple(input_ids)))
        return self._row(input_ids[-1])

    def decode(self, slots, token_ids, positions):
        self.calls.append(("decode", tuple(slots), tuple(token_ids), tuple(positions)))
        return [self._row(token) for token in token_ids]

    def free(self, slot):
        self.freed.append(slot)

    def close(self):
        self.closed = True


@pytest.fixture
def builder(monkeypatch):
    module = types.ModuleType(_mpk_v41.BUILDER_MODULE)
    module.plans = []
    module.runners = []

    def build_v41_graph(cfg, *, batch=1, seq_len, max_new, dtype="bf16", device="cpu"):
        plan = {"layers": cfg["text_config"]["num_hidden_layers"], "batch": batch, "seq_len": seq_len, "device": device}
        module.plans.append(plan)
        return plan

    def bind_runtime(plan, **limits):
        runner = FakeRunner(plan, **limits)
        module.runners.append(runner)
        return runner

    module.build_v41_graph = build_v41_graph
    module.bind_runtime = bind_runtime
    monkeypatch.setitem(__import__("sys").modules, _mpk_v41.BUILDER_MODULE, module)
    monkeypatch.setattr(deepinfer_adapter, "load_tokenizer", lambda path, trust_remote_code: ByteTokenizer())
    return module


def runtime(tmp_path, *extra):
    model = write_checkpoint(tmp_path / "DeepSeek-V4.1-Flash")
    return build_runtime(parse_args(["--engine", "mpk", "--model", str(model), "--max-model-len", "512", *extra]))


def test_mpk_v41_runtime_loads_every_tensor_once_and_reports_bytes(tmp_path, builder):
    built = runtime(tmp_path)
    assert isinstance(built.engine, MPKEngine)
    assert built.spec.family.value == "deepseek_v4_1"
    assert built.engine._config.max_batch_size == 1
    assert built.engine._config.eos_token_ids == (ByteTokenizer.EOS,)

    async def scenario():
        await built.engine.start()
        try:
            backend = built.engine._backend
            assert backend.load_report.bytes_read == payload_bytes()
            assert backend.load_report.shards == len(SHARDS)
            assert backend.load_report.tensors == sum(len(t) for t in SHARDS.values())
            runner = builder.runners[0]
            assert runner.limits == (0, 1, 512)
            expected = {name: (dtype, shape, payload) for t in SHARDS.values() for name, (dtype, shape, payload) in t.items()}
            assert runner.weights == expected
        finally:
            await built.engine.shutdown()
        assert builder.runners[0].closed

    asyncio.run(scenario())


def test_mpk_v41_greedy_tokens_reach_all_eight_routes(tmp_path, builder):
    built = runtime(tmp_path)
    app = create_app(built.engine, built.tokenizer, built.spec)
    assert len(route_table(app)) >= 8
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        info = client.get("/server_info").json()
        assert info["engine"] == "mpk" and info["model_family"] == "deepseek_v4_1"
        assert client.get("/v1/models").status_code == 200

        response = client.post("/generate", headers={"X-Request-Id": "v41-1"},
                               json={"input_ids": [7, 8], "sampling": {"max_new_tokens": 4, "return_logprobs": True}})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["request_id"] == "v41-1"
        assert body["output_ids"] == [9, 10, 11, 12]
        assert body["finish_reason"] == "length"
        assert len(body["logprobs"]) == 4 and all(lp < 0 for lp in body["logprobs"])
        runner = builder.runners[0]
        assert runner.calls == [
            ("prefill", 0, (7, 8)),
            ("decode", (0,), (9,), (2,)), ("decode", (0,), (10,), (3,)), ("decode", (0,), (11,), (4,)),
        ]
        assert runner.freed == [0]

        stream = client.post("/generate", json={"input_ids": [20], "sampling": {"max_new_tokens": 3}, "stream": True})
        assert stream.status_code == 200
        assert '"token_ids":[21]' in stream.text.replace(" ", "") and stream.text.rstrip().endswith("[DONE]")

        completion = client.post("/v1/completions", json={"model": built.engine.info.model_id, "prompt": "a", "max_tokens": 2})
        assert completion.status_code == 200, completion.text
        assert completion.json()["choices"][0]["text"] == "bc"  # 'a' + 1, + 2: greedy through the real manager

        chat = client.post("/v1/chat/completions", json={
            "model": built.engine.info.model_id, "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 2,
        })
        assert chat.status_code == 200, chat.text
        assert chat.json()["usage"]["completion_tokens"] == 2

        assert client.post("/requests/none/abort").status_code == 404
        assert client.post("/cache/flush").json() == {"freed_blocks": 0}
    assert runner.closed


def test_mpk_v41_batch_of_two_runs_one_decode_per_step(tmp_path, builder, monkeypatch):
    monkeypatch.setenv("SUPERINFER_MPK_MAX_BATCH_SIZE", "2")
    built = runtime(tmp_path)
    assert built.engine._config.max_batch_size == 2

    async def scenario():
        engine = built.engine
        await engine.start()
        try:
            async def collect(rid, ids):
                request = EngineRequest(rid, ids, SamplingSpec(3, temperature=0.0))
                return [delta async for delta in engine.generate(request)]

            a, b = await asyncio.gather(collect("a", (1,)), collect("b", (50, 60)))
            assert [t for d in a for t in d.token_ids] == [2, 3, 4]
            assert [t for d in b for t in d.token_ids] == [61, 62, 63]
            assert a[-1].finish_reason == b[-1].finish_reason == FinishReason.LENGTH
            assert a[0].prompt_tokens == 1 and b[0].prompt_tokens == 2
            decodes = [call for call in builder.runners[0].calls if call[0] == "decode"]
            assert decodes == [("decode", (0, 1), (2, 61), (1, 2)), ("decode", (0, 1), (3, 62), (2, 3))]
        finally:
            await engine.shutdown()

    asyncio.run(scenario())


def test_mpk_v41_eos_stops_and_empty_prompt_keeps_engine_ready(tmp_path, builder):
    built = runtime(tmp_path)

    async def scenario():
        engine = built.engine
        await engine.start()
        try:
            deltas = [d async for d in engine.generate(EngineRequest("eos", (254,), SamplingSpec(5)))]
            assert [t for d in deltas for t in d.token_ids] == [255, ByteTokenizer.EOS]
            assert deltas[-1].finish_reason == FinishReason.STOP
            deltas = [d async for d in engine.generate(EngineRequest("ignore", (254,), SamplingSpec(3, ignore_eos=True)))]
            assert [t for d in deltas for t in d.token_ids] == [255, 256, 0]
            assert deltas[-1].finish_reason == FinishReason.LENGTH
            deltas = [d async for d in engine.generate(EngineRequest("stop", (1,), SamplingSpec(5, stop_token_ids=(3,))))]
            assert [t for d in deltas for t in d.token_ids] == [2, 3]
            assert deltas[-1].finish_reason == FinishReason.STOP
            with pytest.raises(ValueError, match="nonempty prompt"):
                [d async for d in engine.generate(EngineRequest("empty", (), SamplingSpec(2)))]
            assert engine.health().status.value == "ready"
        finally:
            await engine.shutdown()

    asyncio.run(scenario())

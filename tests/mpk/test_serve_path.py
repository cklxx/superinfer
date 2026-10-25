"""--engine mpk --model <V4.1 dir> end to end on CPU: a fake V41BUILD builder, a real loader, the real app.

The fake runner's logits make token t follow token t-1 (+1 mod 257), so every id on the
wire is predictable from the prompt. The tokenizer, loader and app use local fixtures;
these CPU checks do not execute a device runtime.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import types

import pytest
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from superinfer.engine.mpk import MPKEngine
from superinfer.engine.types import EngineRequest, FinishReason, SamplingSpec
from superinfer.server.app import create_app
from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime
from superinfer.mpk.builders import bind
from tests.mpk._checkpoint import SHARDS, payload_bytes, stub_weights, write_checkpoint

VOCAB = 300
EOS = 256
BUILDER_MODULE = "superinfer.mpk.builders.deepseek_v4_1"


class FakeRunner:
    def __init__(self, plan, *, device, max_batch_size, max_model_len, weights):
        self.plan = plan
        self.pmap = weights
        self.limits = (device, max_batch_size, max_model_len)
        self.weights = {}
        self.histories = {}
        self.expected_decode_rows = None
        self.closed = False

    def load_weight(self, name, dtype, shape, data):
        self.weights[name] = (dtype, shape, bytes(data))

    @staticmethod
    def _row(last):
        row = [0.0] * VOCAB
        row[(last + 1) % 257] = 4.0  # 255 -> 256, the fixture tokenizer's EOS
        return row

    def prefill(self, slot, input_ids):
        assert 0 <= slot < self.limits[1] and slot not in self.histories, f"prefill slot {slot} is unavailable"
        assert input_ids, f"prefill slot {slot} has an empty prompt"
        self.histories[slot] = list(input_ids)
        return self._row(input_ids[-1])

    def decode(self, slots, token_ids, positions):
        assert len(slots) == len(token_ids) == len(positions), "decode inputs have mismatched row counts"
        if self.expected_decode_rows is not None:
            assert len(slots) == self.expected_decode_rows, (
                f"decode received {len(slots)} rows, expected {self.expected_decode_rows}"
            )
        assert len(set(slots)) == len(slots), f"decode repeats slots: {slots}"
        for slot, token, position in zip(slots, token_ids, positions, strict=True):
            assert slot in self.histories, f"decode slot {slot} has no prompt"
            history = self.histories[slot]
            assert position == len(history), f"decode slot {slot}: position {position}, expected {len(history)}"
            expected = (history[-1] + 1) % 257
            assert token == expected, f"decode slot {slot}: token {token}, expected {expected}"
            history.append(token)
        return [self._row(token) for token in token_ids]

    def free(self, slot):
        assert slot in self.histories, f"free slot {slot} has no prompt"
        del self.histories[slot]

    def close(self):
        assert not self.histories, f"close retains active slots: {sorted(self.histories)}"
        self.closed = True

    def metrics(self):
        return {"runtime": "fake", "device": "cpu", "plan_ops": 0, "steps": 0, "peak_hbm_bytes": None, "kernels": []}


@pytest.fixture
def builder(monkeypatch):
    module = types.ModuleType(BUILDER_MODULE)
    module.runners = []

    def build_v41_graph(cfg, *, batch=1, seq_len, max_new, dtype="bf16", device="cpu"):
        plan = types.SimpleNamespace(layers=cfg["text_config"]["num_hidden_layers"], batch=batch, seq_len=seq_len,
                                     device=device, param_bytes=0)
        return plan

    def bind_runtime(plan, **limits):
        runner = FakeRunner(plan, **limits)
        module.runners.append(runner)
        return runner

    module.build_v41_graph = build_v41_graph
    monkeypatch.setitem(sys.modules, BUILDER_MODULE, module)
    monkeypatch.setattr(bind, "bind_runtime", bind_runtime)  # the engine resolves bind_runtime from bind.py
    stub_weights(monkeypatch)
    return module


def runtime(tmp_path, *extra):
    model = write_checkpoint(tmp_path / "DeepSeek-V4.1-Flash")
    # A real, local HF tokenizer keeps CLI-to-runtime construction in the test.
    # Native compatibility permits a small fixture vocabulary instead of the release vocabulary.
    config_path = model / "config.json"
    config = json.loads(config_path.read_text())
    config["tokenizer_compatibility"] = "native"
    config_path.write_text(json.dumps(config))
    vocab = {chr(i): i for i in range(256)} | {"<eos>": EOS, "<unk>": 257}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>", unk_token="<unk>").save_pretrained(model)
    return build_runtime(parse_args(["--engine", "mpk", "--model", str(model), "--max-model-len", "512", *extra]))


def test_mpk_v41_checkpoint_and_http_boundary(tmp_path, builder, caplog):
    built = runtime(tmp_path)
    assert isinstance(built.engine, MPKEngine)
    assert built.spec.family.value == "deepseek_v4_1"
    assert built.tokenizer.eos_token_ids == (EOS,)
    app = create_app(built.engine, built.tokenizer, built.spec)
    with caplog.at_level(logging.INFO, logger="superinfer.observability"), TestClient(app) as client:
        case = "checkpoint loader and runtime binding"
        try:
            reports = [record.fields for record in caplog.records if record.getMessage() == "mpk_weights_loaded"]
            assert reports, "checkpoint loading did not emit its report"
            for report in reports:
                assert report["bytes_read"] == payload_bytes()
                assert report["shards"] == len(SHARDS)
                assert report["tensors"] == sum(len(t) for t in SHARDS.values())
            runner = builder.runners[0]
            assert runner.limits == (0, 1, 512)
            expected = {name: (dtype, shape, payload) for t in SHARDS.values() for name, (dtype, shape, payload) in t.items()}
            assert runner.weights == expected

            for case in ("/health", "/server_info", "/v1/models"):
                response = client.get(case)
                assert response.status_code == 200, response.text
                if case == "/server_info":
                    info = response.json()
                    assert info["engine"] == "mpk" and info["model_family"] == "deepseek_v4_1"

            case = "/generate greedy output and logprobs"
            response = client.post("/generate", headers={"X-Request-Id": "v41-1"},
                                   json={"input_ids": [7, 8], "sampling": {"max_new_tokens": 4, "return_logprobs": True}})
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["request_id"] == "v41-1"
            assert body["output_ids"] == [9, 10, 11, 12]
            assert body["finish_reason"] == "length"
            assert len(body["logprobs"]) == 4 and all(lp < 0 for lp in body["logprobs"])

            case = "/generate streaming"
            stream = client.post("/generate", json={"input_ids": [20], "sampling": {"max_new_tokens": 3}, "stream": True})
            assert stream.status_code == 200, stream.text
            assert '"token_ids":[21]' in stream.text.replace(" ", "") and stream.text.rstrip().endswith("[DONE]")

            case = "/v1/completions"
            completion = client.post(case, json={"model": built.engine.info.model_id, "prompt": "a", "max_tokens": 2})
            assert completion.status_code == 200, completion.text
            assert completion.json()["choices"][0]["text"] == "bc"

            case = "/v1/chat/completions"
            chat = client.post(case, json={
                "model": built.engine.info.model_id, "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 2,
            })
            assert chat.status_code == 200, chat.text
            assert chat.json()["usage"]["completion_tokens"] == 2

            case = "/requests/none/abort"
            assert client.post(case).status_code == 404
            case = "/cache/flush"
            assert client.post(case).json() == {"freed_blocks": 0}
        except BaseException as exc:
            exc.add_note(f"MPK serving case: {case}")
            raise
    assert runner.closed


def test_mpk_v41_batch_and_stopping_boundaries(tmp_path, builder):
    built = runtime(tmp_path, "--mpk-max-batch-size", "2")

    async def scenario():
        engine = built.engine
        await engine.start()
        case = "batch of two from explicit configuration"
        try:
            runner = builder.runners[0]
            assert runner.limits == (0, 2, 512)

            async def collect(rid, ids):
                request = EngineRequest(rid, ids, SamplingSpec(3, temperature=0.0))
                return [delta async for delta in engine.generate(request)]

            runner.expected_decode_rows = 2
            try:
                a, b = await asyncio.gather(collect("a", (1,)), collect("b", (50, 60)))
            finally:
                runner.expected_decode_rows = None
            assert [t for d in a for t in d.token_ids] == [2, 3, 4]
            assert [t for d in b for t in d.token_ids] == [61, 62, 63]
            assert a[-1].finish_reason == b[-1].finish_reason == FinishReason.LENGTH
            assert a[0].prompt_tokens == 1 and b[0].prompt_tokens == 2

            for case, ids, sampling, tokens, finish in (
                ("eos", (254,), SamplingSpec(5), [255, EOS], FinishReason.STOP),
                ("ignore eos", (254,), SamplingSpec(3, ignore_eos=True), [255, EOS, 0], FinishReason.LENGTH),
                ("explicit stop", (1,), SamplingSpec(5, stop_token_ids=(3,)), [2, 3], FinishReason.STOP),
            ):
                deltas = [d async for d in engine.generate(EngineRequest(case, ids, sampling))]
                assert [t for d in deltas for t in d.token_ids] == tokens
                assert deltas[-1].finish_reason == finish

            case = "empty prompt leaves the engine ready"
            with pytest.raises(ValueError, match="nonempty prompt"):
                [d async for d in engine.generate(EngineRequest("empty", (), SamplingSpec(2)))]
            assert engine.health().status.value == "ready"
        except BaseException as exc:
            exc.add_note(f"MPK engine case: {case}")
            raise
        finally:
            await engine.shutdown()

    asyncio.run(scenario())

"""--engine mpk --model <V4.1 dir> end to end on CPU: the real builder, mapper, loader and app, FakeRuntime.

`bind.py` documents FakeRuntime's greedy id: the logits peak at (digest + 31 * token + position) mod vocab, where
the digest is fixed by the plan and seed. Each test recovers the digest from one observed id and predicts every
other id on the wire from it. Nothing inside the engine is patched; SUPERINFER_MPK_RUNTIME=fake keeps a device
node on the CPU runtime too.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from superinfer.engine.mpk import MPKEngine
from superinfer.engine.types import EngineRequest, FinishReason, SamplingSpec
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.bind import RUNTIME_ENV
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.server.app import create_app
from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime

MAX_LEN = 512


def runtime(tmp_path, monkeypatch, *extra):
    monkeypatch.setenv(RUNTIME_ENV, "fake")
    model = weights.write_synthetic(tmp_path / "DeepSeek-V4.1-Flash", layers=1, experts=6)
    config_path = model / "config.json"
    config = json.loads(config_path.read_text())
    # The synthetic tokenizer covers the text vocab only; native compatibility skips the release multimodal layout.
    config["tokenizer_compatibility"] = "native"
    config_path.write_text(json.dumps(config))
    # Keep only tensors the plan reads: loading a tensor the parameter map leaves unused is refused
    # (docs/CHANGE-REQUESTS.md, "MPK load refuses unused checkpoint tensors").
    plan = build_v41_graph(config, seq_len=MAX_LEN, max_new=MAX_LEN, device="cuda")
    keep = weights.map_parameters(weights.open_checkpoint(model), plan).entries
    index_path = model / weights.INDEX
    index = json.loads(index_path.read_text())
    index["weight_map"] = {name: shard for name, shard in index["weight_map"].items() if name in keep}
    index_path.write_text(json.dumps(index))
    for shard in set(index["weight_map"].values()):
        with (model / shard).open("r+b") as file:
            length = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(length))
            raw = json.dumps({k: v for k, v in header.items() if k == "__metadata__" or k in keep}).encode()
            file.seek(8)
            file.write(raw.ljust(length))  # same header length, so every payload offset still holds
    built = build_runtime(parse_args(["--engine", "mpk", "--model", str(model), "--max-model-len", str(MAX_LEN),
                                      *extra]))
    return built, config


class Greedy:
    """FakeRuntime's documented greedy ids, with the digest recovered from one observed (prompt, first id)."""

    def __init__(self, vocab, prompt, first):
        self.vocab = vocab
        self.digest = (first - 31 * prompt[-1] - (len(prompt) - 1)) % vocab

    def ids(self, prompt, n):
        seq = list(prompt)
        for _ in range(n):
            seq.append((self.digest + 31 * seq[-1] + len(seq) - 1) % self.vocab)
        return seq[len(prompt):]

    def prompt_for(self, first):
        """A one-token prompt whose first greedy id is `first`."""
        return ((first - self.digest) * pow(31, -1, self.vocab) % self.vocab,)


def test_mpk_v41_checkpoint_and_http_boundary(tmp_path, monkeypatch):
    built, config = runtime(tmp_path, monkeypatch)
    vocab = config["text_config"]["vocab_size"]
    assert isinstance(built.engine, MPKEngine)
    assert built.spec.family.value == "deepseek_v4_1"
    assert built.tokenizer.eos_token_ids == (config["eos_token_id"],)
    app = create_app(built.engine, built.tokenizer, built.spec)
    with TestClient(app) as client:
        case = "startup"
        try:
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
            greedy = Greedy(vocab, [7, 8], body["output_ids"][0])
            assert body["request_id"] == "v41-1"
            assert body["output_ids"] == greedy.ids([7, 8], 4)
            assert body["finish_reason"] == "length"
            assert len(body["logprobs"]) == 4 and all(lp < 0 for lp in body["logprobs"])

            case = "/generate streaming"
            stream = client.post("/generate", json={"input_ids": [20], "sampling": {"max_new_tokens": 3}, "stream": True})
            assert stream.status_code == 200, stream.text
            first = greedy.ids([20], 1)[0]
            assert f'"token_ids":[{first}]' in stream.text.replace(" ", "") and stream.text.rstrip().endswith("[DONE]")

            case = "/v1/completions"
            completion = client.post(case, json={"model": built.engine.info.model_id, "prompt": "a", "max_tokens": 2})
            assert completion.status_code == 200, completion.text
            assert completion.json()["usage"]["completion_tokens"] == 2
            prompt = built.tokenizer.encode("a", add_special_tokens=False)
            expected = built.tokenizer.decode(greedy.ids(prompt, 2), skip_special_tokens=True)
            assert completion.json()["choices"][0]["text"] == expected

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


def test_mpk_v41_batch_and_stopping_boundaries(tmp_path, monkeypatch):
    built, config = runtime(tmp_path, monkeypatch, "--mpk-max-batch-size", "2")
    vocab, eos = config["text_config"]["vocab_size"], config["eos_token_id"]

    async def scenario():
        engine = built.engine
        await engine.start()
        case = "batch of two from explicit configuration"
        try:
            async def collect(rid, ids, sampling=SamplingSpec(3, temperature=0.0)):
                return [delta async for delta in engine.generate(EngineRequest(rid, ids, sampling))]

            a, b = await asyncio.gather(collect("a", (1,)), collect("b", (50, 60)))
            a_ids, b_ids = [t for d in a for t in d.token_ids], [t for d in b for t in d.token_ids]
            greedy = Greedy(vocab, (1,), a_ids[0])
            assert a_ids == greedy.ids((1,), 3)
            assert b_ids == greedy.ids((50, 60), 3)
            assert a[-1].finish_reason == b[-1].finish_reason == FinishReason.LENGTH
            assert a[0].prompt_tokens == 1 and b[0].prompt_tokens == 2

            to_eos = greedy.prompt_for(eos)
            after_eos = greedy.ids(to_eos, 3)
            stop = a_ids[1]
            for case, ids, sampling, tokens, finish in (
                ("eos", to_eos, SamplingSpec(5), [eos], FinishReason.STOP),
                ("ignore eos", to_eos, SamplingSpec(3, ignore_eos=True), after_eos, FinishReason.LENGTH),
                ("explicit stop", (1,), SamplingSpec(5, stop_token_ids=(stop,)), a_ids[:2], FinishReason.STOP),
            ):
                deltas = await collect(case, ids, sampling)
                assert [t for d in deltas for t in d.token_ids] == tokens
                assert deltas[-1].finish_reason == finish

            case = "empty prompt leaves the engine ready"
            with pytest.raises(ValueError, match="nonempty prompt"):
                await collect("empty", (), SamplingSpec(2))
            assert engine.health().status.value == "ready"
        except BaseException as exc:
            exc.add_note(f"MPK engine case: {case}")
            raise
        finally:
            await engine.shutdown()

    asyncio.run(scenario())

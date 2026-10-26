"""--engine mpk --model <V4.1 dir> end to end on CPU: the real builder, mapper, loader, app and CPU adapter.

The checkpoint is the tiny 4-layer synthetic one (every weight seeded random, one head row edited so a known prompt
reaches eos). Every id on the wire is checked against
`Greedy`: the same plan bound to its own CPU runtime outside the server, so the test proves the serving path relays
exactly what the plan computes. SUPERINFER_MPK_RUNTIME=cpu keeps a device node on the CPU adapter too.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from superinfer.engine.mpk import MPKEngine
from superinfer.engine.types import EngineRequest, FinishReason, SamplingSpec
from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.bind import RUNTIME_ENV, bind_runtime
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.server.app import create_app
from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime

MAX_LEN = 512


EOS_PROMPT = (5,)  # the checkpoint is edited so this prompt's first greedy id is eos


def runtime(tmp_path, monkeypatch, *extra, widths=None):
    monkeypatch.setenv(RUNTIME_ENV, "cpu")
    model = weights.write_synthetic(tmp_path / "DeepSeek-V4.1-Flash", layers=4, tiny=True, widths=widths)
    config = json.loads((model / "config.json").read_text())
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
    steer_to_eos(model, config, plan)
    built = build_runtime(parse_args(["--engine", "mpk", "--model", str(model), "--max-model-len", str(MAX_LEN),
                                      *extra]))
    return built, config, Greedy(model, config, plan)


def steer_to_eos(model, config, plan):
    """Make EOS_PROMPT's first greedy id eos: the head row of eos becomes the winning row scaled away from zero
    (x2 for a positive logit, x0.5 for a negative one; both exact in BF16), so its logit is strictly the largest."""
    eos = config["eos_token_id"]
    row = Greedy(model, config, plan).logits(EOS_PROMPT)
    winner = int(row.argmax())
    index = weights.open_checkpoint(model)
    head = index.tensors[index.resolve("head.weight")]
    width = head.shape[1] * 2
    with (model / head.shard).open("r+b") as file:
        base = 8 + int.from_bytes(file.read(8), "little") + head.offsets[0]
        file.seek(base + winner * width)
        bits = np.frombuffer(file.read(width), dtype=np.uint16)
        scaled = (bits.astype(np.uint32) << 16).view(np.float32) * (2.0 if row[winner] > 0 else 0.5)
        file.seek(base + eos * width)
        file.write((scaled.view(np.uint32) >> 16).astype(np.uint16).tobytes())
    assert Greedy(model, config, plan).ids(EOS_PROMPT, 1) == [eos]


class Greedy:
    """Greedy ids from the plan on a CPU runtime of its own, bound outside the server."""

    def __init__(self, model, config, plan):
        pmap = weights.map_parameters(weights.open_checkpoint(model), plan)
        self.runtime = bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=MAX_LEN, weights=pmap,
                                    config=config)
        load_checkpoint(model, self.runtime.load_weight)

    def logits(self, prompt):
        try:
            return self.runtime.prefill(0, list(prompt))
        finally:
            self.runtime.free(0)

    def ids(self, prompt, n):
        prompt = list(prompt)
        try:
            out = [int(self.runtime.prefill(0, prompt).argmax())]
            while len(out) < n:
                out.append(int(self.runtime.decode([0], [out[-1]], [len(prompt) + len(out) - 1])[0].argmax()))
        finally:
            self.runtime.free(0)
        return out


@pytest.mark.portable
def test_mpk_v41_checkpoint_and_http_boundary(tmp_path, monkeypatch):
    built, config, greedy = runtime(tmp_path, monkeypatch)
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


@pytest.mark.portable
def test_mpk_v41_batch_and_stopping_boundaries(tmp_path, monkeypatch):
    built, config, greedy = runtime(tmp_path, monkeypatch, "--mpk-max-batch-size", "2")
    eos = config["eos_token_id"]

    async def scenario():
        engine = built.engine
        await engine.start()
        case = "batch of two from explicit configuration"
        try:
            async def collect(rid, ids, sampling=SamplingSpec(3, temperature=0.0)):
                return [delta async for delta in engine.generate(EngineRequest(rid, ids, sampling))]

            a, b = await asyncio.gather(collect("a", (1,)), collect("b", (50, 60)))
            a_ids, b_ids = [t for d in a for t in d.token_ids], [t for d in b for t in d.token_ids]
            assert a_ids == greedy.ids((1,), 3)
            assert b_ids == greedy.ids((50, 60), 3)
            assert a[-1].finish_reason == b[-1].finish_reason == FinishReason.LENGTH
            assert a[0].prompt_tokens == 1 and b[0].prompt_tokens == 2

            to_eos = EOS_PROMPT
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

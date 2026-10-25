"""Speculation on the surface: the request knob, the terminal-chunk field, and correctness of
draft-and-verify bundles under stop strings, stop token ids, abort and an exact max_new_tokens.

The stub drafts min(k, budget - emitted - 1) positions per decode step and misses every 4th output
position (superinfer/engine/stub.py), so its tokens are identical for every k and its acceptance is
deterministic and below 1.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from superinfer.engine.stub import StubEngine
from superinfer.engine.types import FinishReason, TokenDelta
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app

MODEL = "stub-model"
SPEC_KEYS = {"accepted_tokens", "drafted_tokens", "acceptance_rate"}


def app(engine=None):
    return create_app(engine or StubEngine(model_id=MODEL), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))


@pytest.fixture
def client():
    with TestClient(app()) as c:
        yield c


def sse(response) -> list[dict]:
    rows = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert rows.pop() == "[DONE]"
    return [json.loads(row) for row in rows]


def generate(client, input_ids, max_new_tokens, draft=None, stream=False, **sampling):
    body = {"input_ids": input_ids, "sampling": {"max_new_tokens": max_new_tokens, **sampling}, "stream": stream}
    if draft is not None:
        body["speculation"] = {"draft_tokens": draft}
    response = client.post("/generate", json=body)
    assert response.status_code == 200, response.text
    return sse(response) if stream else response.json()


# -- the knob and the field ---------------------------------------------------------------------


def test_terminal_chunk_reports_draft_counts_and_deltas_keep_shape(client):
    chunks = generate(client, [7, 8, 9], 8, draft=3, stream=True)
    assert [len(c["token_ids"]) for c in chunks] == [1, 3, 4]  # prefill, then accepted prefix + bonus
    assert all("speculation" not in c for c in chunks[:-1])
    assert set(chunks[0]) == set(generate(client, [7, 8, 9], 8, stream=True)[0])  # deltas: same keys as k=0
    assert chunks[-1]["finish_reason"] == "length"
    assert chunks[-1]["speculation"] == {"accepted_tokens": 5, "drafted_tokens": 6, "acceptance_rate": 5 / 6}
    assert [t for c in chunks for t in c["token_ids"]] == [7, 8, 9, 7, 8, 9, 7, 8]


def test_json_response_and_disabled_speculation(client):
    body = generate(client, [7, 8, 9], 8, draft=3)
    assert body["speculation"] == {"accepted_tokens": 5, "drafted_tokens": 6, "acceptance_rate": 5 / 6}
    off = generate(client, [7, 8, 9], 8, draft=0)
    assert off["speculation"] == {"accepted_tokens": 0, "drafted_tokens": 0, "acceptance_rate": None}
    assert off["output_ids"] == body["output_ids"]


def test_omitted_knob_uses_engine_policy():
    with TestClient(app(StubEngine(model_id=MODEL, draft_tokens=3))) as c:
        policy = generate(c, [7, 8, 9], 8)
        assert policy["speculation"]["drafted_tokens"] == 6
        assert generate(c, [7, 8, 9], 8, draft=0)["speculation"]["drafted_tokens"] == 0


@pytest.mark.parametrize("speculation", [{"draft_tokens": -1}, {"draft_tokens": 17}, {}, {"draft_tokens": 1, "x": 1}])
@pytest.mark.parametrize("path", ["/generate", "/v1/completions", "/v1/chat/completions"])
def test_bad_knob_is_400(client, path, speculation):
    bodies = {
        "/generate": {"input_ids": [1], "sampling": {"max_new_tokens": 2}},
        "/v1/completions": {"model": MODEL, "prompt": "ab", "max_tokens": 2},
        "/v1/chat/completions": {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]},
    }
    response = client.post(path, json={**bodies[path], "speculation": speculation})
    assert response.status_code == 400 and response.json()["error"]["type"] == "invalid_request_error"


def test_engine_rejection_of_a_draft_length_is_400_before_the_stream():
    class FixedDraft(StubEngine):
        async def generate(self, request):
            if request.speculation is not None and request.speculation.draft_tokens != 5:
                raise ValueError("draft length is process-wide")
            async for delta in super().generate(request):
                yield delta

    with TestClient(app(FixedDraft(model_id=MODEL))) as c:
        response = c.post("/generate", json={"input_ids": [1], "sampling": {"max_new_tokens": 2}, "stream": True,
                                             "speculation": {"draft_tokens": 3}})
    assert response.status_code == 400 and "process-wide" in response.json()["error"]["message"]


def test_openai_routes_carry_the_knob_and_the_field(client):
    chat = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 8,
            "speculation": {"draft_tokens": 3}}
    body = client.post("/v1/chat/completions", json=chat).json()
    assert set(body["speculation"]) == SPEC_KEYS and body["speculation"]["drafted_tokens"] > 0
    chunks = sse(client.post("/v1/chat/completions", json={**chat, "stream": True,
                                                            "stream_options": {"include_usage": True}}))
    finish = [c for c in chunks if c["choices"] and c["choices"][0].get("finish_reason")]
    assert len(finish) == 1 and finish[0]["speculation"] == body["speculation"]
    assert all("speculation" not in c for c in chunks if c is not finish[0])

    completion = {"model": MODEL, "prompt": "abcdef", "max_tokens": 8, "speculation": {"draft_tokens": 3}}
    body = client.post("/v1/completions", json=completion).json()
    assert body["speculation"] == {"accepted_tokens": 5, "drafted_tokens": 6, "acceptance_rate": 5 / 6}
    chunks = sse(client.post("/v1/completions", json={**completion, "stream": True}))
    assert [c.get("speculation") for c in chunks] == [None] * (len(chunks) - 1) + [body["speculation"]]


# -- correctness: stop string, stop_token_ids, abort, exact max_new_tokens -----------------------


@pytest.mark.parametrize("draft", [0, 1, 3, 5])
def test_stop_string_inside_a_speculative_bundle(client, draft):
    # "abcdef" replays as a|bcd|... with k=3: the stop "cd" ends inside the first decode bundle.
    body = client.post("/v1/completions", json={"model": MODEL, "prompt": "abcdef", "max_tokens": 12, "stop": "cd",
                                                 "speculation": {"draft_tokens": draft}}).json()
    assert body["choices"][0]["text"] == "ab" and body["choices"][0]["finish_reason"] == "stop"
    assert body["speculation"]["accepted_tokens"] <= body["speculation"]["drafted_tokens"]
    chunks = sse(client.post("/v1/completions", json={"model": MODEL, "prompt": "abcdef", "max_tokens": 12,
                                                       "stop": ["cd"], "stream": True,
                                                       "speculation": {"draft_tokens": draft}}))
    assert "".join(c["choices"][0]["text"] for c in chunks) == "ab"


@pytest.mark.parametrize("draft", [0, 1, 3, 5])
def test_stop_token_id_inside_a_speculative_bundle(client, draft):
    # [7, 5, 8, 9]: with k>0 the first decode bundle is (5, 8, ...); output must end at 5.
    body = generate(client, [7, 5, 8, 9], 12, draft=draft, stop_token_ids=[5])
    assert body["output_ids"] == [7, 5] and body["finish_reason"] == "stop"
    assert body["usage"]["completion_tokens"] == 2


def test_server_cuts_a_bundle_at_a_stop_token_the_engine_did_not_honour():
    class IgnoresStops(StubEngine):
        async def generate(self, request):
            yield TokenDelta(request.request_id, (7,), prompt_tokens=1)
            yield TokenDelta(request.request_id, (8, 5, 9, 9), drafted_tokens=3, accepted_tokens=3)
            raise AssertionError("server read past the stop token")

    with TestClient(app(IgnoresStops(model_id=MODEL))) as c:
        body = generate(c, [1], 10, stop_token_ids=[5])
    assert body["output_ids"] == [7, 8, 5] and body["finish_reason"] == "stop"
    assert body["speculation"] == {"accepted_tokens": 3, "drafted_tokens": 3, "acceptance_rate": 1.0}


@pytest.mark.parametrize("draft", [1, 3, 5])
def test_abort_mid_stream_with_speculation(draft):
    async def run():
        started = asyncio.Event()

        class Signalled(StubEngine):
            async def generate(self, request):
                async for delta in super().generate(request):
                    started.set()
                    yield delta

        served = app(Signalled(model_id=MODEL, step_delay_s=0.01))
        async with served.router.lifespan_context(served):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=served), base_url="http://i") as c:
                pending = asyncio.create_task(c.post("/generate", headers={"X-Request-Id": "spec-abort"}, json={
                    "input_ids": [7, 8, 9], "sampling": {"max_new_tokens": 200}, "stream": True,
                    "speculation": {"draft_tokens": draft}}))
                await asyncio.wait_for(started.wait(), 2)
                await asyncio.sleep(0.03)
                aborted = await c.post("/requests/spec-abort/abort")
                return aborted, await asyncio.wait_for(pending, 2)

    aborted, stream = asyncio.run(run())
    assert aborted.status_code == 200
    chunks = sse(stream)
    tokens = [t for c in chunks for t in c["token_ids"]]
    assert 0 < len(tokens) < 200 and tokens == [(7, 8, 9)[i % 3] for i in range(len(tokens))]
    assert chunks[-1]["finish_reason"] == "abort" and set(chunks[-1]["speculation"]) == SPEC_KEYS
    assert chunks[-1]["usage"]["completion_tokens"] == len(tokens)
    assert all("speculation" not in c for c in chunks[:-1])


@pytest.mark.parametrize("draft", [1, 3, 5])
@pytest.mark.parametrize("budget", range(1, 11))
def test_exact_max_new_tokens_never_overshoots(client, draft, budget):
    reference = generate(client, [7, 8, 9], budget, draft=0)["output_ids"]
    body = generate(client, [7, 8, 9], budget, draft=draft)
    assert body["output_ids"] == reference and len(reference) == budget
    assert body["finish_reason"] == "length" and body["usage"]["completion_tokens"] == budget
    text = client.post("/v1/completions", json={"model": MODEL, "prompt": "abc", "max_tokens": budget,
                                                 "speculation": {"draft_tokens": draft}}).json()
    assert text["choices"][0]["text"] == ("abc" * 4)[:budget] and text["usage"]["completion_tokens"] == budget


class Overshoots(StubEngine):
    """Emits one token past the budget in its last bundle, the classic draft-verify off-by-one."""

    def __init__(self, terminal: bool):
        super().__init__(model_id=MODEL)
        self.terminal = terminal

    async def generate(self, request):
        budget = request.sampling.max_new_tokens
        yield TokenDelta(request.request_id, (97,), prompt_tokens=len(request.input_ids))
        yield TokenDelta(request.request_id, (98,) * budget, drafted_tokens=budget - 1, accepted_tokens=budget - 1,
                         finish_reason=FinishReason.LENGTH if self.terminal else None)
        if not self.terminal:
            await asyncio.sleep(3600)  # the server must stop reading at the budget, not wait for the engine


@pytest.mark.parametrize("terminal", [True, False])
def test_server_cuts_an_overshooting_bundle_to_max_new_tokens(terminal):
    with TestClient(app(Overshoots(terminal))) as c:
        body = generate(c, [1], 4)
        assert body["output_ids"] == [97, 98, 98, 98] and body["finish_reason"] == "length"
        assert body["usage"]["completion_tokens"] == 4
        chunks = generate(c, [1], 4, stream=True)
        assert [len(chunk["token_ids"]) for chunk in chunks] == [1, 3] and chunks[-1]["finish_reason"] == "length"
        text = c.post("/v1/completions", json={"model": MODEL, "prompt": "x", "max_tokens": 4}).json()
        assert text["choices"][0]["text"] == "abbb" and text["choices"][0]["finish_reason"] == "length"
        assert text["usage"]["completion_tokens"] == 4


# -- batch invariance ---------------------------------------------------------------------------


def test_same_seed_and_prompt_are_invariant_to_a_batch_neighbour():
    """Server-layer half of batch invariance: tokens and draft counters of a request do not depend on
    a concurrent neighbour. The engine half (DEEPINFER_BATCH_INVARIANT=1 with NextN) needs a GPU:
    tests/server/adapter/test_speculation_gpu.py."""
    target = {"input_ids": [3, 1, 4, 1, 5, 9, 2, 6], "stream": True, "speculation": {"draft_tokens": 3},
              "sampling": {"max_new_tokens": 40, "seed": 1234, "temperature": 0.7}}
    neighbour = {"input_ids": [2, 7, 1, 8], "stream": True, "speculation": {"draft_tokens": 5},
                 "sampling": {"max_new_tokens": 60, "seed": 99}}

    async def run():
        served = app(StubEngine(model_id=MODEL, step_delay_s=0.002))
        async with served.router.lifespan_context(served):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=served), base_url="http://i") as c:
                alone = await c.post("/generate", json=target)
                batched, _ = await asyncio.gather(c.post("/generate", json=target), c.post("/generate", json=neighbour))
                return sse(alone), sse(batched)

    alone, batched = asyncio.run(run())
    assert [t for c in alone for t in c["token_ids"]] == [t for c in batched for t in c["token_ids"]]
    assert alone[-1]["speculation"] == batched[-1]["speculation"]
    assert alone[-1]["usage"] == batched[-1]["usage"]


@pytest.mark.parametrize("draft", [1, 3, 5])
@pytest.mark.parametrize("budget", range(1, 11))
def test_stub_engine_itself_drafts_within_the_budget(draft, budget):
    """The engine side of the off-by-one, without the server's cut: no bundle may cross the budget."""
    from superinfer.engine.types import EngineRequest, SamplingSpec, SpeculationSpec

    async def run():
        engine = StubEngine()
        await engine.start()
        request = EngineRequest("r", (7, 8, 9), SamplingSpec(budget), speculation=SpeculationSpec(draft))
        return [delta async for delta in engine.generate(request)]

    deltas = asyncio.run(run())
    assert sum(len(d.token_ids) for d in deltas) == budget and deltas[-1].finish_reason == FinishReason.LENGTH
    assert all(d.accepted_tokens <= d.drafted_tokens <= draft for d in deltas)

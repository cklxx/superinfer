"""HTTP serialization uses frozen events; the two real-manager checks remain seam tests."""

import json

import pytest
from fastapi.testclient import TestClient

from superinfer.engine.stub import StubEngine
from superinfer.engine.types import EngineRequest, FinishReason, SamplingSpec
from superinfer.managers.tokenizer_manager import DecodedLogprob, GenerationEvent, PreparedRequest, UsageCounts
from superinfer.models.parsers import ToolCallFragment
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server import app as app_module
from superinfer.server.protocol import ChatCompletionChunk, ChatCompletionResponse, CompletionResponse

CHAT = {"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]}
COMPLETION = {"model": "stub-model", "prompt": "hi"}
LOG = DecodedLogprob("é", b"\xc3\xa9", -0.2, (("e", b"e", -0.4),))


class EventSource:
    """A seam test double, with no tokenization, decoding or family logic."""

    def __init__(self):
        self.events = [GenerationEvent(content="é", logprobs=(LOG,)), GenerationEvent(
            content="!", finish_reason=FinishReason.LENGTH, usage=UsageCounts(5, 2, 3),
        )]
        self.closed = False
        self.prepared = None
        self.error = None

    def prepare_chat(self, request_id, body, arrival_time):
        self.prepared = (request_id, body, arrival_time)
        if self.error:
            raise self.error
        return PreparedRequest(EngineRequest(request_id, (1,), SamplingSpec(2)), (), False, False, True)

    prepare_completion = prepare_chat

    async def stream(self, prepared):
        try:
            for event in self.events:
                if isinstance(event, Exception):
                    raise event
                yield event
        finally:
            self.closed = True


@pytest.fixture
def pipeline(monkeypatch):
    source = EventSource()
    monkeypatch.setattr(app_module, "TokenizerManager", lambda engine, tokenizer, spec: source)
    return source


def chunks(response):
    rows = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert rows.pop() == "[DONE]"
    return [json.loads(row) for row in rows]


@pytest.mark.parametrize("path,body,chat", [
    ("/v1/chat/completions", CHAT, True), ("/v1/completions", COMPLETION, False),
])
def test_openai_json_logprobs_and_usage(client, pipeline, path, body, chat):
    response = client.post(path, json={**body, "logprobs": True if chat else 1},
                           headers={"X-Request-Id": "openai-1"})
    assert response.status_code == 200, response.text
    model = ChatCompletionResponse if chat else CompletionResponse
    result = model.model_validate(response.json())
    assert result.id == response.headers["X-Request-Id"] == "openai-1"
    assert result.model == "stub-model" and result.created > 0
    assert result.usage.model_dump() == {
        "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 3},
    }
    choice = result.choices[0]
    assert choice.finish_reason == "length"
    if chat:
        assert choice.message.content == "é!" and choice.message.role == "assistant"
        assert choice.logprobs.content[0].bytes == [195, 169]
        assert choice.logprobs.content[0].top_logprobs[0].token == "e"
    else:
        assert choice.text == "é!"
        assert choice.logprobs.tokens == ["é"] and choice.logprobs.text_offset == [0]
        assert choice.logprobs.top_logprobs == [{"e": -0.4}]
    assert pipeline.prepared[0] == "openai-1" and pipeline.prepared[2] > 0
    assert pipeline.closed


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("include_usage", [False, True])
def test_openai_stream_shape_and_usage(client, pipeline, chat, include_usage):
    path, body = ("/v1/chat/completions", CHAT) if chat else ("/v1/completions", COMPLETION)
    response = client.post(path, json={**body, "stream": True, "stream_options": {"include_usage": include_usage}})
    assert response.status_code == 200
    model = ChatCompletionChunk if chat else CompletionResponse
    rows = chunks(response)
    for row in rows:
        model.model_validate(row)
        assert row["id"] == response.headers["X-Request-Id"]
    if chat:
        assert rows[0]["choices"][0]["delta"] == {"role": "assistant"}
        assert "".join(row["choices"][0]["delta"].get("content", "") for row in rows if row["choices"]) == "é!"
    if include_usage:
        assert rows[-1]["choices"] == [] and rows[-1]["usage"]["completion_tokens"] == 2
        assert all("usage" not in row for row in rows[:-1])
    else:
        assert all("usage" not in row for row in rows)
    assert next(row for row in reversed(rows) if row["choices"])["choices"][0]["finish_reason"] == "length"
    assert pipeline.closed


@pytest.mark.parametrize("stream", [False, True])
def test_chat_reasoning_and_interleaved_tool_fragments(client, pipeline, stream):
    pipeline.events = [
        GenerationEvent(reasoning="think "), GenerationEvent(reasoning="more"),
        GenerationEvent(tool_calls=(ToolCallFragment(1, "call-b", "second", '{"b":'),
                                    ToolCallFragment(0, "call-a", "first", '{"a":'))),
        GenerationEvent(tool_calls=(ToolCallFragment(0, None, None, "1}"), ToolCallFragment(1, None, None, "2}"))),
        GenerationEvent(finish_reason=FinishReason.STOP, usage=UsageCounts(12, 8, 4)),
    ]
    response = client.post("/v1/chat/completions", json={**CHAT, "stream": stream})
    assert response.status_code == 200
    if stream:
        rows = chunks(response)
        assert rows[-1]["choices"][0]["finish_reason"] == "tool_calls"
        deltas = [row["choices"][0]["delta"] for row in rows]
        assert "".join(d.get("reasoning_content", "") for d in deltas) == "think more"
        calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
        assert calls[0] == {"index": 1, "id": "call-b", "type": "function", "function": {"name": "second", "arguments": '{"b":'}}
        assert calls[2] == {"index": 0, "function": {"arguments": "1}"}}
        assert rows[-1]["choices"][0]["delta"] == {}
    else:
        choice = ChatCompletionResponse.model_validate(response.json()).choices[0]
        assert choice.finish_reason == "tool_calls" and choice.message.content is None
        assert choice.message.reasoning_content == "think more"
        assert [(c.id, c.function.name, c.function.arguments) for c in choice.message.tool_calls] == [
            ("call-a", "first", '{"a":1}'), ("call-b", "second", '{"b":2}'),
        ]


def test_legacy_logprob_offsets_accumulate_across_events(client, pipeline):
    pipeline.events[1] = GenerationEvent(content="é", logprobs=(LOG,), finish_reason=FinishReason.STOP,
                                         usage=UsageCounts(5, 2, 0))
    response = client.post("/v1/completions", json={**COMPLETION, "logprobs": 0})
    log = response.json()["choices"][0]["logprobs"]
    assert log["tokens"] == ["é", "é"] and log["text_offset"] == [0, 1]


@pytest.mark.parametrize("path,body", [("/v1/chat/completions", CHAT), ("/v1/completions", COMPLETION)])
def test_manager_validation_maps_to_400(client, pipeline, path, body):
    pipeline.error = ValueError("bad tool choice")
    response = client.post(path, json={**body, "stream": True})
    assert response.status_code == 400 and "bad tool choice" in response.json()["error"]["message"]


@pytest.mark.parametrize("changes", [{"model": "unknown"}, {"top_k": 0}])
def test_openai_route_validation_before_manager(client, pipeline, changes):
    response = client.post("/v1/chat/completions", json={**CHAT, **changes})
    assert response.status_code == 400 and pipeline.prepared is None


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("first", [False, True])
def test_openai_engine_failure(client, pipeline, chat, first):
    path, body = ("/v1/chat/completions", CHAT) if chat else ("/v1/completions", COMPLETION)
    pipeline.events = [RuntimeError("worker failed")] if first else [GenerationEvent(content="hi"), RuntimeError("worker failed")]
    response = client.post(path, json={**body, "stream": True})
    if first:
        assert response.status_code == 500 and response.json()["error"]["type"] == "server_error"
    else:
        assert response.status_code == 200
        assert chunks(response)[-1]["choices"][0]["finish_reason"] == "error"
    assert pipeline.closed


@pytest.fixture
def real_manager_client():
    engine = StubEngine(model_id="stub-model")
    tokenizer, spec = ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1)
    try:
        app_module.TokenizerManager(engine, tokenizer, spec)
    except NotImplementedError as exc:
        if str(exc) == "group B":
            pytest.skip("waiting for group B TokenizerManager")
        raise
    with TestClient(app_module.create_app(engine, tokenizer, spec)) as client:
        yield client


@pytest.mark.seam
def test_real_manager_chat_route(real_manager_client):
    for stream in (False, True):
        response = real_manager_client.post("/v1/chat/completions", json={
            **CHAT, "max_completion_tokens": 3, "reasoning_effort": "none", "stream": stream,
            "stream_options": {"include_usage": True},
        })
        assert response.status_code == 200, response.text
        if stream:
            rows = chunks(response)
            for row in rows:
                ChatCompletionChunk.model_validate(row)
            assert rows[-1]["choices"] == [] and rows[-1]["usage"]["completion_tokens"] == 3
        else:
            assert ChatCompletionResponse.model_validate(response.json()).usage.completion_tokens == 3


@pytest.mark.seam
def test_real_manager_completion_route(real_manager_client):
    for stream in (False, True):
        response = real_manager_client.post("/v1/completions", json={
            **COMPLETION, "max_tokens": 3, "stream": stream, "stream_options": {"include_usage": True},
        })
        assert response.status_code == 200, response.text
        if stream:
            rows = chunks(response)
            for row in rows:
                CompletionResponse.model_validate(row)
            assert "".join(c["text"] for row in rows for c in row["choices"]) == "hih"
            assert rows[-1]["usage"]["completion_tokens"] == 3
        else:
            result = CompletionResponse.model_validate(response.json())
            assert result.choices[0].text == "hih" and result.usage.completion_tokens == 3


@pytest.mark.parametrize("events", [
    [], [GenerationEvent(content="unfinished")],
    [GenerationEvent(finish_reason=FinishReason.STOP)], [OSError("worker socket closed")],
])
@pytest.mark.parametrize("chat", [False, True])
def test_invalid_or_failed_nonstream_producer_is_500(client, pipeline, events, chat):
    pipeline.events = events
    path, body = ("/v1/chat/completions", CHAT) if chat else ("/v1/completions", COMPLETION)
    response = client.post(path, json=body, headers={"X-Request-Id": "failure"})
    assert response.status_code == 500 and response.json()["error"]["type"] == "server_error"
    assert response.headers["X-Request-Id"] == "failure"
    assert pipeline.closed and client.post("/cache/flush").status_code == 200

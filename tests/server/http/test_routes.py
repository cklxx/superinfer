"""The eight HTTP entry points: one successful exchange and one refusal each."""

import json

from fastapi.testclient import TestClient

from superinfer.engine.stub import StubEngine
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app

MODEL = "stub-model"
NATIVE = {"input_ids": [104, 105], "sampling": {"max_new_tokens": 4}}
CHAT = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 4, "reasoning_effort": "none"}
COMPLETION = {"model": MODEL, "prompt": "hi", "max_tokens": 4}


def events(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    rows = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert rows.pop() == "[DONE]"
    return [json.loads(row) for row in rows]


def assert_error(response, status, kind):
    assert response.status_code == status, response.text
    assert response.json()["error"]["type"] == kind
    assert response.json()["error"]["message"]


def test_health_ready(client):
    response = client.get("/health", headers={"X-Request-Id": "health-check"})
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "detail": ""}
    assert response.headers["X-Request-Id"] == "health-check"


def test_health_unavailable():
    app = create_app(StubEngine(), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
    # Without a lifespan, Engine.start() has not established readiness.
    client = TestClient(app)
    try:
        response = client.get("/health")
        assert_error(client.post("/generate", json=NATIVE), 503, "unavailable_error")
        assert_error(client.post("/cache/flush"), 503, "unavailable_error")
    finally:
        client.close()
    assert response.status_code == 503
    assert response.json()["status"] == "starting"


def test_server_info(client):
    response = client.get("/server_info")
    assert response.status_code == 200
    body = response.json()
    assert (body["engine"], body["role"], body["model_id"]) == ("stub", "unified", MODEL)
    assert body["max_model_len"] > 0
    assert body["load"]["num_running"] == body["load"]["num_waiting"] == 0
    assert body["disagg"] is False and body["disagg_reason"]


def test_server_info_rejects_write(client):
    # Metadata has no unavailable response; the public failure is a disallowed method.
    response = client.post("/server_info")
    assert response.status_code == 405
    assert response.json()["detail"] == "Method Not Allowed"


def test_models(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == MODEL
    assert body["data"][0]["object"] == "model"
    assert body["data"][0]["max_model_len"] > 0


def test_models_rejects_write(client):
    response = client.post("/v1/models")
    assert response.status_code == 405
    assert response.json()["detail"] == "Method Not Allowed"


def test_generate_json_and_stream(client):
    request = {**NATIVE, "sampling": {"max_new_tokens": 4, "return_logprobs": True, "top_logprobs": 1},
               "speculation": {"draft_tokens": 3}}
    response = client.post("/generate", json=request, headers={"X-Request-Id": "native"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["request_id"] == response.headers["X-Request-Id"] == "native"
    assert body["output_ids"] == [104, 105, 104, 105]
    assert body["finish_reason"] == "length"
    assert body["logprobs"] == [0.0] * 4
    assert len(body["top_logprobs"]) == len(body["output_ids"])
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 4, "cached_tokens": 0}
    assert body["speculation"]["drafted_tokens"] > 0
    assert 0 <= body["speculation"]["accepted_tokens"] <= body["speculation"]["drafted_tokens"]
    chunks = events(client.post("/generate", json={**request, "stream": True}))
    assert [token for chunk in chunks for token in chunk["token_ids"]] == body["output_ids"]
    assert chunks[-1]["usage"] == body["usage"]
    assert chunks[-1]["speculation"] == body["speculation"]
    assert all(chunk.get("usage") is None for chunk in chunks[:-1])


def test_generate_rejects_invalid_request(client):
    response = client.post("/generate", json={**NATIVE, "stream": True, "speculation": {"draft_tokens": -1}})
    assert_error(response, 400, "invalid_request_error")
    limit = client.get("/server_info").json()["max_model_len"]
    response = client.post("/generate", json={**NATIVE, "stream": True, "input_ids": [1] * limit})
    assert_error(response, 400, "invalid_request_error")
    assert "prompt must be shorter" in response.json()["error"]["message"]


def test_completion_json_and_stream(client):
    response = client.post("/v1/completions", json={**COMPLETION, "logprobs": 1})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "text_completion" and body["model"] == MODEL
    assert body["choices"][0]["text"] == "hihi"
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["choices"][0]["logprobs"]["tokens"] == list("hihi")
    assert body["usage"]["prompt_tokens"] == 2 and body["usage"]["completion_tokens"] == 4
    chunks = events(client.post("/v1/completions", json={**COMPLETION, "stream": True,
                                                       "stream_options": {"include_usage": True}}))
    assert "".join(choice["text"] for chunk in chunks for choice in chunk["choices"]) == "hihi"
    assert chunks[-1]["usage"] == body["usage"]


def test_completion_rejects_unknown_field(client):
    response = client.post("/v1/completions", json={**COMPLETION, "frequency_penalty": 0.5})
    assert_error(response, 400, "invalid_request_error")
    assert "frequency_penalty" in response.json()["error"]["message"]


def test_chat_json_and_stream(client):
    response = client.post("/v1/chat/completions", json=CHAT)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "chat.completion" and body["model"] == MODEL
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant" and choice["finish_reason"] == "length"
    assert isinstance(choice["message"]["content"], str) and choice["message"]["content"]
    assert body["usage"]["completion_tokens"] == 4
    chunks = events(client.post("/v1/chat/completions", json={**CHAT, "stream": True,
                                                            "stream_options": {"include_usage": True}}))
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    content = "".join(item["delta"].get("content", "") for chunk in chunks for item in chunk["choices"])
    assert content == choice["message"]["content"]
    assert chunks[-1]["usage"] == body["usage"]


def test_chat_rejects_unknown_model(client):
    response = client.post("/v1/chat/completions", json={**CHAT, "model": "missing"})
    assert_error(response, 400, "invalid_request_error")
    assert "unknown model" in response.json()["error"]["message"]


def test_abort_running_request(live_server):
    with live_server.stream("POST", "/generate", json={**NATIVE, "stream": True,
                            "sampling": {"max_new_tokens": 100}}, headers={"X-Request-Id": "abort-me"}) as response:
        assert response.status_code == 200
        lines = response.iter_lines()
        assert next(lines).startswith("data: ")
        aborted = live_server.post("/requests/abort-me/abort")
        assert aborted.status_code == 200
        assert aborted.json() == {"request_id": "abort-me", "aborted": True}
        chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
        assert chunks[-1]["finish_reason"] == "abort"
    assert live_server.post("/requests/abort-me/abort").status_code == 404


def test_abort_unknown_request(client):
    assert_error(client.post("/requests/missing/abort"), 404, "not_found_error")


def test_flush_idle_cache(client):
    response = client.post("/cache/flush")
    assert response.status_code == 200
    assert response.json() == {"freed_blocks": 0}


def test_flush_refuses_active_request(live_server):
    with live_server.stream("POST", "/generate", json={**NATIVE, "stream": True,
                            "sampling": {"max_new_tokens": 100}}, headers={"X-Request-Id": "busy"}) as response:
        lines = response.iter_lines()
        assert next(lines).startswith("data: ")
        assert_error(live_server.post("/cache/flush"), 503, "unavailable_error")
        assert_error(live_server.post("/generate", json=NATIVE, headers={"X-Request-Id": "busy"}),
                     400, "invalid_request_error")
        assert live_server.post("/requests/busy/abort").status_code == 200

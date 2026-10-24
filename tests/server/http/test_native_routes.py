import asyncio
import json
import socket
import subprocess
import sys
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from superinfer.engine.stub import StubEngine
from superinfer.engine.types import EngineRole, FinishReason, TokenDelta, TopLogprob
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app
from superinfer.server.protocol import GenerateChunk, GenerateResponse

BODY = {"input_ids": [7, 8], "sampling": {"max_new_tokens": 4}}


def sse(response):
    rows = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert rows.pop() == "[DONE]"
    return [json.loads(row) for row in rows]


def test_generate_json_and_logprobs(client):
    response = client.post("/generate", headers={"X-Request-Id": "native-1"}, json={
        **BODY, "sampling": {"max_new_tokens": 4, "return_logprobs": True, "top_logprobs": 1},
    })
    assert response.status_code == 200
    body = GenerateResponse.model_validate(response.json())
    assert response.headers["X-Request-Id"] == body.request_id == "native-1"
    assert body.output_ids == [7, 8, 7, 8]
    assert body.logprobs == [0.0] * 4
    assert len(body.top_logprobs) == 4
    assert body.finish_reason == "length"
    assert body.usage.model_dump() == {"prompt_tokens": 2, "completion_tokens": 4, "cached_tokens": 0}
    assert client.post("/requests/native-1/abort").status_code == 404


def test_generate_sse_and_final_usage(client):
    response = client.post("/generate", json={**BODY, "stream": True})
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    chunks = [GenerateChunk.model_validate(row) for row in sse(response)]
    assert [t for chunk in chunks for t in chunk.token_ids] == [7, 8, 7, 8]
    assert all(chunk.usage is None for chunk in chunks[:-1])
    assert chunks[-1].usage.prompt_tokens == 2 and chunks[-1].usage.completion_tokens == 4
    assert chunks[-1].request_id == response.headers["X-Request-Id"]


def test_native_stop_in_speculative_delta_preserves_counts_and_logprobs():
    class BatchedEngine(StubEngine):
        async def generate(self, request):
            yield TokenDelta(request.request_id, (7, 8, 9), (-0.1, -0.2, -0.3),
                             ((TopLogprob(7, -0.1),), (), ()), prompt_tokens=10, cached_tokens=4)
            raise AssertionError("server failed to stop at a stop token")

    with TestClient(create_app(BatchedEngine(), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))) as c:
        result = c.post("/generate", json={"input_ids": [1], "sampling": {
            "max_new_tokens": 5, "stop_token_ids": [8], "return_logprobs": True, "top_logprobs": 1,
        }}).json()
    assert result["output_ids"] == [7, 8] and result["logprobs"] == [-0.1, -0.2]
    assert len(result["top_logprobs"]) == 2 and result["finish_reason"] == "stop"
    assert result["usage"] == {"prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4}


@pytest.mark.parametrize("changes", [
    {"images": ["bad!"]}, {"input_ids": [1] * 64},
    {"sampling": {"max_new_tokens": 1, "top_k": 0}},
    {"disaggregation": {"room": 1, "prefill_endpoint": "p"}},
])
def test_native_semantic_errors_before_stream(client, changes):
    response = client.post("/generate", json={**BODY, "stream": True, **changes})
    assert response.status_code == 400 and response.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize("role", [EngineRole.PREFILL, EngineRole.DECODE])
def test_pd_requires_disaggregation(role):
    engine = StubEngine(role=role)
    with TestClient(create_app(engine, ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))) as c:
        assert c.post("/generate", json=BODY).status_code == 400
        assert c.post("/generate", json={**BODY, "disaggregation": {
            "room": 1, "prefill_endpoint": "loopback://p",
        }}).status_code == 200


def test_flush_and_unknown_abort(client, engine):
    assert client.post("/cache/flush").json() == {"freed_blocks": 0}
    missing = client.post("/requests/missing/abort")
    assert missing.status_code == 404 and missing.json()["error"]["type"] == "not_found_error"
    asyncio.run(engine.shutdown())
    for path, body in [("/generate", BODY), ("/cache/flush", None)]:
        response = client.post(path, json=body)
        assert response.status_code == 503 and response.json()["error"]["type"] == "unavailable_error"


@pytest.fixture
def live_server():
    # An inherited listening socket avoids a free-port race and exercises real disconnects.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        code = '''
import sys, uvicorn
from superinfer.engine.stub import StubEngine
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app
app = create_app(StubEngine(step_delay_s=0.02), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
uvicorn.run(app, fd=int(sys.argv[1]), log_level="error")
'''
        process = subprocess.Popen([sys.executable, "-c", code, str(listener.fileno())], pass_fds=(listener.fileno(),))
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as c:
                for _ in range(100):
                    assert process.poll() is None, "test HTTP server exited"
                    try:
                        if c.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.02)
                else:
                    pytest.fail("test HTTP server did not become ready")
                yield c
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def test_live_abort_duplicate_and_busy_flush(live_server):
    c = live_server
    with c.stream("POST", "/generate", json={**BODY, "sampling": {"max_new_tokens": 100}, "stream": True},
                  headers={"X-Request-Id": "running"}) as response:
        lines = response.iter_lines()
        assert next(lines).startswith("data: ")
        duplicate = c.post("/generate", json={**BODY, "stream": True}, headers={"X-Request-Id": "running"})
        assert duplicate.status_code == 400
        assert c.post("/cache/flush").status_code == 503
        assert c.post("/requests/running/abort").json() == {"request_id": "running", "aborted": True}
        chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
        assert chunks[-1]["finish_reason"] == "abort"
        assert chunks[-1]["usage"]["prompt_tokens"] == 2
    assert c.post("/requests/running/abort").status_code == 404


def test_live_disconnect_releases_request(live_server):
    c = live_server
    with c.stream("POST", "/generate", json={**BODY, "sampling": {"max_new_tokens": 100}, "stream": True},
                  headers={"X-Request-Id": "disconnect"}) as response:
        assert next(response.iter_lines()).startswith("data: ")
    for _ in range(100):
        if c.get("/server_info").json()["load"]["num_running"] == 0:
            break
        time.sleep(0.01)
    else:
        pytest.fail("disconnected request is still running")
    assert c.post("/requests/disconnect/abort").status_code == 404
    assert c.post("/cache/flush").status_code == 200


def test_native_engine_failure_before_headers_is_500_and_closes():
    class FailedEngine(StubEngine):
        closed = False

        async def generate(self, request):
            try:
                raise OSError("worker socket closed")
                yield
            finally:
                self.closed = True

    engine = FailedEngine()
    with TestClient(create_app(engine, ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))) as c:
        response = c.post("/generate", json={**BODY, "stream": True})
        assert response.status_code == 500 and response.json()["error"]["type"] == "server_error"
        assert engine.closed and c.post("/cache/flush").status_code == 200

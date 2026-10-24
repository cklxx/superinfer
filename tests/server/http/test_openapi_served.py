"""The served contract equals docs/openapi.yaml: routes, status codes, media types, and live bodies."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from superinfer.engine.stub import StubEngine
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app

MODEL = "stub-model"

ROOT = Path(__file__).parents[3]
SPEC = yaml.safe_load((ROOT / "docs" / "openapi.yaml").read_text())
OPERATIONS = [(method, path) for path, ops in SPEC["paths"].items() for method in ops]
GENERATING = ["/v1/chat/completions", "/v1/completions", "/generate"]


def validate(name: str, body) -> None:
    """Validate against a YAML component schema; refs resolve inside the YAML document."""
    Draft202012Validator({"$ref": f"#/components/schemas/{name}", "components": SPEC["components"]}).validate(body)


def schema_of(path: str, method: str, status: str, media: str = "application/json") -> str:
    response = SPEC["paths"][path][method]["responses"][status]
    if "$ref" in response:
        response = SPEC["components"]["responses"][response["$ref"].rsplit("/", 1)[1]]
    return response["content"][media]["schema"]["$ref"].rsplit("/", 1)[1]


def app(engine=None):
    return create_app(engine or StubEngine(model_id=MODEL), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))


@pytest.fixture
def client():
    with TestClient(app()) as c:
        yield c


@pytest.fixture(scope="module")
def served() -> dict:
    with TestClient(app()) as c:
        return c.get("/openapi.json").json()


def _content(responses: dict, components: dict) -> dict:
    """status -> {media type -> referenced component schema name}."""
    out = {}
    for status, response in responses.items():
        if "$ref" in response:
            response = components["responses"][response["$ref"].rsplit("/", 1)[1]]
        out[status] = {media: body["schema"].get("$ref", "").rsplit("/", 1)[-1]
                       for media, body in response.get("content", {}).items()}
    return out


def test_served_operations_equal_yaml(served):
    assert {(m, p) for p, ops in served["paths"].items() for m in ops} == set(OPERATIONS)
    assert len(OPERATIONS) == 8


@pytest.mark.parametrize("method,path", OPERATIONS)
def test_served_status_codes_equal_yaml(served, method, path):
    assert set(served["paths"][path][method]["responses"]) == set(SPEC["paths"][path][method]["responses"])


@pytest.mark.parametrize("method,path", OPERATIONS)
def test_served_media_types_and_schemas_equal_yaml(served, method, path):
    assert (_content(served["paths"][path][method]["responses"], served["components"])
            == _content(SPEC["paths"][path][method]["responses"], SPEC["components"]))


@pytest.mark.parametrize("path", GENERATING)
def test_generating_200_has_json_schema_and_sse(served, path):
    content = served["paths"][path]["post"]["responses"]["200"]["content"]
    assert content["application/json"]["schema"] and content["text/event-stream"]["schema"]
    for media in content.values():
        name = media["schema"]["$ref"].rsplit("/", 1)[1]
        assert served["components"]["schemas"][name]["properties"]
    assert "HTTPValidationError" not in served["components"]["schemas"]


def sse(response: httpx.Response) -> list:
    assert response.headers["content-type"].startswith("text/event-stream")
    rows = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert rows.pop() == "[DONE]"
    return [json.loads(row) for row in rows]


CHAT = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 3}
COMPLETION = {"model": MODEL, "prompt": "hi", "max_tokens": 3, "logprobs": 1}
GENERATE = {"input_ids": [7, 8], "sampling": {"max_new_tokens": 3, "return_logprobs": True, "top_logprobs": 1}}
CASES = [
    ("GET", "/health", None, 200),
    ("GET", "/server_info", None, 200),
    ("GET", "/v1/models", None, 200),
    ("POST", "/v1/chat/completions", CHAT, 200),
    ("POST", "/v1/chat/completions", {**CHAT, "logprobs": True, "top_logprobs": 1}, 200),
    ("POST", "/v1/completions", COMPLETION, 200),
    ("POST", "/generate", GENERATE, 200),
    ("POST", "/v1/chat/completions", {**CHAT, "n": 2}, 400),
    ("POST", "/v1/completions", {**COMPLETION, "model": "unknown"}, 400),
    ("POST", "/generate", {"input_ids": [], "sampling": {"max_new_tokens": 1}}, 400),
    ("POST", "/requests/missing/abort", None, 404),
    ("POST", "/cache/flush", None, 200),
]


@pytest.mark.parametrize("method,path,body,status", CASES)
def test_live_json_bodies_validate_against_yaml(client, method, path, body, status):
    response = client.request(method, path, json=body)
    assert response.status_code == status
    template = "/requests/{request_id}/abort" if path.startswith("/requests/") else path
    validate(schema_of(template, method.lower(), str(status)), response.json())


@pytest.mark.parametrize("path,body", [
    ("/v1/chat/completions", {**CHAT, "stream_options": {"include_usage": True}}),
    ("/v1/chat/completions", {**CHAT, "logprobs": True, "top_logprobs": 1}),
    ("/v1/completions", {**COMPLETION, "stream_options": {"include_usage": True}}),
    ("/generate", GENERATE),
])
def test_live_sse_chunks_validate_against_yaml(client, path, body):
    response = client.post(path, json={**body, "stream": True})
    assert response.status_code == 200
    chunks = sse(response)
    assert chunks
    for chunk in chunks:
        validate(schema_of(path, "post", "200", "text/event-stream"), chunk)


def test_server_info_declares_disagg(client):
    body = client.get("/server_info").json()
    validate("ServerInfo", body)
    assert body["disagg"] is False and "host loopback" in body["disagg_reason"]


def test_unavailable_bodies_validate_against_yaml():
    # No lifespan: the engine never starts, so health and generation are 503.
    c = TestClient(app())
    health = c.get("/health")
    assert health.status_code == 503
    validate("HealthResponse", health.json())
    for path, body in [("/generate", GENERATE), ("/cache/flush", None)]:
        response = c.post(path, json=body)
        assert response.status_code == 503
        validate(schema_of(path, "post", "503"), response.json())


def test_engine_failure_body_validates_against_yaml():
    class FailedEngine(StubEngine):
        async def generate(self, request):
            raise OSError("worker socket closed")
            yield

    with TestClient(app(FailedEngine())) as c:
        response = c.post("/generate", json=GENERATE)
    assert response.status_code == 500
    validate(schema_of("/generate", "post", "500"), response.json())


def test_live_abort_body_validates_against_yaml():
    async def run():
        started = asyncio.Event()

        class SignalledStub(StubEngine):
            async def generate(self, request):
                started.set()
                async for delta in super().generate(request):
                    yield delta

        served = app(SignalledStub(model_id=MODEL, step_delay_s=0.01))
        async with served.router.lifespan_context(served):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=served), base_url="http://i") as c:
                pending = asyncio.create_task(c.post("/generate", headers={"X-Request-Id": "live"}, json={
                    "input_ids": [7], "sampling": {"max_new_tokens": 50}, "stream": True}))
                await asyncio.wait_for(started.wait(), 2)
                aborted = await c.post("/requests/live/abort")
                return aborted, await asyncio.wait_for(pending, 2)

    aborted, stream = asyncio.run(run())
    assert aborted.status_code == 200
    validate("AbortResponse", aborted.json())
    chunks = sse(stream)
    for chunk in chunks:
        validate("GenerateChunk", chunk)
    assert chunks[-1]["finish_reason"] == "abort"


@pytest.mark.parametrize("script", ["validate_openapi.py", "blackbox.py"])
def test_contract_scripts_exit_zero(script):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], capture_output=True, text=True,
                            timeout=60, cwd=ROOT)
    assert result.returncode == 0, result.stdout + result.stderr


def test_blackbox_url_mode_checks_a_running_server_with_a_short_context(tmp_path):
    """The H200 session runs the same checks against the real engine; its context is far below 500k tokens."""
    log = tmp_path / "server.log"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "superinfer.server", "--engine", "stub", "--port", str(port),
                               "--max-model-len", "4096"], cwd=ROOT,
                              stdout=log.open("w"), stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if httpx.get(url + "/health", trust_env=False).status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.05)
        result = subprocess.run([sys.executable, str(ROOT / "scripts/blackbox.py"), "--url", url],
                                capture_output=True, text=True, timeout=60, cwd=ROOT)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.splitlines()[-1] == "blackbox: 14 passed, 0 failed"
        assert server.poll() is None  # --url never stops the server it checks
        assert '"POST /requests/blackbox-live/abort HTTP/1.1" 200' in log.read_text()  # this server got the traffic
    finally:
        server.terminate()
        server.wait(timeout=10)

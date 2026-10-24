"""Request lifecycle evidence through real HTTP serialization and Engine seams."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from superinfer.balance.policy import LeastLoadedInstancePolicy
from superinfer.engine.stub import StubEngine
from superinfer.engine.types import FinishReason, TokenDelta
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.observability import LOGGER, RecordFormatter
from superinfer.router.engine import BackendPools, RouterEngine
from superinfer.server.app import create_app


def app_for(engine):
    return create_app(engine, ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))


@pytest.fixture
def records(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER.name)

    def read(request_id=None):
        rows = [json.loads(RecordFormatter("json").format(record))
                for record in caplog.records if record.name == LOGGER.name]
        return [row for row in rows if row["request_id"] == request_id] if request_id is not None else rows
    return read


def terminal(records, rid):
    rows = [row for row in records(rid) if row["event"] == "terminal"]
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize("path,body", [
    ("/generate", {"input_ids": [7, 8], "sampling": {"max_new_tokens": 4}}),
    ("/v1/completions", {"model": "stub", "prompt": "secret-prompt", "max_tokens": 4}),
    ("/v1/chat/completions", {"model": "stub", "messages": [{"role": "user", "content": "secret-prompt"}],
                              "max_completion_tokens": 4, "reasoning_effort": "none"}),
])
@pytest.mark.parametrize("stream", [False, True])
def test_completed_request_json_schema(records, path, body, stream):
    rid = "schema-request"
    with TestClient(app_for(StubEngine())) as client:
        response = client.post(path, headers={"X-Request-Id": rid}, json={**body, "stream": stream})
    assert response.status_code == 200
    assert response.headers["X-Request-Id"] == rid
    row = terminal(records, rid)
    assert set(row) == {
        "time", "event", "request_id", "instance_id", "engine", "role", "model_id", "room",
        "queue_ms", "prefill_ms", "handoff_ms", "decode_ms", "ttft_ms", "total_ms",
        "prompt_tokens", "completion_tokens", "cached_tokens", "batch_size_max",
        "finish_reason", "error_code", "fate",
    }
    assert datetime.fromisoformat(row["time"].replace("Z", "+00:00")).utcoffset().total_seconds() == 0
    assert row["instance_id"].endswith(":frontend")
    assert row["engine"] == "stub" and row["role"] == "unified"
    assert row["prompt_tokens"] > 0 and row["completion_tokens"] == 4
    assert row["cached_tokens"] == 0 and row["handoff_ms"] == 0.0
    assert row["room"] is None
    assert 0 <= row["queue_ms"] <= row["ttft_ms"] and 0 <= row["prefill_ms"] <= row["ttft_ms"]
    assert row["batch_size_max"] == 1
    assert 0 <= row["decode_ms"] <= row["total_ms"]
    assert 0 <= row["ttft_ms"] <= row["total_ms"]
    assert row["finish_reason"] == "length" and row["fate"] == "completed" and row["error_code"] is None
    assert [r["event"] for r in records(rid)] == ["accepted", "terminal"]
    assert "secret-prompt" not in json.dumps(records())
    health = [r["health"] for r in records() if r["event"] == "health"]
    assert [r["status"] for r in health] == ["ready", "draining"]
    assert set(health[0]) == {"status", "detail", "num_running", "num_waiting", "kv_blocks_used", "kv_blocks_total"}


@asynccontextmanager
async def router_http():
    """Use InstanceClient itself, with ASGI replacing only the network transport."""
    backend_app = app_for(StubEngine())
    policy = LeastLoadedInstancePolicy()
    router = RouterEngine(BackendPools(unified=("http://backend",)), policy, policy, 10)
    backend_client = router._clients["http://backend"]
    await backend_client._client.aclose()
    backend_client._client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://backend/", trust_env=False)
    router_app = app_for(router)
    async with backend_app.router.lifespan_context(backend_app), router_app.router.lifespan_context(router_app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=router_app), base_url="http://router") as client:
            yield client


@pytest.mark.parametrize("tokens", [1, 50])
def test_stream_record_count_is_constant(records, tokens):
    async def run():
        async with router_http() as client:
            return await client.post("/generate", headers={"X-Request-Id": "bounded"}, json={
                "input_ids": [7, 8], "sampling": {"max_new_tokens": tokens}, "stream": True,
            })
    response = asyncio.run(run())
    assert response.status_code == 200
    rows = records("bounded")
    # Two HTTP admissions, two HTTP perf/terminal records, one router stage summary.
    assert len(rows) == 5
    assert sorted(r["event"] for r in rows) == ["accepted", "accepted", "stage", "terminal", "terminal"]
    assert all(r["completion_tokens"] == tokens for r in rows if r["event"] != "accepted")
    chunks = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    assert sum(len(chunk["token_ids"]) for chunk in chunks) == tokens


def test_correlation_id_crosses_router_hop_and_concurrent_requests(records):
    async def run():
        async with router_http() as client:
            return await asyncio.gather(*(
                client.post("/generate", json={"input_ids": [7], "sampling": {"max_new_tokens": n}})
                for n in (2, 5)))
    responses = asyncio.run(run())
    assert all(response.status_code == 200 for response in responses)
    ids = [response.headers["X-Request-Id"] for response in responses]
    assert len(set(ids)) == 2
    for rid, expected in zip(ids, (2, 5), strict=True):
        rows = records(rid)
        assert len(rows) == 5
        terminals = [row for row in rows if row["event"] == "terminal"]
        assert {row["engine"] for row in terminals} == {"router", "stub"}
        assert len({row["instance_id"] for row in terminals}) == 2
        assert all(row["completion_tokens"] == expected for row in terminals)
        stage = next(row for row in rows if row["event"] == "stage")
        assert stage["engine"] == "router" and stage["fate"] == "completed"


def test_live_stage_telemetry_is_measured(records):
    """Two overlapping live requests: every filled stage field is non-null and consistent."""
    async def run():
        app = app_for(StubEngine(step_delay_s=0.005))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://instance") as client:
                return await asyncio.gather(*(client.post("/generate", headers={"X-Request-Id": rid}, json={
                    "input_ids": [7, 8], "sampling": {"max_new_tokens": 20}, "stream": True,
                }) for rid in ("live-a", "live-b")))
    assert all(response.status_code == 200 for response in asyncio.run(run()))
    for rid in ("live-a", "live-b"):
        row = terminal(records, rid)
        assert row["fate"] == "completed" and row["completion_tokens"] == 20
        assert row["queue_ms"] >= 0 and row["prefill_ms"] > 0
        assert row["queue_ms"] + row["prefill_ms"] <= row["ttft_ms"] + 1e-6
        assert row["batch_size_max"] == 2  # both requests ran on the engine at once


def test_router_stage_queue_starts_at_frontend_arrival(records):
    async def run():
        async with router_http() as client:
            return await client.post("/generate", headers={"X-Request-Id": "routed"}, json={
                "input_ids": [7, 8], "sampling": {"max_new_tokens": 3}})
    assert asyncio.run(run()).status_code == 200
    stage = next(row for row in records("routed") if row["event"] == "stage")
    assert stage["engine"] == "router"
    assert stage["queue_ms"] > 0 and stage["prefill_ms"] > 0
    assert stage["batch_size_max"] == 0  # the router's load() is its last backend poll, none ran yet


def test_decode_role_has_no_prefill_time():
    from superinfer.engine.types import EngineRequest, EngineRole, SamplingSpec
    from superinfer.observability import RequestObservation

    for role, has_prefill in ((EngineRole.DECODE, False), (EngineRole.PREFILL, True)):
        observation = RequestObservation("r", StubEngine(role=role).info, "owner")
        observation.bind(EngineRequest("r", (1,), SamplingSpec(max_new_tokens=1)))
        observation.observe(TokenDelta("r", (1,), finish_reason=FinishReason.LENGTH, prompt_tokens=1))
        row = observation.fields()
        assert (row["prefill_ms"] is not None) is has_prefill
        assert row["queue_ms"] >= 0 and row["batch_size_max"] is None and row["handoff_ms"] is None


def test_aborted_request_logs_terminal_error_code(records):
    async def run():
        started = asyncio.Event()

        class SignalledStub(StubEngine):
            async def generate(self, request):
                started.set()
                async for delta in super().generate(request):
                    yield delta

        app = app_for(SignalledStub(step_delay_s=0.01))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://instance") as client:
                pending = asyncio.create_task(client.post("/generate", headers={"X-Request-Id": "abort-me"}, json={
                    "input_ids": [7], "sampling": {"max_new_tokens": 50}, "stream": True,
                }))
                await asyncio.wait_for(started.wait(), 2)
                aborted = await client.post("/requests/abort-me/abort")
                response = await asyncio.wait_for(pending, 2)
                assert aborted.json()["aborted"] is True and response.status_code == 200
    asyncio.run(run())
    row = terminal(records, "abort-me")
    assert row["fate"] == "aborted" and row["error_code"] == row["finish_reason"] == "abort"
    assert row["completion_tokens"] < 50


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("late", [False, True])
def test_engine_failure_keeps_partial_counts_and_no_text(records, stream, late):
    class FailedStub(StubEngine):
        async def generate(self, request):
            if late:
                yield TokenDelta(request.request_id, (65,), prompt_tokens=2, cached_tokens=1)
            raise OSError("secret-prompt/completion: worker socket closed")

    with TestClient(app_for(FailedStub())) as client:
        response = client.post("/v1/completions", headers={"X-Request-Id": "failure"}, json={
            "model": "stub", "prompt": "ab", "max_tokens": 50, "stream": stream,
        })
    assert response.status_code == (200 if stream and late else 500)
    row = terminal(records, "failure")
    assert row["error_code"] == "transport_error" and row["fate"] == "failed"
    assert row["completion_tokens"] == int(late)
    assert row["cached_tokens"] == (1 if late else None)
    assert "secret-prompt/completion" not in json.dumps(records())


def test_rejection_has_one_terminal_record(records, client):
    response = client.post("/generate", headers={"X-Request-Id": "rejected"}, json={"prompt": "secret-prompt"})
    assert response.status_code == 400
    row = terminal(records, "rejected")
    assert row["error_code"] == "invalid_request_error" and row["fate"] == "rejected"
    assert row["ttft_ms"] is row["decode_ms"] is row["cached_tokens"] is None
    assert [r["event"] for r in records("rejected")] == ["accepted", "terminal"]


def test_native_counts_before_stop_token_filtering(records):
    class BatchedStub(StubEngine):
        async def generate(self, request):
            yield TokenDelta(request.request_id, (7, 8, 9), prompt_tokens=10, cached_tokens=4)
            raise AssertionError("stop filtering did not close the engine iterator")

    with TestClient(app_for(BatchedStub())) as client:
        response = client.post("/generate", headers={"X-Request-Id": "stop"}, json={
            "input_ids": [1], "sampling": {"max_new_tokens": 5, "stop_token_ids": [8]},
        })
    assert response.json()["output_ids"] == [7, 8]
    row = terminal(records, "stop")
    assert row["completion_tokens"] == 3 and row["prompt_tokens"] == 10 and row["cached_tokens"] == 4
    assert row["finish_reason"] == "stop" and row["fate"] == "completed"


@pytest.mark.parametrize("stream", [False, True])
def test_text_preserves_server_finish_reason(records, stream):
    with TestClient(app_for(StubEngine())) as client:
        response = client.post("/v1/completions", headers={"X-Request-Id": "text-stop"}, json={
            "model": "stub", "prompt": "abc", "max_tokens": 50, "stop": "bc", "stream": stream,
        })
    assert response.status_code == 200
    row = terminal(records, "text-stop")
    assert row["finish_reason"] == "stop_string" and row["fate"] == "completed"
    assert row["completion_tokens"] == 3


@pytest.mark.parametrize("rid,code", [("failure", "worker_error"), ("crash", "worker_exit")])
def test_adapter_worker_failure_is_correlated(records, monkeypatch, rid, code):
    from superinfer.engine import deepinfer_adapter as adapter
    from superinfer.engine.types import EngineRole, ParallelLayout
    from tests.server.adapter.fakes import Policy, fake_worker

    monkeypatch.setattr(adapter, "run_engine_worker", fake_worker)
    config = adapter.DeepInferEngineConfig(
        model_path="/fake", served_model_name="fake", model_family="deepseek_v4_1",
        role=EngineRole.UNIFIED, parallel=ParallelLayout(), max_model_len=64, ipc_dir="/tmp",
    )
    with TestClient(app_for(adapter.DeepInferEngine(config, Policy(), None))) as client:
        response = client.post("/generate", headers={"X-Request-Id": rid}, json={
            "input_ids": [7], "sampling": {"max_new_tokens": 50},
        })
    assert response.status_code == 500
    row = terminal(records, rid)
    assert row["error_code"] == code and row["fate"] == "failed"
    stages = [r for r in records(rid) if r["event"] == "stage"]
    assert len(stages) == 1 and stages[0]["error_code"] == code


def test_disconnect_closes_stream_and_logs_once(records):
    # A real ASGI disconnect after the first network body, without TestClient's buffering.
    async def run():
        engine = StubEngine(step_delay_s=0.01)
        app = app_for(engine)
        disconnected = asyncio.Event()
        body = json.dumps({"input_ids": [7], "sampling": {"max_new_tokens": 50}, "stream": True}).encode()
        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": body}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                disconnected.set()

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                 "http_version": "1.1", "scheme": "http", "method": "POST", "path": "/generate",
                 "raw_path": b"/generate", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"), (b"x-request-id", b"disconnect")],
                 "server": ("test", 80), "client": ("test", 1)}
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app(scope, receive, send), 2)
            assert engine.load().num_running == 0
    asyncio.run(run())
    row = terminal(records, "disconnect")
    assert row["fate"] == "aborted" and row["error_code"] == "client_abort"
    assert 0 < row["completion_tokens"] < 50

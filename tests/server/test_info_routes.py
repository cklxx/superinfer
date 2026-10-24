from __future__ import annotations

from fastapi.testclient import TestClient

from superinfer.engine.stub import StubEngine
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app

from .conftest import MODEL


def test_health_ready(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "detail": ""}


def test_health_not_ready_is_503():
    # No lifespan -> engine.start() never ran -> STARTING.
    app = create_app(StubEngine(), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
    r = TestClient(app).get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "starting"


def test_request_id_is_echoed(client):
    assert client.get("/health", headers={"X-Request-Id": "abc"}).headers["X-Request-Id"] == "abc"
    assert len(client.get("/health").headers["X-Request-Id"]) == 32


def test_server_info(client):
    body = client.get("/server_info").json()
    assert body["engine"] == "stub"
    assert body["role"] == "unified"
    assert body["model_id"] == MODEL
    assert body["model_family"] == "deepseek_v4_1"
    assert body["max_model_len"] == 64
    assert body["parallel"] == {"data_parallel_size": 1, "expert_parallel_size": 1, "context_parallel_size": 1, "num_nodes": 1}
    assert body["kv_transfer_endpoint"] is None
    assert body["load"]["num_running"] == 0


def test_models(client):
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == [MODEL]
    assert body["data"][0]["max_model_len"] == 64

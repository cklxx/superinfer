"""Round-1 contract for unfilled routes: valid input reaches the handler and answers 501 tagged with
the owning group; invalid input is rejected with 400 before any handler runs."""

from __future__ import annotations

import pytest

from .conftest import MODEL

VALID = {
    "/v1/chat/completions": {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]},
    "/v1/completions": {"model": MODEL, "prompt": "hi"},
    "/generate": {"input_ids": [1, 2, 3], "sampling": {"max_new_tokens": 4}},
    "/requests/r1/abort": None,
    "/cache/flush": None,
}


@pytest.mark.parametrize("path", sorted(VALID))
def test_unfilled_route_is_501_with_group(client, path):
    r = client.post(path, json=VALID[path])
    assert r.status_code == 501, r.text
    assert r.json()["error"]["type"] == "not_implemented_error"
    assert r.json()["error"]["code"] == "group A"


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions", "/generate"])
def test_unknown_field_is_400(client, path):
    r = client.post(path, json={**VALID[path], "frequency_penalty": 0.5})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert "frequency_penalty" in r.json()["error"]["message"]


@pytest.mark.parametrize(
    "path,body",
    [
        ("/v1/chat/completions", {"model": MODEL, "messages": []}),
        ("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "robot", "content": "x"}]}),
        ("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "x"}], "top_k": -2}),
        ("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "x"}], "max_tokens": 5}),
        ("/v1/completions", {"model": MODEL, "prompt": ["a", "b"]}),
        ("/v1/completions", {"model": MODEL, "prompt": "x", "logprobs": 6}),
        ("/generate", {"input_ids": [], "sampling": {"max_new_tokens": 1}}),
        ("/generate", {"input_ids": [1], "sampling": {}}),
        ("/generate", {"input_ids": [1], "sampling": {"max_new_tokens": 1, "structured_output": {"kind": "xml", "schema": ""}}}),
    ],
)
def test_invalid_body_is_400(client, path, body):
    r = client.post(path, json=body)
    assert r.status_code == 400, r.text


REJECTED_CHAT_FIELDS = {  # docs/api.md "Rejected fields"
    "n": 2,
    "logit_bias": {"1": 1.0},
    "frequency_penalty": 0.1,
    "presence_penalty": 0.1,
    "user": "u",
    "functions": [],
    "function_call": "auto",
    "max_tokens": 8,
    "service_tier": "auto",
    "store": False,
    "metadata": {},
    "modalities": ["text"],
    "audio": {},
    "prediction": {},
}


@pytest.mark.parametrize("field", sorted(REJECTED_CHAT_FIELDS))
def test_rejected_chat_fields(client, field):
    body = {**VALID["/v1/chat/completions"], field: REJECTED_CHAT_FIELDS[field]}
    assert client.post("/v1/chat/completions", json=body).status_code == 400

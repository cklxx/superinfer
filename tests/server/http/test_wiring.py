"""Server/engine boundaries: startup errors, worker failure, client disconnect."""

import json
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from superinfer.engine.stub import StubEngine
from superinfer.engine.types import TokenDelta
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app
from superinfer.server.args import ServerArgs, parse_args
from superinfer.server.launch import build_runtime


def test_server_refuses_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint directory"):
        build_runtime(ServerArgs(engine="deepinfer", model=str(tmp_path / "missing")))


def test_server_refuses_invalid_config_and_logs_explicit_settings(tmp_path) -> None:
    (tmp_path / "config.json").write_text("{not json")
    with pytest.raises(json.JSONDecodeError):
        build_runtime(ServerArgs(engine="deepinfer", model=str(tmp_path)))
    for flag, value in (
        ("--worker-start-timeout-s", "nan"),
        ("--pd-room-timeout-s", "0"),
        ("--pd-lease-s", "-1"),
        ("--pd-cleanup-timeout-s", "inf"),
        ("--mpk-max-batch-size", "0"),
        ("--draft-tokens", "-1"),
        ("--log-level", "invalid"),
        ("--log-format", "invalid"),
    ):
        with pytest.raises(SystemExit) as rejected:
            parse_args([flag, value])
        assert rejected.value.code == 2, (flag, value)

    # Embedded callers bypass argparse, but malformed settings must still be
    # refused at runtime construction before any engine starts.
    for field, value in (
        ("mpk_max_batch_size", 1.5),
        ("worker_start_timeout_s", float("nan")),
        ("pd_room_timeout_s", None),
    ):
        with pytest.raises(ValueError, match=field.replace("_", "-")):
            build_runtime(ServerArgs(**{field: value}))

    # The CLI's settings cross the logging boundary unchanged, with no process
    # environment handoff. Isolate logger sinks from the HTTP tests' caplog sinks.
    logged = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import logging
from superinfer.observability import configure_logging, emit
from superinfer.server.args import parse_args
settings = parse_args(["--log-level", "warning", "--log-format", "json"]).log_settings
configure_logging(settings)
emit("hidden")
emit("visible", level=logging.WARNING, detail="configured explicitly")
""",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    records = [json.loads(line) for line in logged.stderr.splitlines()]
    assert [(row["event"], row["detail"]) for row in records] == [("visible", "configured explicitly")]


def test_engine_failure_becomes_http_error():
    # Substitute one engine; the tokenizer, manager and HTTP serialization are real.
    class FailedEngine(StubEngine):
        async def generate(self, request):
            if request.input_ids == (0,):
                raise NotImplementedError("unsupported-test-capability")
            if request.speculation is not None:
                raise ValueError("draft length is process-wide")
            if request.request_id.startswith("empty-"):
                return
            if request.request_id.startswith(("after-first-", "unterminated-")):
                yield TokenDelta(request.request_id, (104,), prompt_tokens=len(request.input_ids))
            if request.request_id.startswith("unterminated-"):
                return
            raise OSError("worker disconnected")

    app = create_app(FailedEngine(), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
    with TestClient(app) as client:
        response = client.post("/generate", json={"input_ids": [1], "sampling": {"max_new_tokens": 2}, "stream": True},
                               headers={"X-Request-Id": "worker-failure"})
        assert response.status_code == 500
        assert response.json()["error"]["type"] == "server_error"
        assert response.headers["X-Request-Id"] == "worker-failure"
        assert client.post("/requests/worker-failure/abort").status_code == 404
        assert client.post("/cache/flush").status_code == 200
        unsupported = client.post("/generate", json={"input_ids": [0], "sampling": {"max_new_tokens": 2}})
        assert unsupported.status_code == 501
        assert unsupported.json()["error"]["type"] == "not_implemented_error"
        assert unsupported.json()["error"]["code"] == "unsupported-test-capability"
        rejected = client.post("/generate", json={"input_ids": [1], "sampling": {"max_new_tokens": 2},
                                                  "stream": True, "speculation": {"draft_tokens": 3}},
                               headers={"X-Request-Id": "draft-rejected"})
        assert rejected.status_code == 400
        assert rejected.json()["error"]["type"] == "invalid_request_error"
        assert "process-wide" in rejected.json()["error"]["message"]
        assert client.post("/requests/draft-rejected/abort").status_code == 404
        assert client.post("/cache/flush").status_code == 200

        for path, body in (
            ("/v1/completions", {"prompt": "hi", "max_tokens": 4}),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                      "max_completion_tokens": 4, "reasoning_effort": "none"}),
        ):
            for phase, streaming_modes in (
                ("before-first", (False, True)), ("after-first", (False, True)),
                ("empty", (False,)), ("unterminated", (False,)),
            ):
                for streaming in streaming_modes:
                    request_id = f"{phase}-{path.split('/')[-2]}-{streaming}"
                    response = client.post(path, json={"model": "stub", "stream": streaming, **body},
                                           headers={"X-Request-Id": request_id})
                    assert response.headers["X-Request-Id"] == request_id
                    if not streaming or phase == "before-first":
                        assert response.status_code == 500
                        assert response.json()["error"]["type"] == "server_error"
                    else:
                        # After a text chunk crosses the wire, failure is a
                        # terminal SSE event under the already-sent HTTP 200.
                        assert response.status_code == 200
                        assert response.headers["content-type"].startswith("text/event-stream")
                        rows = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
                        assert rows.pop() == "[DONE]"
                        chunks = [json.loads(row) for row in rows]
                        choices = [choice for chunk in chunks for choice in chunk["choices"]]
                        assert "".join(choice.get("text", choice.get("delta", {}).get("content", ""))
                                       for choice in choices) == "h"
                        assert choices[-1]["finish_reason"] == "error"
                    assert client.post(f"/requests/{request_id}/abort").status_code == 404
                    assert client.post("/cache/flush").status_code == 200


def test_disconnecting_client_releases_request(live_server):
    # At the fixture's 20 ms/token, normal completion takes about 20 seconds,
    # well beyond the cleanup deadline; it cannot masquerade as cancellation.
    with live_server.stream("POST", "/generate", json={"input_ids": [1], "sampling": {"max_new_tokens": 1000},
                            "stream": True}, headers={"X-Request-Id": "disconnect"}) as response:
        assert response.status_code == 200
        assert next(response.iter_lines()).startswith("data: ")
    deadline = time.monotonic() + 3
    while live_server.get("/server_info").json()["load"]["num_running"]:
        assert time.monotonic() < deadline, "disconnected request was not released"
        time.sleep(0.01)
    assert live_server.post("/requests/disconnect/abort").status_code == 404
    assert live_server.post("/cache/flush").status_code == 200

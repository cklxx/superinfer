#!/usr/bin/env python3
"""Black-box contract check: a real `python -m superinfer.server --engine stub` over real HTTP.

Calls all eight routes (JSON and SSE for the three generating routes, a 400, abort of an unknown
id and of a live request, busy and idle cache flush) and validates every body against the
docs/openapi.yaml component schemas. Prints `PASS <route> <case>` / `FAIL <route> <case>: <why>`
per check, then `blackbox: <n> passed, <m> failed`. Exits 0 only if nothing failed. The server is
always killed.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import yaml
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
SPEC = yaml.safe_load((ROOT / "docs" / "openapi.yaml").read_text())
STARTUP_S = 15.0
RESULTS: list[bool] = []


def validate(name: str, body) -> None:
    validator = Draft202012Validator({"$ref": f"#/components/schemas/{name}", "components": SPEC["components"]})
    error = next(iter(validator.iter_errors(body)), None)
    if error is not None:
        path = "/".join(str(p) for p in error.absolute_path)
        raise AssertionError(f"{name} at /{path}: {error.message}")


def check(route: str, case: str, fn) -> None:
    try:
        fn()
    except Exception as exc:  # every failure is reported, never raised
        RESULTS.append(False)
        print(f"FAIL {route} {case}: {type(exc).__name__}: {exc}", flush=True)
    else:
        RESULTS.append(True)
        print(f"PASS {route} {case}", flush=True)


def expect(response: httpx.Response, status: int, schema: str):
    if response.status_code != status:
        raise AssertionError(f"status {response.status_code} != {status}: {response.text[:200]}")
    if not response.headers.get("x-request-id"):
        raise AssertionError("missing X-Request-Id")
    body = response.json()
    validate(schema, body)
    return body


def events(lines) -> list:
    """Parse `data:` events until `[DONE]`; anything after it or a missing `[DONE]` fails."""
    chunks = []
    for line in lines:
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            return chunks
        chunks.append(json.loads(payload))
    raise AssertionError("stream ended without [DONE]")


def sse(client: httpx.Client, path: str, body: dict, schema: str) -> list:
    with client.stream("POST", path, json={**body, "stream": True}) as response:
        if response.status_code != 200:
            raise AssertionError(f"status {response.status_code}")
        if not response.headers["content-type"].startswith("text/event-stream"):
            raise AssertionError(f"content-type {response.headers['content-type']!r}")
        chunks = events(response.iter_lines())
    if not chunks:
        raise AssertionError("no chunks")
    for chunk in chunks:
        validate(schema, chunk)
    return chunks


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(client: httpx.Client, server: subprocess.Popen) -> None:
    deadline = time.monotonic() + STARTUP_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with {server.returncode}")
        try:
            if client.get("/health").status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.05)
    raise RuntimeError(f"server not ready after {STARTUP_S:.0f} s")


def run_checks(c: httpx.Client) -> None:
    check("GET /health", "ready", lambda: expect(c.get("/health"), 200, "HealthResponse"))
    check("GET /server_info", "json", lambda: expect(c.get("/server_info"), 200, "ServerInfo"))
    models = {}
    check("GET /v1/models", "json", lambda: models.update(expect(c.get("/v1/models"), 200, "ModelList")))
    model = models["data"][0]["id"] if models else "stub"

    chat = {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 3}
    completion = {"model": model, "prompt": "hi", "max_tokens": 3, "logprobs": 1}
    native = {"input_ids": [65, 66], "sampling": {"max_new_tokens": 3, "return_logprobs": True, "top_logprobs": 1}}
    usage = {"stream_options": {"include_usage": True}}
    for path, body, json_schema, sse_schema in [
        ("/v1/chat/completions", chat, "ChatCompletionResponse", "ChatCompletionChunk"),
        ("/v1/completions", completion, "CompletionResponse", "CompletionResponse"),
        ("/generate", native, "GenerateResponse", "GenerateChunk"),
    ]:
        check(f"POST {path}", "json", lambda: expect(c.post(path, json=body), 200, json_schema))
        stream_body = body if path == "/generate" else {**body, **usage}
        check(f"POST {path}", "sse", lambda: sse(c, path, stream_body, sse_schema))
    check("POST /v1/chat/completions", "400 unknown field",
          lambda: expect(c.post("/v1/chat/completions", json={**chat, "n": 2}), 400, "ErrorResponse"))
    check("POST /generate", "400 malformed json", lambda: expect(
        c.post("/generate", content=b"{", headers={"content-type": "application/json"}), 400, "ErrorResponse"))
    check("POST /requests/{request_id}/abort", "404 unknown id",
          lambda: expect(c.post("/requests/blackbox-missing/abort"), 404, "ErrorResponse"))
    check("POST /requests/{request_id}/abort", "200 live request", lambda: live_abort(c))
    check("POST /cache/flush", "200 idle", lambda: expect(c.post("/cache/flush"), 200, "FlushCacheResponse"))


def live_abort(c: httpx.Client) -> None:
    rid = "blackbox-live"
    # Long enough to still be running when aborted; bounded by the server's own context limit.
    max_len = c.get("/server_info").json()["max_model_len"]
    body = {"input_ids": [65], "sampling": {"max_new_tokens": min(500_000, max_len - 2)}, "stream": True}
    with c.stream("POST", "/generate", json=body, headers={"X-Request-Id": rid}) as response:
        if response.status_code != 200:
            raise AssertionError(f"generate status {response.status_code}")
        lines = response.iter_lines()
        first = next(line for line in lines if line.startswith("data: "))
        validate("GenerateChunk", json.loads(first[6:]))
        expect(c.post("/cache/flush"), 503, "ErrorResponse")
        aborted = expect(c.post(f"/requests/{rid}/abort"), 200, "AbortResponse")
        if aborted != {"request_id": rid, "aborted": True}:
            raise AssertionError(f"abort body {aborted}")
        chunks = events(lines)
    for chunk in chunks:
        validate("GenerateChunk", chunk)
    if not chunks or chunks[-1].get("finish_reason") != "abort":
        raise AssertionError("stream did not end with finish_reason abort")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="All 8 routes over real HTTP, validated against docs/openapi.yaml.")
    parser.add_argument("--url", help="check an already running server (e.g. the real engine on the H200 node) "
                                      "instead of starting the stub; it is never stopped")
    parser.add_argument("--timeout", type=float, default=10.0, help="per-request HTTP timeout in seconds")
    args = parser.parse_args(argv)
    if args.url:
        with httpx.Client(base_url=args.url.rstrip("/"), timeout=args.timeout, trust_env=False) as client:
            run_checks(client)
        return summary()
    port = free_port()
    env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    command = [sys.executable, "-m", "superinfer.server", "--engine", "stub", "--host", "127.0.0.1",
               "--port", str(port), "--max-model-len", "1000000", "--log-level", "warning"]
    with tempfile.TemporaryFile("w+") as log:
        server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
                try:
                    wait_ready(client, server)
                except RuntimeError as exc:
                    RESULTS.append(False)
                    print(f"FAIL GET /health startup: {exc}")
                else:
                    run_checks(client)
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        if not all(RESULTS):
            log.seek(0)
            tail = log.read()[-2000:]
            if tail:
                print("server log tail:\n" + tail, file=sys.stderr)
    return summary()


def summary() -> int:
    failed = RESULTS.count(False)
    print(f"blackbox: {len(RESULTS) - failed} passed, {failed} failed")
    return 0 if failed == 0 and RESULTS else 1


if __name__ == "__main__":
    sys.exit(main())

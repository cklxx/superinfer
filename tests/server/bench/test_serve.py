from __future__ import annotations

import io
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from superinfer.bench import serve
from superinfer.engine.stub import StubEngine
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app

ROOT = Path(__file__).resolve().parents[3]
SUMMARY = re.compile(r"^BENCH: ttft_ms=[\d.]+ p50_ms=[\d.]+ p95_ms=[\d.]+ tok_s=[\d.]+ runs=(\d+) output_tokens=(\d+)$")


def test_percentile_is_linear_interpolation():
    assert serve.percentile([5.0], 95) == 5.0
    assert serve.percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert serve.percentile([4.0, 1.0, 3.0, 2.0], 95) == pytest.approx(3.85)
    with pytest.raises(ValueError):
        serve.percentile([], 50)


def test_run_metrics_on_synthetic_timestamps():
    m = serve.run_metrics(10.0, [(10.5, 1), (10.6, 1), (10.6, 0), (10.8, 1), (11.1, 1)])
    assert m.ttft_ms == pytest.approx(500.0)
    assert m.intervals_ms == pytest.approx((100.0, 200.0, 300.0))
    assert m.p50_ms == pytest.approx(200.0)
    assert m.p95_ms == pytest.approx(290.0)  # rank 1.9 between 200 and 300
    assert m.tok_s == pytest.approx(3 / 0.6)  # (4 tokens - 1) / (11.1 - 10.5)
    assert m.output_tokens == 4


def test_run_metrics_multi_token_events_and_override():
    m = serve.run_metrics(0.0, [(0.25, 2), (0.75, 3)])
    assert (m.output_tokens, m.ttft_ms, m.intervals_ms) == (5, 250.0, pytest.approx((500.0,)))
    assert m.tok_s == pytest.approx(4 / 0.5)
    assert serve.run_metrics(0.0, [(0.25, 1), (0.75, 1)], output_tokens=7).tok_s == pytest.approx(6 / 0.5)
    single = serve.run_metrics(0.0, [(0.1, 1)])
    assert (single.p50_ms, single.p95_ms, single.tok_s) == (0.0, 0.0, 0.0)
    with pytest.raises(serve.BenchError):
        serve.run_metrics(0.0, [(0.1, 0)])
    with pytest.raises(ValueError):
        serve.run_metrics(1.0, [(0.5, 1)])


def test_prompts_are_seeded_and_never_share_a_prefix():
    a, b = serve.prompt_ids(2048, 0), serve.prompt_ids(2048, 1)
    assert a == serve.prompt_ids(2048, 0) and a[:8] != b[:8]
    assert all(1000 <= t < 30000 for t in a)


def test_request_bodies_pin_the_fixed_load():
    path, body = serve.request_body("generate", [5, 6], 256, "m")
    assert path == "/generate" and body["stream"] is True
    assert body["sampling"] == {"max_new_tokens": 256, "temperature": 0.0, "ignore_eos": True}
    path, body = serve.request_body("completions", [5, 6], 256, "m")
    assert path == "/v1/completions"
    assert (body["max_tokens"], body["temperature"], body["prompt"], body["stream_options"]) == (256, 0.0, [5, 6], {"include_usage": True})


def _client(max_model_len=4096):
    app = create_app(StubEngine(model_id="stub-model", max_model_len=max_model_len), ByteTokenizer(),
                     spec_for(ModelFamily.DEEPSEEK_V4_1))
    return TestClient(app)


def _lines(text):
    lines = text.strip().splitlines()
    return [json.loads(line) for line in lines[:-1]], lines[-1]


@pytest.mark.parametrize("route, token_range", [("generate", serve.DEFAULT_TOKEN_RANGE), ("completions", (65, 91))])
def test_bench_against_stub(tmp_path, route, token_range):
    out, sink = io.StringIO(), tmp_path / "runs.jsonl"
    args = serve.ServeArgs(url="http://testserver", route=route, input_len=64, output_len=16, runs=3, warmup=1,
                           token_range=token_range, out=sink)
    with _client() as client:
        assert serve.bench(args, client, out) == 0
    records, summary = _lines(out.getvalue())
    assert SUMMARY.match(summary).groups() == ("3", "16")
    assert [r["run"] for r in records] == [0, 1, 2] and not any(r["warmup"] for r in records)
    assert [json.loads(line) for line in sink.read_text().splitlines()] == records
    for r in records:
        assert r["output_tokens"] == 16 and len(r["intervals_ms"]) == 15 and r["request_id"]
        assert r["server_info"]["engine"] == "stub" and r["server_info"]["model_id"] == "stub-model"
        assert set(r["server_info"]["parallel"]) >= {"data_parallel_size", "expert_parallel_size"}
        assert r["finish_reason"] == "length" and r["ignore_eos"] is (route == "generate")
        assert r["git_head"] is None or re.fullmatch(r"[0-9a-f]{40}", r["git_head"])
    assert len({r["request_id"] for r in records}) == 3 and len({r["seed"] for r in records}) == 3


def test_short_output_is_an_error():
    # Stub budget = max_model_len - prompt = 4 tokens < --output-len 16.
    out = io.StringIO()
    args = serve.ServeArgs(url="http://testserver", input_len=60, output_len=16, runs=2, warmup=0)
    with _client(max_model_len=64) as client:
        assert serve.bench(args, client, out) == 1
    records, summary = _lines(out.getvalue())
    assert summary.startswith("BENCH: FAILED runs_ok=0")
    assert all("returned 4 tokens, expected 16" in r["error"] for r in records)


def test_server_error_is_an_error():
    out = io.StringIO()
    args = serve.ServeArgs(url="http://testserver", input_len=64, output_len=8, runs=1, warmup=0)
    with _client(max_model_len=32) as client:  # prompt longer than max_model_len: HTTP 400
        assert serve.bench(args, client, out) == 1
    records, _ = _lines(out.getvalue())
    assert "HTTP 400" in records[0]["error"]


def test_cached_tokens_violate_the_fixed_load(monkeypatch):
    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json={"engine": "stub", "model_id": "m", "parallel": {}})
        chunk = {"request_id": "r", "token_ids": [1, 2], "finish_reason": "length",
                 "usage": {"prompt_tokens": 4, "completion_tokens": 2, "cached_tokens": 3}}
        body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"X-Request-Id": "r"})

    out = io.StringIO()
    with httpx.Client(base_url="http://x", transport=httpx.MockTransport(transport)) as client:
        assert serve.bench(serve.ServeArgs(url="http://x", input_len=4, output_len=2, runs=1, warmup=0), client, out) == 1
    assert "reused 3 prompt tokens" in out.getvalue()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_cli_against_real_stub_server(tmp_path):
    port = _free_port()
    server = subprocess.Popen([sys.executable, "-m", "superinfer.server", "--engine", "stub", "--port", str(port),
                               "--log-level", "warning"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            assert server.poll() is None and time.monotonic() < deadline, server.stderr.read().decode() if server.poll() else "timeout"
            time.sleep(0.1)
        sink = tmp_path / "serve.jsonl"
        run = subprocess.run([sys.executable, "-m", "superinfer.bench", "serve", "--url", url, "--runs", "2",
                              "--out", str(sink)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    finally:
        server.terminate()
        server.wait(timeout=10)
    assert run.returncode == 0, run.stderr
    records, summary = _lines(run.stdout)
    assert SUMMARY.match(summary).groups() == ("2", "256")
    assert [r["input_len"] for r in records] == [2048, 2048] and all(r["output_tokens"] == 256 for r in records)
    assert len(sink.read_text().splitlines()) == 2


def test_completions_without_text_has_no_arrival_times():
    # ByteTokenizer renders ids >= 256 as no text: usage counts tokens but no event carries an arrival.
    out = io.StringIO()
    args = serve.ServeArgs(url="http://testserver", route="completions", input_len=16, output_len=4, runs=1, warmup=0)
    with _client() as client:
        assert serve.bench(args, client, out) == 1
    assert "4 tokens decoded to no text" in out.getvalue()

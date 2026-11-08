# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for the AA perf harness against a CPU mock endpoint.

The mock sleeps known TTFT and ITL values, so the tests assert the harness recovers
them, that `usage` wins over stream-chunk counting, and that errors are excluded from
percentiles. No GPU and no model are needed.
"""

from __future__ import annotations

import argparse
import statistics

import pytest

from superinfer.eval.aa.perf import mock_server
from superinfer.eval.aa.perf import run_perf as perf

TTFT = 0.03
ITL = 0.004
N = 20


@pytest.fixture(scope="module")
def endpoint():
    server, url = mock_server.start(
        mock_server.MockConfig(ttft_s=TTFT, itl_s=ITL, completion_tokens=N)
    )
    yield url
    server.shutdown()


def test_stream_request_recovers_the_mock_timings(endpoint):
    result = perf.stream_request(endpoint, "mock", "hello", max_tokens=N)
    assert result.error is None
    assert result.output_tokens == N
    assert result.stream_chunks == N
    assert result.prompt_tokens == 1000
    assert TTFT * 0.5 <= result.ttft_s <= TTFT + 0.5
    median_itl = statistics.median(result.itls_s)
    assert ITL * 0.5 <= median_itl <= ITL * 4 + 0.01
    assert 0.3 / ITL <= result.output_speed <= 3 / ITL
    assert result.time_per_task_s > TTFT
    assert result.cache_hit_rate == 0.0


def test_usage_wins_over_stream_chunk_counting():
    server, url = mock_server.start(
        mock_server.MockConfig(
            ttft_s=0.001,
            itl_s=0.001,
            completion_tokens=10,
            usage_tokens=40,
        )
    )
    try:
        result = perf.stream_request(url, "mock", "hello", max_tokens=10)
    finally:
        server.shutdown()
    assert result.output_tokens == 40
    assert result.stream_chunks == 10
    assert result.token_chunk_mismatch


def _row(ttft: float, error: str | None = None) -> perf.RequestResult:
    return perf.RequestResult(
        input_len_target=1024,
        prompt_tokens=100,
        output_tokens=10,
        stream_chunks=10,
        ttft_s=ttft,
        itls_s=[0.01] * 9,
        output_speed=100.0,
        e2e_speed=50.0,
        time_per_task_s=0.2,
        cache_hit_rate=0.5,
        error=error,
    )


def test_summarize_uses_percentiles_and_drops_errors():
    rows = [_row(value) for value in (0.01, 0.02, 0.03, 0.04, 0.05)]
    rows.append(_row(0.9, error="boom"))
    summary = perf.summarize(rows)
    assert summary["requests"] == 6
    assert summary["ok"] == 5
    assert summary["errors"] == 1
    assert summary["ttft_ms_p50"] == pytest.approx(30.0)
    assert summary["ttft_ms_p95"] == pytest.approx(48.0, abs=0.01)
    assert summary["itl_ms_p50"] == pytest.approx(10.0)
    assert summary["cache_hit_rate_mean"] == pytest.approx(0.5)


def test_build_prompt_reaches_the_target_with_a_tokenizer():
    class Words:
        def encode(self, text: str) -> list[str]:
            return text.split()

    assert len(Words().encode(perf.build_prompt(50, Words()))) >= 50
    assert perf.build_prompt(64) > ""


def test_run_measures_every_cell(endpoint):
    args = argparse.Namespace(
        base_url=endpoint,
        model="mock",
        input_lens="64",
        output_len=N,
        num_requests=2,
        concurrency=2,
        repeats=1,
        warmup=0,
        temperature=0.0,
        ignore_eos=False,
        timeout=60.0,
        recount_o200k=False,
        label="mock",
        json_out=None,
    )
    report = perf.run(args)
    cell = report["cells"][0]
    assert cell["input_len_target"] == 64
    assert cell["requests"] == 2
    assert cell["ok"] == 2
    assert cell["errors"] == 0
    assert len(report["requests"]) == 2
    assert report["config"]["label"] == "mock"


def test_scrape_metric_sums_labels_and_ignores_comments():
    text = (
        "# HELP vllm:prefix_cache_hits Prefix cache hits.\n"
        "# TYPE vllm:prefix_cache_hits counter\n"
        'vllm:prefix_cache_hits_total{engine="0"} 3\n'
        'vllm:prefix_cache_hits_total{engine="1"} 4\n'
        "other_metric 9\n"
    )
    assert perf.scrape_metric(text, "vllm:prefix_cache_hits_total") == 7.0
    assert perf.scrape_metric(text, "vllm:prefix_cache_queries_total") is None


def test_run_reports_the_metrics_cache_hit_rate():
    server, url = mock_server.start(
        mock_server.MockConfig(
            ttft_s=0.001,
            itl_s=0.001,
            completion_tokens=4,
            prompt_tokens=100,
            cache_hit_fraction=0.5,
        )
    )
    try:
        args = argparse.Namespace(
            base_url=url,
            metrics_url=url + "/metrics",
            model="mock",
            input_lens="64",
            output_len=4,
            num_requests=2,
            concurrency=1,
            repeats=1,
            warmup=1,
            temperature=0.0,
            ignore_eos=False,
            timeout=60.0,
            recount_o200k=False,
            label="mock",
            json_out=None,
        )
        report = perf.run(args)
    finally:
        server.shutdown()
    assert report["cache_hit_rate_metrics"] == pytest.approx(0.5, abs=1e-6)


def test_warmup_requests_are_not_recorded(endpoint):
    args = argparse.Namespace(
        base_url=endpoint,
        model="mock",
        input_lens="64",
        output_len=N,
        num_requests=1,
        concurrency=1,
        repeats=1,
        warmup=2,
        temperature=0.0,
        ignore_eos=False,
        timeout=60.0,
        recount_o200k=False,
        label="mock",
        json_out=None,
    )
    report = perf.run(args)
    assert len(report["requests"]) == 1
    assert report["config"]["warmup"] == 2

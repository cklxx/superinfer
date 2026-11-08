# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for the throughput/goodput runner against the CPU mock."""

from __future__ import annotations

import pytest

from superinfer.eval.aa.perf import load_throughput as lp
from superinfer.eval.aa.perf import mock_server
from superinfer.eval.aa.perf import run_perf as perf


@pytest.fixture(scope="module")
def endpoint():
    server, url = mock_server.start(
        mock_server.MockConfig(
            ttft_s=0.005,
            itl_s=0.001,
            completion_tokens=10,
            cache_hit_fraction=0.5,
        )
    )
    yield url
    server.shutdown()


def _row(ttft: float = 0.01, itls: list[float] | None = None):
    return perf.RequestResult(
        input_len_target=64,
        prompt_tokens=64,
        output_tokens=len(itls or []) + 1,
        stream_chunks=len(itls or []) + 1,
        ttft_s=ttft,
        itls_s=itls if itls is not None else [0.001] * 9,
    )


def test_meets_slo_requires_both_latency_limits():
    assert lp.meets_slo(_row(), 50.0, 50.0)
    assert not lp.meets_slo(_row(ttft=0.1), 50.0, 50.0)
    assert not lp.meets_slo(_row(itls=[0.1] * 9), 50.0, 50.0)
    assert lp.meets_slo(_row(itls=[]), 50.0, 50.0)
    broken = _row()
    broken.error = "boom"
    assert not lp.meets_slo(broken, 50.0, 50.0)


def test_aggregate_throughput_scales_with_concurrency(endpoint):
    one = lp.run_level(endpoint, "mock", 64, 10, 1, 8, 1000.0, 100.0)
    four = lp.run_level(endpoint, "mock", 64, 10, 4, 8, 1000.0, 100.0)
    assert one["ok"] == 8
    assert four["ok"] == 8
    assert four["agg_tps"] > 2.0 * one["agg_tps"]


def test_goodput_is_a_subset_and_cost_uses_each_throughput(endpoint):
    level = lp.run_level(
        endpoint,
        "mock",
        64,
        10,
        2,
        4,
        1000.0,
        100.0,
        dollars_per_hour=36.0,
        metrics_url=endpoint + "/metrics",
    )
    assert level["good_requests"] == 4
    assert level["goodput_tps"] == pytest.approx(level["agg_tps"])
    assert level["cost_per_million"] == pytest.approx(
        36.0 * 1e6 / (level["agg_tps"] * 3600.0)
    )
    assert level["cost_per_goodput_million"] == pytest.approx(level["cost_per_million"])
    assert level["cache_hit_rate"] == pytest.approx(0.5, abs=1e-6)

    failed = lp.run_level(
        endpoint,
        "mock",
        64,
        10,
        2,
        4,
        0.001,
        100.0,
        dollars_per_hour=36.0,
        metrics_url=endpoint + "/metrics",
    )
    assert failed["good_requests"] == 0
    assert failed["goodput_tps"] == 0.0
    assert failed["cost_per_goodput_million"] is None

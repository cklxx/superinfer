# SPDX-License-Identifier: Apache-2.0
"""Checks for the AA-style report renderer."""

from __future__ import annotations

from superinfer.eval.aa import report


def _perf() -> dict:
    return {
        "config": {"model": "m", "label": "l", "repeats": 3},
        "cells": [
            {
                "input_len_target": 1024,
                "ttft_ms_p50": 16.3,
                "ttft_ms_p95": 24.2,
                "itl_ms_p50": 1.75,
                "itl_ms_p95": 1.8,
                "output_tps_p50": 577.4,
                "time_per_task_ms_p50": 125.9,
                "cache_hit_rate_mean": None,
            }
        ],
    }


def _throughput() -> dict:
    return {
        "config": {
            "model": "m",
            "label": "l",
            "slo_ttft_ms": 1000,
            "slo_itl_ms": 50,
        },
        "levels": [
            {
                "concurrency": 4,
                "agg_tps": 1582.9,
                "req_per_s": 24.73,
                "goodput_tps": 1582.9,
                "goodput_req_per_s": 24.73,
                "ttft_ms_p50": 35.1,
                "itl_ms_p50": 1.96,
                "cost_per_million": 0.07,
                "cost_per_goodput_million": 0.07,
                "cache_hit_rate": 0.5,
            }
        ],
    }


def test_render_perf_row_formats_values_and_missing_cache():
    table = report.render_perf(_perf())
    assert (
        "| 1024 | 16.3 ms | 24.2 ms | 1.75 ms | 1.80 ms | 577.4 | 125.9 ms | n/a |"
        in table
    )


def test_render_throughput_row_includes_both_costs():
    table = report.render_throughput(_throughput())
    assert (
        "| 4 | 1582.9 | 24.73 | 1582.9 | 24.73 | 35.1 ms | 1.96 ms | 0.07 | 0.07 "
        "| 0.500 |" in table
    )


def test_render_includes_only_the_supplied_sections():
    both = report.render(_perf(), _throughput())
    assert "Serving performance" in both
    assert "Throughput" in both
    only = report.render(_perf())
    assert "Serving performance" in only
    assert "Throughput —" not in only


def test_render_states_the_trailing_window_deviation():
    assert "trailing-window" in report.render(_perf())

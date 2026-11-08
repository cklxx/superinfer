# SPDX-License-Identifier: Apache-2.0
"""Checks for AA's cost arithmetic."""

from __future__ import annotations

import pytest

from superinfer.eval.aa import cost


def test_blended_price_is_the_aa_7_2_1_formula():
    assert cost.blended_price(0.10, 0.50, 2.00) == pytest.approx(0.37)


def test_self_hosted_per_million_from_measured_speed():
    # $29.388706/h at 630 tok/s/user = $12.96 per million output tokens.
    assert cost.self_hosted_per_million(29.388706, 630) == pytest.approx(
        12.96, abs=0.01
    )


def test_self_hosted_rejects_zero_speed():
    with pytest.raises(ValueError, match="positive"):
        cost.self_hosted_per_million(29.0, 0.0)


def test_cost_per_task_prices_cached_and_uncached_prompt_tokens():
    value = cost.cost_per_task(1000, 256, 200, 0.07, 0.27, 1.10)
    assert value == pytest.approx((200 * 0.07 + 800 * 0.27 + 256 * 1.10) / 1e6)


def test_cost_per_task_rejects_cached_above_prompt():
    with pytest.raises(ValueError, match="cached_tokens"):
        cost.cost_per_task(100, 10, 200, 0.07, 0.27, 1.10)

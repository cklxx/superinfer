# SPDX-License-Identifier: Apache-2.0
"""Cost arithmetic in Artificial Analysis's units.

`blended_price` is AA's 7:2:1 cache-hit:input:output blend. `self_hosted_per_million`
turns a rented node's dollars per hour and a measured output speed into dollars per
million output tokens, which is the only price a self-hosted model has. `cost_per_task`
prices one request from its token counts.
"""

from __future__ import annotations


def blended_price(
    cache_hit_price: float, input_price: float, output_price: float
) -> float:
    """AA's blended USD per million tokens: (7*cache + 2*input + output) / 10."""
    return (7.0 * cache_hit_price + 2.0 * input_price + output_price) / 10.0


def self_hosted_per_million(dollars_per_hour: float, tokens_per_second: float) -> float:
    """Dollars per million output tokens at a measured single-stream speed."""
    if tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be positive")
    return dollars_per_hour * 1_000_000.0 / (tokens_per_second * 3600.0)


def cost_per_task(
    prompt_tokens: int,
    output_tokens: int,
    cached_tokens: int,
    cache_hit_price: float,
    input_price: float,
    output_price: float,
) -> float:
    """USD to serve one request, with cached prompt tokens priced separately."""
    if not 0 <= cached_tokens <= prompt_tokens:
        raise ValueError("cached_tokens must be within prompt_tokens")
    uncached = prompt_tokens - cached_tokens
    return (
        cached_tokens * cache_hit_price
        + uncached * input_price
        + output_tokens * output_price
    ) / 1_000_000.0

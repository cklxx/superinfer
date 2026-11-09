# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared SSE-delta check for the suite runner and the trace replay client.

vLLM streams thinking as `delta.reasoning`; OpenAI-compatible servers usually use
`delta.reasoning_content`. Both are output tokens for TTFT purposes, which is AA's
definition of TTFT (the first token of any kind).
"""

from __future__ import annotations

OUTPUT_KEYS = ("content", "reasoning", "reasoning_content", "tool_calls")


def delta_has_output(delta) -> bool:
    """True when a streamed delta carries a content, reasoning or tool-call token."""
    if not isinstance(delta, dict):
        return False
    return any(delta.get(key) for key in OUTPUT_KEYS)

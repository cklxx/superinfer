# SPDX-License-Identifier: Apache-2.0
"""Checks for the histories-to-trace conversion.

The replay's acceptance is only meaningful if the split is the one claimed: the prompt is what
the drafter would have seen before the turn under test, and the output is that turn with nothing
from the future in it. A leak of the target turn into the prompt would inflate acceptance and
still look like a result, so the leak test is the important one.
"""

from __future__ import annotations

from superinfer.bench.drafter_replay import build_trace as bt

MARKERS = (bt.BOS, bt.EOS, bt.USER, bt.ASSISTANT, bt.SYSTEM)


def encode(text: str) -> list[int]:
    """Stand-in tokenizer: one id per marker and per whitespace-separated word."""
    for marker in MARKERS:
        text = text.replace(marker, f" {marker} ")
    return [sum(map(ord, piece)) for piece in text.split()]


HISTORY = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "one"},
    {"role": "assistant", "content": "two"},
    {"role": "tool", "content": "three"},
    {"role": "assistant", "content": "SECRET four"},
]


def test_the_target_turn_does_not_leak_into_the_prompt():
    (record,) = bt.build({"t": HISTORY}, encode)
    assert record["output_ids"] == encode("SECRET four")
    assert encode("SECRET")[0] not in record["prompt_ids"]


def test_the_prompt_ends_at_the_assistant_cue_and_keeps_earlier_turns_closed():
    prefix = bt.render_prefix(HISTORY[:4])
    assert prefix.endswith(bt.ASSISTANT)
    assert bt.ASSISTANT + "two" + bt.EOS in prefix
    assert bt.USER + "three" in prefix


def test_the_prompt_is_whole_by_default_and_truncated_from_the_front_on_request():
    (whole,) = bt.build({"t": HISTORY}, encode)
    (cut,) = bt.build({"t": HISTORY}, encode, max_prompt=3)
    assert whole["prompt_ids"][0] == encode(bt.BOS)[0]
    assert cut["prompt_ids"] == whole["prompt_ids"][-3:]


def test_histories_without_a_usable_target_turn_are_dropped():
    histories = {
        "no_assistant": [{"role": "user", "content": "x"}],
        "blank_target": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "   "},
        ],
    }
    assert bt.build(histories, encode) == []

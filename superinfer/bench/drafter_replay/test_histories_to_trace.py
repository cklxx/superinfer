# SPDX-License-Identifier: Apache-2.0
"""Checks for the histories-to-trace conversion.

The replay's acceptance number is only meaningful if the split is the one we
claim: the prompt is what the drafter would have seen before the turn under
test, and the output is that turn with nothing from the future in it. A leak of
the target turn into the prompt would inflate acceptance to 1.0 and still look
like a result, so the leak test is the important one here.
"""

from __future__ import annotations

from superinfer.bench.drafter_replay import histories_to_trace as ht

MARKERS = (ht.BOS, ht.EOS, ht.USER, ht.ASSISTANT, ht.SYSTEM)


def encode(text: str) -> list[int]:
    """Stand-in tokenizer: one id per marker and per whitespace-separated word."""
    for marker in MARKERS:
        text = text.replace(marker, f" {marker} ")
    return [hash(piece) % 10000 for piece in text.split()]


def test_last_assistant_index_picks_the_final_assistant_turn():
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
    ]
    assert ht.last_assistant_index(messages) == 3
    assert ht.last_assistant_index([{"role": "user", "content": "a"}]) is None


def test_the_target_turn_does_not_leak_into_the_prompt():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "ask"},
        {"role": "assistant", "content": "SECRET"},
    ]
    prefix = ht.render_prefix(messages[:2])
    assert "SECRET" not in prefix
    # the drafter is cued to generate, nothing more
    assert prefix.endswith(ht.ASSISTANT)


def test_earlier_assistant_turns_are_kept_and_closed():
    messages = [
        {"role": "user", "content": "ask"},
        {"role": "assistant", "content": "earlier"},
        {"role": "user", "content": "again"},
    ]
    assert ht.ASSISTANT + "earlier" + ht.EOS in ht.render_prefix(messages)


def test_build_records_splits_at_the_last_assistant_turn():
    histories = {
        "t1": [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
            {"role": "assistant", "content": "four"},
        ]
    }
    (record,) = ht.build_records(histories, encode)
    assert record["traj_id"] == "t1"
    assert record["output_ids"] == encode("four")
    assert len(record["prompt_ids"]) > len(record["output_ids"])


def test_trajectories_without_a_usable_target_turn_are_dropped():
    histories = {
        "no_assistant": [{"role": "user", "content": "x"}],
        "blank_target": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "   "},
        ],
    }
    assert ht.build_records(histories, encode) == []

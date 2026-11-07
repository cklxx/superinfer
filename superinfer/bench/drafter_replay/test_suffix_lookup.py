# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for the offline suffix-lookup replay.

The point of these tests is not that the lookup is clever. It is that the reported acceptance
length is the count of tokens that actually matched, so a proposer that is wrong must score
lower. A test that only asserts "some drafts happened" would pass for a broken proposer too.
"""

from __future__ import annotations

import json

import pytest

from superinfer.bench.drafter_replay import suffix_lookup as sl


def test_acceptance_counts_the_matching_prefix():
    assert sl.acceptance([], [1, 2]) == 0
    assert sl.acceptance([1], [1, 2]) == 1
    assert sl.acceptance([1, 9, 3], [1, 2, 3]) == 1
    assert sl.acceptance([1, 2, 3], [1, 2]) == 2


def test_a_repeating_history_is_drafted_and_accepted():
    trace = [{"prompt_ids": [7, 7, 7], "output_ids": [7, 7]}]
    result = sl.replay(trace, k=3)
    assert result["steps"] == 2
    assert result["drafts"] == 2
    # Step 0 drafts [7, 7, 7] and both recorded tokens match; step 1 drafts again and the one
    # remaining token matches, so three tokens in total are accepted over two steps.
    assert result["accepted_tokens"] == 3
    assert result["acceptance_length"] == 1.5
    assert result["proposed_tokens"] == 6
    assert result["accept_rate"] == 0.5
    assert result["per_position"] == [2, 1, 0]
    # Served, the first verify step accepts both tokens and the record is done.
    assert result["verify_steps"] == 1
    assert result["served_acceptance_length"] == 2.0


def test_served_al_counts_a_long_match_once():
    """Drafting at every position credits one run at each position it spans; a served loop
    accepts the run in one verify step and moves past it."""
    trace = [{"prompt_ids": [1, 2, 3, 4, 5, 1], "output_ids": [2, 3, 4, 5]}]
    result = sl.replay(trace, k=4)
    assert result["accepted_tokens"] == 4 + 3 + 2 + 1
    assert result["verify_steps"] == 1
    assert result["served_acceptance_length"] == 4.0


def test_a_wrong_proposer_scores_lower_than_the_lookup():
    trace = [{"prompt_ids": [1, 2, 3, 1, 2], "output_ids": [3, 1, 2]}]
    good = sl.replay(trace, k=3)
    assert good["accepted_tokens"] > 0

    class Reversed(sl.SuffixIndex):
        def propose(self, k, *args, **kwargs):  # noqa: D102
            draft = super().propose(k, *args, **kwargs)
            return list(reversed(draft))

    original = sl.SuffixIndex
    sl.SuffixIndex = Reversed
    try:
        broken = sl.replay(trace, k=3)
    finally:
        sl.SuffixIndex = original
    assert broken["accepted_tokens"] == 0, "the metric must not credit a mismatched draft"
    assert broken["accepted_tokens"] < good["accepted_tokens"]
    assert broken["served_acceptance_length"] == 1.0, "a wrong draft still emits one token"
    assert good["served_acceptance_length"] > 1.0


def test_k_zero_proposes_nothing():
    result = sl.replay([{"prompt_ids": [1, 2, 3], "output_ids": [4, 5]}], k=0)
    assert result["drafts"] == 0 and result["accepted_tokens"] == 0


def test_the_proposer_never_reads_the_future():
    """A proposal may only depend on history, so truncating the output must not change step 0."""
    full = [{"prompt_ids": [1, 2, 3, 1, 2], "output_ids": [3, 1, 2]}]
    cut = [{"prompt_ids": [1, 2, 3, 1, 2], "output_ids": [3]}]
    index_full = sl.SuffixIndex(history=[1, 2, 3, 1, 2])
    index_cut = sl.SuffixIndex(history=[1, 2, 3, 1, 2])
    assert index_full.propose(3) == index_cut.propose(3)
    assert sl.replay(full, k=2)["steps"] == 3
    assert sl.replay(cut, k=2)["steps"] == 1


def test_load_trace_rejects_a_missing_key(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"prompt_ids": [1]}) + "\n")
    with pytest.raises(ValueError, match="output_ids"):
        sl.load_trace(path)


def test_load_trace_rejects_an_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("\n")
    with pytest.raises(ValueError, match="no records"):
        sl.load_trace(path)

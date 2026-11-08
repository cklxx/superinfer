# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for the shipped suffix-tree replay.

The proposer under test is Snowflake's `arctic_inference.suffix_decoding`, the
implementation vLLM's `suffix_decoding.py` imports. These tests assert that the replay
counts only tokens the draft actually proposed on the true path, that the bonus-token
rule matches the served loop, and that the global response cache is what lets one
request copy another's response.

The dependency is optional, so the module skips when it is absent:

    uv pip install arctic-inference numpy
"""

from __future__ import annotations

import types

import pytest

pytest.importorskip("numpy")
pytest.importorskip("arctic_inference")

from superinfer.bench.drafter_replay import suffix_tree_replay as st


def _draft(token_ids: list[int], parents: list[int]) -> types.SimpleNamespace:
    return types.SimpleNamespace(token_ids=token_ids, parents=parents)


def test_accepted_path_walks_the_true_branch():
    # root(-1) -> 1 -> 2, and root(-1) -> 3: the truth [1, 2] is a path from the root.
    draft = _draft([1, 2, 3], [-1, 0, -1])
    assert st._accepted_path(draft, [1, 2, 9]) == 2
    assert st._accepted_path(draft, [3, 9]) == 1
    assert st._accepted_path(draft, [9]) == 0
    assert st._accepted_path(draft, []) == 0


def test_accepted_path_must_start_at_the_root():
    # 1 -> 2 is a path, but a continuation that starts at 2 is not.
    draft = _draft([1, 2], [-1, 0])
    assert st._accepted_path(draft, [2]) == 0


def test_replay_counts_matched_tokens_and_the_bonus():
    # The context ends with 1 2 3, which occurred earlier followed by 9.
    trace = [{"prompt_ids": [1, 2, 3, 9, 1, 2, 3], "output_ids": [9, 7]}]
    result = st.replay(trace, k=1, tree=False, cache=False)
    assert result["matched_tokens"] == 1
    assert result["emitted_tokens"] == 2
    assert result["steps"] == 1
    assert result["served_al"] == 2.0


def test_a_wrong_continuation_scores_zero():
    # The tree offers 9 after 1 2 3; the recorded token is 5, so nothing matches and
    # every verify step emits only the bonus token.
    trace = [{"prompt_ids": [1, 2, 3, 9, 1, 2, 3], "output_ids": [5, 6]}]
    result = st.replay(trace, k=1, tree=False, cache=False)
    assert result["matched_tokens"] == 0
    assert result["steps"] == 2
    assert result["served_al"] == 1.0


def test_dedupe_keeps_one_record_per_distinct_output():
    trace = [
        {"prompt_ids": [1, 2, 3, 9, 1, 2, 3], "output_ids": [9, 7]},
        {"prompt_ids": [4, 5, 6], "output_ids": [9, 7]},
    ]
    result = st.replay(trace, k=1, tree=False, cache=False, dedupe_outputs=True)
    assert result["records"] == 1
    assert result["dedupe_outputs"] is True


def test_warm_from_uses_earlier_records_as_the_cache():
    trace = [
        {"prompt_ids": [1, 2, 3, 4], "output_ids": [7, 8, 9]},
        {"prompt_ids": [5, 6, 7, 8], "output_ids": [9, 10]},
    ]
    result = st.replay(trace, k=1, tree=False, cache=True, warm_from=1)
    assert result["warm_records"] == 1
    assert result["records"] == 1
    assert result["matched_tokens"] == 1
    assert result["steps"] == 1
    assert result["served_al"] == 2.0


def test_the_global_cache_lets_one_response_serve_another():
    # Record 2's prompt ends with 7 8, which appears only inside record 1's response.
    # Only the global cache can propose the 9 that follows it.
    trace = [
        {"prompt_ids": [1, 2, 3, 4], "output_ids": [7, 8, 9]},
        {"prompt_ids": [5, 6, 7, 8], "output_ids": [9, 10]},
    ]
    with_cache = st.replay(trace, k=1, tree=False, cache=True)
    without_cache = st.replay(trace, k=1, tree=False, cache=False)
    assert with_cache["matched_tokens"] == 1
    assert with_cache["emitted_tokens"] == 5
    assert with_cache["steps"] == 4
    assert with_cache["served_al"] == 1.25
    assert without_cache["matched_tokens"] == 0
    assert without_cache["steps"] == 5
    assert without_cache["served_al"] == 1.0

# SPDX-License-Identifier: Apache-2.0
"""Checks for the accept-repeat aggregation.

The point of the protocol is to stop a one-run-per-arm difference being read as
real. So the tests that matter are the ones where the verdict must come back
NOISE: overlapping arms, and a difference the size of the 11-01 row sitting
inside the run-to-run spread.
"""

from __future__ import annotations

from superinfer.bench import accept_repeat_report as ar


def write(tmp_path, arm, reps):
    """Lay out real_al.txt files the way accept-repeat.sh does."""
    for rep, al in enumerate(reps, 1):
        d = tmp_path / f"{arm}-r{rep}"
        d.mkdir()
        (d / "real_al.txt").write_text(
            f"REAL-AL: {arm}-r{rep} AL {al:.4f} over 862 drafts, rates [0.8]\n"
        )


def test_collect_groups_by_arm_in_repeat_order(tmp_path):
    write(tmp_path, "graph-off", [3.90, 3.91, 3.89])
    write(tmp_path, "graph-on", [3.86, 3.87, 3.86])
    found = ar.collect(tmp_path)
    assert found["graph-off"] == [3.90, 3.91, 3.89]
    assert found["graph-on"] == [3.86, 3.87, 3.86]


def test_overlapping_arms_are_noise():
    """The failure the protocol exists to catch: a 0.042 gap inside the spread."""
    a = [3.9042, 3.8600, 3.8900]
    b = [3.8621, 3.8676, 3.9100]
    assert ar.disjoint(a, b) is False
    assert ar.verdict(a, b, 0.042) == "NOISE"


def test_cleanly_separated_arms_survive_at_the_permutation_floor():
    a = [3.900, 3.905, 3.910]
    b = [3.860, 3.865, 3.870]
    assert ar.verdict(a, b, 0.042) == "SURVIVES"
    # 1/C(6,3) = 0.05 is the smallest p six values can produce.
    assert ar.permutation_p(a, b) == 0.05


def test_a_difference_in_the_opposite_direction_is_reported_as_reversed():
    a = [3.860, 3.865, 3.870]
    b = [3.900, 3.905, 3.910]
    assert ar.verdict(a, b, 0.042) == "REVERSED"


def test_block_arm_shaped_like_the_log_survives_with_a_directional_p():
    """Arms ordered so the reference is A - B: block (A) above shipped standard
    (B) by about the logged +0.052 must read SURVIVES at the p floor, not REVERSED."""
    block = [3.917, 3.915, 3.918]
    standard = [3.862, 3.868, 3.865]
    assert ar.verdict(block, standard, 0.0520) == "SURVIVES"
    assert ar.permutation_p(block, standard, 0.0520) == 0.05
    # The same arms tested against a negative reference: the p must flip, not stay 0.05.
    assert ar.permutation_p(block, standard, -0.0520) == 1.0


def test_one_repeat_per_arm_is_inconclusive():
    """One run each is the state the 11-01 rows are in; it must not say SURVIVES."""
    assert ar.verdict([3.9042], [3.8621], 0.042) == "INCONCLUSIVE"


def test_mean_and_spread():
    assert ar.mean([1.0, 2.0, 3.0]) == 2.0
    assert ar.spread([3.89, 3.91, 3.90]) == 0.020000000000000018  # float, as computed

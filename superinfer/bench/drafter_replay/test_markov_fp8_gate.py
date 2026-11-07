# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for the Markov FP8 gate.

Two of these tests exist to prove the gate can fail. A quantisation check that only asserts
"the numbers moved a little" passes for a broken table too, and the whole point of this gate is
to stop a format that loses selections from reaching a rented node.
"""

from __future__ import annotations

import json

import pytest

from superinfer.bench.drafter_replay import markov_fp8_gate as gate


def test_e4m3_representable_values_round_trip_exactly():
    for value in (0.0, 0.5, 1.0, 1.125, 1.25, 448.0, -448.0, 2.0**-6, 2.0**-9):
        assert gate.quantize_e4m3(value) == pytest.approx(value), value


def test_e4m3_rounds_to_the_nearest_step_and_saturates():
    assert gate.quantize_e4m3(1.0625) in (1.0, 1.125)  # exact tie, half-to-even picks 1.0
    assert gate.quantize_e4m3(1000.0) == gate.E4M3_MAX
    assert gate.quantize_e4m3(-1000.0) == -gate.E4M3_MAX
    assert gate.quantize_e4m3(2.0**-12) == 0.0  # below the subnormal grid


def test_a_quantised_table_keeps_every_selection():
    rows = [[1.0, 0.5, 0.0, -1.0], [3.0, 2.5, 2.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    report = gate.compare_rows(rows)
    assert report.kept == 3
    assert report.kept_ratio == 1.0
    ok, line = gate.gate(report, min_kept_ratio=0.999, max_rel_error=0.07)
    assert ok and line.startswith("MARKOV-FP8-GATE: PASS")


def test_a_table_that_loses_selections_fails_the_gate():
    # Two rows where the runner-up sits inside one E4M3 step of the winner: any rounding at all
    # can flip the argmax, which is exactly the failure this gate must catch.
    rows = [[1.0, 1.03, 0.0], [0.01, 0.0101, 0.0]]
    report = gate.compare_rows(rows)
    assert report.kept < report.rows
    ok, line = gate.gate(report, min_kept_ratio=0.999, max_rel_error=0.07)
    assert not ok and line.startswith("MARKOV-FP8-GATE: FAIL")


def test_the_error_bound_is_the_format_bound():
    rows = [[v / 8 for v in range(1, 9)]]
    report = gate.compare_rows(rows)
    assert report.max_rel_error <= 0.07  # 3 mantissa bits: one step is 1/8 of the leading power


def test_load_rows_accepts_jsonl_and_arrays(tmp_path):
    jsonl = tmp_path / "t.jsonl"
    jsonl.write_text("\n".join(json.dumps([1.0, 2.0]) for _ in range(2)))
    assert gate.load_rows(jsonl) == [[1.0, 2.0], [1.0, 2.0]]
    array = tmp_path / "t.json"
    array.write_text(json.dumps([[1.0], [2.0]]))
    assert gate.load_rows(array) == [[1.0], [2.0]]


def test_load_rows_rejects_an_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("\n")
    with pytest.raises(ValueError, match="empty"):
        gate.load_rows(path)

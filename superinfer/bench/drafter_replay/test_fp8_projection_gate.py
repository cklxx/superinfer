# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for the FP8 projection gate.

The gate measures the selection a GEMV actually makes: the top-1 over output features.
One test crafts a matrix whose top-1 sits inside one E4M3 step, so the gate must
report a flip and FAIL; another uses exactly representable weights and must PASS.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

import numpy as np  # noqa: E402

from superinfer.bench.drafter_replay import fp8_projection_gate as gate  # noqa: E402
from superinfer.bench.drafter_replay import markov_fp8_gate as scalar  # noqa: E402


def test_vectorised_quantiser_matches_the_scalar_one():
    values = [
        0.0,
        2.0**-12,
        2.0**-10,
        2.0**-9,
        2.0**-6,
        0.5,
        1.0,
        1.0625,
        1.125,
        1.9375,
        2.0,
        448.0,
        449.0,
        -1.0,
        -0.0101,
        -448.0,
    ]
    rng = np.random.default_rng(0)
    values += list(10.0 ** rng.uniform(-5.0, np.log10(500.0), 200))
    values += list(-(10.0 ** rng.uniform(-5.0, np.log10(500.0), 200)))
    got = gate.quantize_e4m3_array(np.asarray(values))
    want = np.asarray([scalar.quantize_e4m3(value) for value in values])
    np.testing.assert_allclose(got, want, rtol=0.0, atol=0.0)


def test_well_separated_weights_keep_every_top1():
    # Each row is a distinct power of two on its own axis, so the logits are
    # 1, 2, 4, ... 128 and the top-1 margin is wide; every value is exact in E4M3.
    weights = np.diag(np.asarray([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]))
    inputs = np.ones((4, 8))
    report = gate.score(weights, inputs)
    assert report["top1_ratio"] == 1.0
    assert report["topk_overlap"] == 1.0
    ok, line = gate.verdict(report, min_top1=0.999, max_rel=0.07)
    assert ok and line.startswith("FP8-PROJECTION-GATE: PASS")


def test_a_top1_inside_one_e4m3_step_flips_and_fails():
    # Row sums are 1.5 and 1.51 in full precision; E4M3 per-row rounding makes both 1.5,
    # so the tie goes to the lowest index and the top-1 flips from row 1 to row 0.
    weights = np.asarray([[1.0, 0.5], [1.0, 0.51]])
    inputs = np.asarray([[1.0, 1.0]])
    report = gate.score(weights, inputs)
    assert report["top1_ratio"] == 0.0
    ok, line = gate.verdict(report, min_top1=0.999, max_rel=0.07)
    assert not ok and line.startswith("FP8-PROJECTION-GATE: FAIL")


def test_exactly_representable_weights_are_untouched():
    weights = np.asarray([[1.0, 0.5, 0.25], [0.0, 2.0, 1.0], [4.0, 1.0, 0.5]])
    inputs = np.asarray([[1.0, 1.0, 1.0], [0.5, 2.0, 1.0]])
    report = gate.score(weights, inputs)
    assert report["max_rel_error"] == 0.0
    assert report["max_abs_error"] == 0.0
    assert report["top1_ratio"] == 1.0
    assert report["max_margin_delta"] == 0.0


def test_input_quantisation_is_reported():
    weights = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    inputs = np.asarray([[1.0, 2.0]])
    report = gate.score(weights, inputs, quantize_inputs=True)
    assert report["quantize_inputs"] is True
    assert report["top1_ratio"] == 1.0


def test_load_rows_rejects_ragged_rows(tmp_path):
    path = tmp_path / "ragged.json"
    path.write_text("[[1.0, 2.0], [3.0]]")
    with pytest.raises(ValueError, match="ragged"):
        gate.load_rows(path)


def test_load_rows_accepts_npy_and_rejects_1d(tmp_path):
    path = tmp_path / "matrix.npy"
    np.save(path, np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    np.testing.assert_allclose(gate.load_rows(path), [[1.0, 2.0], [3.0, 4.0]])
    bad = tmp_path / "vector.npy"
    np.save(bad, np.asarray([1.0, 2.0]))
    with pytest.raises(ValueError, match="2-D"):
        gate.load_rows(bad)


def test_load_rows_accepts_jsonl(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"x": 1}\n[1.0, 2.0]\n[3.0, 4.0]\n'.replace('{"x": 1}\n', ""))
    np.testing.assert_allclose(gate.load_rows(path), [[1.0, 2.0], [3.0, 4.0]])

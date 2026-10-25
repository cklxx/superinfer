from __future__ import annotations

import math

import pytest

from lab import rules as R
from lab.config import Rule

LAT = Rule("lat", "latency_p50_ms", "median", "lower", "faster?", min_effect=0.05, consistency=0.8)
ERR = Rule("err", "max_abs_err", "max", "lower", "correct?", threshold=1e-2)
OVERLAP = Rule("ov", "topk_overlap", "min", "higher", "same tokens?", threshold=0.95, min_effect=0.01)


def recs(values, metric="latency_p50_ms", nested=False, status="ok"):
    out = []
    for i, v in enumerate(values):
        r = {"seed": 0, "point": {"batch": i}, "repetition": None, "status": status, "metrics": {}}
        if nested:
            r["metrics"][metric] = v
        else:
            r[metric] = v
        out.append(r)
    return out


def test_aggregates():
    assert R.aggregate([3, 1, 2], "max") == 3 and R.aggregate([3, 1, 2], "min") == 1
    assert R.aggregate([3, 1, 2, 4], "median") == 2.5 and R.aggregate([1, 2], "mean") == 1.5
    assert R.aggregate([1, 2, 3, 4], "p95") == pytest.approx(3.85)
    assert math.isnan(R.aggregate([], "max"))


def test_evaluate_threshold_and_record_only():
    assert R.evaluate(ERR, recs([1e-3, 5e-3], "max_abs_err", nested=True))["status"] == "PASS"
    assert R.evaluate(ERR, recs([1e-3, 5e-2], "max_abs_err", nested=True))["status"] == "FAIL"
    assert R.evaluate(OVERLAP, recs([0.99, 0.96], "topk_overlap", nested=True)) | {} == {
        "rule": "ov", "metric": "topk_overlap", "aggregate": "min", "value": 0.96, "n": 2, "threshold": 0.95,
        "op": ">=", "status": "PASS"}
    assert R.evaluate(LAT, recs([1.0]))["status"] == "RECORDED"
    assert R.evaluate(LAT, recs([None]))["status"] == "NO-DATA"
    assert R.evaluate(LAT, recs([1.0], status="error"))["status"] == "NO-DATA"  # failed measurements carry no value


@pytest.mark.parametrize("position", [0, 1, 2])
def test_nan_never_passes_wherever_it_is(position):
    values = [0.99, 0.98, 0.97]
    values[position] = math.nan
    assert R.evaluate(OVERLAP, recs(values, "topk_overlap", nested=True))["status"] == "NON-FINITE"


def test_compare_better_worse_inconclusive():
    base = recs([1.0, 2.0, 4.0, 8.0])
    assert R.compare(LAT, base, recs([0.8, 1.6, 3.2, 6.4]))["verdict"] == R.BETTER
    assert R.compare(LAT, base, recs([1.2, 2.4, 4.8, 9.6]))["verdict"] == R.WORSE
    row = R.compare(LAT, base, recs([0.98, 1.98, 3.98, 7.98]))
    assert row["verdict"] == R.INCONCLUSIVE and "within" in row["reason"]
    assert R.compare(LAT, base, base)["effect"] == 0.0


def test_compare_needs_consistent_pairs():
    """A big average win driven by one point is inconclusive, not better."""
    row = R.compare(LAT, recs([1.0, 1.0, 1.0, 1.0]), recs([0.1, 1.05, 1.05, 1.05]))
    assert row["effect"] > 0.05 and row["verdict"] == R.INCONCLUSIVE and "25% of pairs" in row["reason"]


def test_compare_higher_is_better():
    rule = Rule("tps", "accepted_tok_s", "median", "higher", "?")
    assert R.compare(rule, recs([100.0, 100.0], "accepted_tok_s"), recs([120.0, 115.0], "accepted_tok_s"))["verdict"] == R.BETTER


def test_threshold_change_decides_before_latency():
    row = R.compare(ERR, recs([1e-3, 1e-3], "max_abs_err", nested=True), recs([1e-4, 2e-2], "max_abs_err", nested=True))
    assert (row["verdict"], row["reason"]) == (R.WORSE, "threshold <= 0.01: PASS -> FAIL")
    assert R.compare(ERR, recs([2e-2, 1e-3], "max_abs_err", nested=True), recs([1e-3, 1e-3], "max_abs_err", nested=True))["verdict"] == R.BETTER


def test_non_finite_and_missing_data():
    good = recs([0.99, 0.99], "topk_overlap", nested=True)
    bad = recs([math.nan, 0.99], "topk_overlap", nested=True)
    assert R.compare(OVERLAP, good, bad)["verdict"] == R.WORSE
    assert R.compare(OVERLAP, bad, good)["verdict"] == R.BETTER
    assert R.compare(LAT, recs([1.0]), recs([None]))["verdict"] == R.INCONCLUSIVE


def test_pairs_are_matched_by_seed_point_and_repetition():
    base = recs([1.0, 2.0])
    shifted = [dict(r, point={"batch": r["point"]["batch"] + 10}) for r in recs([0.5, 1.0])]
    row = R.compare(LAT, base, shifted)
    assert row["pairs"] == 0 and row["verdict"] == R.INCONCLUSIVE

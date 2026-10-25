"""Decision rules over records: a run's acceptance status, and a verdict between two runs.

Comparison pairs measurements by (seed, grid point, repetition, candidate), so two runs of the same config compare
like with like. For each pair the ratio candidate/baseline is taken; the effect is the geometric-mean
ratio turned into a relative improvement in the rule's direction. A verdict needs both:

- |effect| >= the rule's `min_effect`, and
- at least `consistency` of the pairs moving in the verdict's direction,

otherwise it is `inconclusive`, with the reason. A rule with a threshold short-circuits when exactly one
of the two runs passes it: a run that fails acceptance is `worse` whatever its latency.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Iterable, Sequence
from typing import Any

from lab.config import Rule
from superinfer.bench.serve import percentile

BETTER, WORSE, INCONCLUSIVE = "better", "worse", "inconclusive"


def metric_value(record: dict[str, Any], metric: str) -> float | None:
    value = record[metric] if metric in record else record.get("metrics", {}).get(metric)
    return None if value is None else float(value)


def aggregate(values: Sequence[float], how: str) -> float:
    if not values:
        return math.nan
    if how == "p95":
        return percentile(values, 95)
    return {"max": max, "min": min, "median": statistics.median, "mean": statistics.fmean}[how](values)


def measured(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Records that carry values: ok, and the one that tripped an abort (its NaN must count)."""
    return [r for r in records if r.get("status") in ("ok", "abort")]


def evaluate(rule: Rule, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The run-level value of a rule and, when it has a threshold, PASS / FAIL. NO-DATA without values;
    NON-FINITE when any value is NaN/Inf (recorded with `abort.on_nan: false`), so NaN never passes a rule."""
    values = [v for r in measured(records) if (v := metric_value(r, rule.metric)) is not None]
    value = aggregate(values, rule.aggregate) if all(math.isfinite(v) for v in values) else math.nan
    if not values:
        status = "NO-DATA"
    elif math.isnan(value):
        status = "NON-FINITE"
    elif rule.threshold is None:
        status = "RECORDED"
    else:
        status = "PASS" if rule.passes(value) else "FAIL"
    return {"rule": rule.name, "metric": rule.metric, "aggregate": rule.aggregate, "value": value, "n": len(values),
            "threshold": rule.threshold, "op": rule.op if rule.threshold is not None else None, "status": status}


def _pair_key(record: dict[str, Any]) -> str:
    return json.dumps([record["seed"], record["point"], record.get("repetition"), record.get("candidate")], sort_keys=True)


def _by_key(rule: Rule, records: Sequence[dict[str, Any]]) -> dict[str, float]:
    return {_pair_key(r): v for r in measured(records) if (v := metric_value(r, rule.metric)) is not None}


def compare(rule: Rule, baseline: Sequence[dict[str, Any]], candidate: Sequence[dict[str, Any]]) -> dict[str, Any]:
    a, b = evaluate(rule, baseline), evaluate(rule, candidate)
    row: dict[str, Any] = {"rule": rule.name, "metric": f"{rule.aggregate}({rule.metric})", "better": rule.better,
                           "baseline": a["value"], "candidate": b["value"], "baseline_status": a["status"],
                           "candidate_status": b["status"], "effect": math.nan, "agree": math.nan, "pairs": 0}
    if "NO-DATA" in (a["status"], b["status"]):
        return row | {"verdict": INCONCLUSIVE, "reason": "a run has no values for this metric"}
    if "NON-FINITE" in (a["status"], b["status"]):
        if a["status"] == b["status"]:
            return row | {"verdict": INCONCLUSIVE, "reason": "both runs have non-finite values"}
        verdict = WORSE if b["status"] == "NON-FINITE" else BETTER
        return row | {"verdict": verdict, "reason": f"non-finite values: {a['status']} -> {b['status']}"}
    if rule.threshold is not None and a["status"] != b["status"]:
        verdict = BETTER if b["status"] == "PASS" else WORSE
        return row | {"verdict": verdict, "reason": f"threshold {rule.op} {rule.threshold:g}: {a['status']} -> {b['status']}"}
    base, cand = _by_key(rule, baseline), _by_key(rule, candidate)
    ratios = []
    for key in base.keys() & cand.keys():
        x, y = base[key], cand[key]
        if x == y:
            ratios.append(1.0)
        elif x > 0 and y > 0:
            ratios.append(y / x)
    row["pairs"] = len(ratios)
    if len(ratios) < 2:
        return row | {"verdict": INCONCLUSIVE, "reason": f"{len(ratios)} paired measurements with positive values; need 2"}
    geo = math.exp(statistics.fmean(math.log(r) for r in ratios))
    effect = (1 - geo) if rule.better == "lower" else (geo - 1)
    improved = sum((r < 1) if rule.better == "lower" else (r > 1) for r in ratios) / len(ratios)
    regressed = sum((r > 1) if rule.better == "lower" else (r < 1) for r in ratios) / len(ratios)
    if effect >= rule.min_effect and improved >= rule.consistency:
        verdict, agree, reason = BETTER, improved, f"effect {effect:+.1%} >= {rule.min_effect:.0%}, {improved:.0%} of pairs agree"
    elif -effect >= rule.min_effect and regressed >= rule.consistency:
        verdict, agree, reason = WORSE, regressed, f"effect {effect:+.1%} <= -{rule.min_effect:.0%}, {regressed:.0%} of pairs agree"
    else:
        agree = improved if effect > 0 else regressed
        why = (f"effect {effect:+.1%} within ±{rule.min_effect:.0%}" if abs(effect) < rule.min_effect
               else f"effect {effect:+.1%} but only {agree:.0%} of pairs move that way (need {rule.consistency:.0%})")
        verdict, reason = INCONCLUSIVE, why
    return row | {"effect": effect, "agree": agree, "verdict": verdict, "reason": reason}

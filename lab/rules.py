"""Decision rules over records: a run's acceptance status, and a verdict between two runs.

Comparison pairs measurements by (seed, grid point, repetition, candidate), so two runs of the same config compare
like with like. For each pair the ratio candidate/baseline is taken; the effect is the geometric-mean
ratio turned into a relative improvement in the rule's direction. A verdict needs both:

- |effect| >= the rule's `min_effect`, and
- at least `consistency` of the pairs moving in the verdict's direction,

otherwise it is `inconclusive`, with the reason. A rule with a threshold short-circuits when exactly one
of the two runs passes it: a run that fails acceptance is `worse` whatever its latency.

A run with a `draft_lengths` sweep is also judged inside itself (`evaluate_drafts`): each candidate draft
length gets one row per rule, a threshold rule against its own records and a comparison rule against the
baseline draft length (pairs ignore the draft), PASS only on `better`. The decision is the smallest
candidate whose rows all pass.

`_mpk_verdict` is the MPK pass rule between a DeepInfer S3 run and an MPK S3 run on the same node: `KEEP`
only when MPK's p95 inter-token latency is <= `_MPK_ITL_P95_RATIO` x DeepInfer's and the first
`_MPK_IDENTICAL_TOKENS` output ids of every paired request are identical; anything else, including a
missing value or an unpaired request, is `STOP`. Two states, no third.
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
_KEEP, _STOP = "KEEP", "STOP"
_MPK_ITL_P95_RATIO = 0.80  # docs/okr.md O8: p95 token interval ratio <= 0.80
_MPK_IDENTICAL_TOKENS = 32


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


def _pair_key(record: dict[str, Any], ignore: tuple[str, ...] = ()) -> str:
    point = {k: v for k, v in record["point"].items() if k not in ignore}
    return json.dumps([record["seed"], point, record.get("repetition"), record.get("candidate")], sort_keys=True)


def _by_key(rule: Rule, records: Sequence[dict[str, Any]], ignore: tuple[str, ...] = ()) -> dict[str, float]:
    return {_pair_key(r, ignore): v for r in measured(records) if (v := metric_value(r, rule.metric)) is not None}


def compare(rule: Rule, baseline: Sequence[dict[str, Any]], candidate: Sequence[dict[str, Any]],
            ignore: tuple[str, ...] = ()) -> dict[str, Any]:
    """`ignore`: point keys left out of the pairing (the draft length, when both sides are one run)."""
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
    base, cand = _by_key(rule, baseline, ignore), _by_key(rule, candidate, ignore)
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


def evaluate_drafts(rules: Sequence[Rule], records: Sequence[dict[str, Any]], drafts: Sequence[int]) -> dict[str, Any]:
    """Per candidate draft length, one row per rule; `decision` is the smallest draft length passing all."""
    by_draft = {d: [r for r in records if r["point"].get("draft") == d] for d in drafts}
    baseline, rows = drafts[0], []
    for draft in drafts[1:]:
        for rule in rules:
            if rule.threshold is not None:
                row = evaluate(rule, by_draft[draft]) | {"verdict": None, "reason": None}
            else:
                c = compare(rule, by_draft[baseline], by_draft[draft], ignore=("draft",))
                row = {"rule": rule.name, "metric": rule.metric, "aggregate": rule.aggregate, "value": c["candidate"],
                       "n": c["pairs"], "threshold": None, "op": None,
                       "status": "PASS" if c["verdict"] == BETTER else "FAIL", "verdict": c["verdict"], "reason": c["reason"]}
            rows.append(row | {"draft": draft, "baseline_draft": baseline})
    passing = [d for d in drafts[1:] if all(r["status"] == "PASS" for r in rows if r["draft"] == d)]
    return {"rows": rows, "decision": min(passing) if passing else None}


def _mpk_verdict(itl_p95_deepinfer: float | None, itl_p95_mpk: float | None, deepinfer: Sequence[dict[str, Any]],
                 mpk: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """KEEP or STOP. The p95 values are each run's one `itl_p95_ms` number; the records carry
    `detail.output_ids`, paired by (seed, point, repetition)."""
    def head(record: dict[str, Any]) -> list[int] | None:
        ids = (record.get("detail") or {}).get("output_ids")
        return list(ids[:_MPK_IDENTICAL_TOKENS]) if ids is not None and len(ids) >= _MPK_IDENTICAL_TOKENS else None

    a = {_pair_key(r): head(r) for r in measured(deepinfer)}
    b = {_pair_key(r): head(r) for r in measured(mpk)}
    identical = sum(1 for k in a.keys() & b.keys() if a[k] is not None and a[k] == b[k])
    finite = all(v is not None and math.isfinite(v) and v > 0 for v in (itl_p95_deepinfer, itl_p95_mpk))
    ratio = itl_p95_mpk / itl_p95_deepinfer if finite else math.nan
    row = {"ratio": ratio, "limit": _MPK_ITL_P95_RATIO, "tokens": _MPK_IDENTICAL_TOKENS, "identical": identical,
           "requests": len(b)}
    if not finite:
        return row | {"verdict": _STOP, "reason": f"p95 inter-token latency missing or not positive "
                                                  f"(deepinfer {itl_p95_deepinfer}, mpk {itl_p95_mpk})"}
    if not b or a.keys() != b.keys():
        return row | {"verdict": _STOP, "reason": f"requests do not pair: deepinfer {len(a)}, mpk {len(b)}, "
                                                  f"paired {len(a.keys() & b.keys())}"}
    if identical != len(b):
        return row | {"verdict": _STOP, "reason": f"first {_MPK_IDENTICAL_TOKENS} token ids identical in {identical} of {len(b)} requests"}
    if ratio > _MPK_ITL_P95_RATIO:
        return row | {"verdict": _STOP, "reason": f"p95 ratio {ratio:.3f} > {_MPK_ITL_P95_RATIO:.2f}"}
    return row | {"verdict": _KEEP, "reason": f"p95 ratio {ratio:.3f} <= {_MPK_ITL_P95_RATIO:.2f}, first "
                                              f"{_MPK_IDENTICAL_TOKENS} token ids identical in {identical} of {len(b)} requests"}

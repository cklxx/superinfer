"""CPU pre-registration for precision and fusion: paired recipes and arm-by-arm decisions.

Recipe hashes describe seeded source tensors, not tensor contents or checkpoint weight bytes. A native
backend must implement the protocols and record real weight provenance before these can be GPU evidence.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from lab import rules as R
from lab.config import Experiment


def recipe_ids(experiment: Experiment, seed: int, point: Mapping[str, Any]) -> dict[str, str]:
    """Arm-independent identities; weights also stay fixed across batch sizes and axis order changes."""
    model = hashlib.sha256(experiment.model_config.read_bytes()).hexdigest()
    common = {"recipe_version": 1, "protocol": experiment.step, "family": experiment.family,
              "model_config_sha256": model, "seed": seed}
    inputs = {k: v for k, v in point.items() if k != "arm"}
    weights = {k: v for k, v in inputs.items() if k != "batch"}

    def digest(values: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

    return {"source_weights_recipe_sha256": digest(common | {"weights": weights}),
            "inputs_recipe_sha256": digest(common | {"inputs": inputs})}


def evaluate(experiment: Experiment, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """A candidate must pass every gate; latency is paired against the first arm, never pooled.

    Both sides must contain the complete configured grid with matching source/input recipes. Threshold
    gates apply to the baseline as well as the candidate. Passing candidates screen future adapters;
    a synthetic decision is only a harness check.
    """
    arms, rows = experiment.arms, []
    baseline = arms[0]
    by_arm = {arm: [dict(r, candidate="paired-protocol") for r in records if r["point"].get("arm") == arm]
              for arm in arms}
    expected = len(experiment.points()) // len(arms) * len(experiment.seeds)

    def identities(rs: Sequence[dict[str, Any]]) -> set[str]:
        return {json.dumps([r["seed"], {k: v for k, v in r["point"].items() if k != "arm"},
                            r.get("repetition"), r.get("source_weights_recipe_sha256"),
                            r.get("inputs_recipe_sha256")], sort_keys=True) for r in rs
                if r.get("status") == "ok" and r.get("source_weights_recipe_sha256") and r.get("inputs_recipe_sha256")}

    base_ids = identities(by_arm[baseline])
    for arm in arms[1:]:
        complete = (len(by_arm[baseline]) == len(by_arm[arm]) == len(base_ids) == expected
                    and identities(by_arm[arm]) == base_ids)
        for rule in experiment.rules:
            base = R.evaluate(rule, by_arm[baseline])
            row = R.evaluate(rule, by_arm[arm])
            if rule.threshold is not None:
                row |= {"verdict": None, "reason": None, "baseline_status": base["status"]}
                if base["status"] != "PASS":
                    row |= {"status": "FAIL", "reason": "baseline failed the numerical gate"}
            else:
                comparison = R.compare(rule, by_arm[baseline], by_arm[arm], ignore=("arm",))
                row |= {"status": "PASS" if comparison["verdict"] == R.BETTER else "FAIL",
                        **{k: comparison[k] for k in ("verdict", "reason", "effect", "agree", "pairs")}}
            if not complete:
                row |= {"status": "FAIL", "reason": "missing or mismatched paired source/input recipes"}
            elif base["n"] != expected or row["n"] != expected or row.get("pairs", expected) != expected:
                row |= {"status": "FAIL", "reason": "metric missing from a configured pair"}
            rows.append(row | {"arm": arm, "baseline_arm": baseline})
    passing = [arm for arm in arms[1:] if all(r["status"] == "PASS" for r in rows if r["arm"] == arm)]
    return {"rows": rows, "passing_arms": passing}

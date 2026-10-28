"""Compare first R1/R6 token divergences and their captured target top-two margins (CPU only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def load_prompts(path: Path) -> dict:
    data = json.loads(path.read_text())
    result = {}
    for item in data:
        name, ids = item["name"], item["ids"]
        if name in result or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("duplicate prompt name or invalid prompt ids")
        result[name] = ids
    if not result:
        raise ValueError("empty prompt set")
    return result


def runs(data: dict, prompts: dict, base: bool) -> dict:
    if data["base"] is not base or data["ranks_agree"] is not True:
        raise ValueError("wrong base/verify role or ranks disagree")
    diagnostic = data["target_top2_diagnostic"]
    if diagnostic["head"] != "unfused" or diagnostic["logits_dtype"] != "bf16":
        raise ValueError("expected unfused bf16 target diagnostics")
    result = {}
    for run in data["runs"]:
        name = run["name"]
        if name in result or name not in prompts or run["prompt"] != len(prompts[name]):
            raise ValueError("duplicate/unknown run or prompt length mismatch")
        ids, trace = run["ids"], run["target_top2"]
        if not ids or run["decoded"] != len(ids) or len(trace) != len(ids):
            raise ValueError(f"{name}: empty/incomplete decoded trace")
        for index, (token, row) in enumerate(zip(ids, trace, strict=True)):
            top, values = row["ids"], row["values"]
            if (
                type(token) is not int
                or token < 0
                or len(top) != 2
                or len(values) != 2
                or any(type(t) is not int or t < 0 for t in top)
                or top[0] == top[1]
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                or row["position"] != len(prompts[name]) + index
                or row["decoded_index"] != index
                or row["token"] != token
                or top[0] != token
                or values[0] < values[1]
                or (values[0] == values[1] and top[0] > top[1])
                or row["margin"] != values[0] - values[1]
            ):
                raise ValueError(f"{name}: invalid target trace at decoded index {index}")
        result[name] = run
    if set(result) != set(prompts):
        raise ValueError("result does not cover the supplied prompt set")
    return result


def compare(base: dict, verify: dict, prompts: dict) -> dict:
    if base["world"] != verify["world"] or verify["k"] != 5:
        raise ValueError("require same world and k=5 (R6 verify)")
    left, right = runs(base, prompts, True), runs(verify, prompts, False)
    reports = []
    for name in prompts:
        a, b = left[name], right[name]
        shared = min(len(a["ids"]), len(b["ids"]))
        first = next((i for i in range(shared) if a["ids"][i] != b["ids"][i]), None)
        status = "diverged" if first is not None else "equal" if len(a["ids"]) == len(b["ids"]) else "length_mismatch"
        report = {
            "name": name,
            "status": status,
            "common_prefix": shared if first is None else first,
            "base_decoded": len(a["ids"]),
            "verify_decoded": len(b["ids"]),
        }
        if first is not None:
            report |= {
                "decoded_index": first,
                "position": len(prompts[name]) + first,
                "r1": a["target_top2"][first],
                "r6": b["target_top2"][first],
            }
        reports.append(report)
    return {
        "scope": "first token divergence only; matching supplied prompts and committed prefix",
        "caveat": "prompt files attest the recipe inputs, not runtime consumption; top2 alone does not prove numerical causality",
        "all_equal": all(r["status"] == "equal" for r in reports),
        "runs": reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--verify", type=Path, required=True)
    parser.add_argument("--base-prompts", type=Path, required=True)
    parser.add_argument("--verify-prompts", type=Path, required=True)
    args = parser.parse_args()
    try:
        prompts = load_prompts(args.base_prompts)
        if prompts != load_prompts(args.verify_prompts):
            raise ValueError("base and verify prompt ids differ")
        report = compare(json.loads(args.base.read_text()), json.loads(args.verify.read_text()), prompts)
        report["sources"] = {
            key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for key, path in vars(args).items()
        }
        print("DSPARK-TOP2-COMPARE: " + json.dumps(report, sort_keys=True, allow_nan=False))
        return 0  # analysis completed; all_equal is not substituted for the launcher's strict baseline verdict
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"DSPARK-TOP2-COMPARE: FAIL {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

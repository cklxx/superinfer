"""Check run-7 skip repeats and report historical k5 tau changes from retained result.json files."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

NAMES = ("prose", "code", "math", "json", "chat-en", "chat-zh", "agent-edit-hints", "agent-edit-rename", "agent-fnmatch", "agent-shlex")
REPEATS = ("0-1", "1-1", "1-2", "0-2")
PAIRS = (("0-1", "0-2"), ("1-1", "1-2"), ("0-1", "1-1"), ("0-2", "1-2"))


def prompts(path: Path) -> dict:
    rows = json.loads(path.read_text())
    result = {p["name"]: p["ids"] for p in rows}
    if len(result) != len(rows) or set(result) != set(NAMES):
        raise ValueError(f"{path}: require exactly the historical ten prompt names")
    if any(not ids or any(type(t) is not int or t < 0 for t in ids) or ids[-2:] != [128804, 128821] for ids in result.values()):
        raise ValueError(f"{path}: invalid prompt IDs or missing Assistant/think suffix")
    return result


def result(path: Path, inputs: dict) -> dict:
    data = json.loads(path.read_text())
    if data["base"] is not False or data["world"] != 4 or data["k"] != 5 or data["ranks_agree"] is not True:
        raise ValueError(f"{path}: require agreeing world4 speculative k5 results")
    if "target_top2_diagnostic" in data:
        raise ValueError(f"{path}: traced run is not the untraced skip experiment")
    rows = {r["name"]: r for r in data["runs"]}
    if len(rows) != len(data["runs"]) or set(rows) != set(inputs):
        raise ValueError(f"{path}: missing/duplicate/unexpected prompt results")
    for name, row in rows.items():
        n, passes, hist = row["decoded"], row["decode_passes"], row["hist"]
        prefill = (len(inputs[name]) + 5) // 6
        if (
            type(n) is not int
            or n <= 0
            or len(row["ids"]) != n
            or any(type(t) is not int or t < 0 for t in row["ids"])
            or type(passes) is not int
            or passes <= 0
            or not 1 <= n / passes <= 6
            or row["prompt"] != len(inputs[name])
            or row["prefill_rows"] != 6
            or len(hist) != 7
            or any(type(v) is not int or v < 0 for v in hist)
            or row["prefill_passes"] != prefill
            or row["passes"] != sum(hist[1:])
            or passes != sum(hist[1:]) - prefill
        ):
            raise ValueError(f"{path}: {name}: invalid IDs, fixed-R6 metadata or acceptance counts")
    return rows


def counts(rows: list[dict]) -> dict:
    tokens = sum(r["decoded"] for r in rows)
    passes = sum(r["decode_passes"] for r in rows)
    return {"decoded": tokens, "decode_passes": passes, "tau": tokens / passes}


def change(old: list[dict], new: list[dict]) -> dict:
    a, b = counts(old), counts(new)
    return {"run6": a, "run7": b, "delta_tau": b["tau"] - a["tau"], "same_decoded_count": a["decoded"] == b["decoded"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="run7 root with prompts/mixed.json and skip-{0,1}-{1,2}")
    parser.add_argument("--baseline", type=Path, required=True, help="retained untraced run6 k5 result.json, not a rounded tau")
    parser.add_argument("--baseline-prompts", type=Path, required=True, help="retained prompt IDs used by the run6 baseline")
    args = parser.parse_args()
    try:
        input_path = args.run / "prompts/mixed.json"
        inputs = prompts(input_path)
        if inputs != prompts(args.baseline_prompts):
            raise ValueError("historical/current prompt IDs differ; regenerate no inputs for this comparison")
        paths = {mode: args.run / f"skip-{mode}" / "result.json" for mode in REPEATS}
        current = {mode: result(path, inputs) for mode, path in paths.items()}
        baseline = result(args.baseline, inputs)
        # Reuse the unchanged public checker: same-mode controls first, then both cross-mode pairs.
        checks = []
        for left, right in PAIRS:
            done = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(Path(__file__).with_name("prefill_skip_ab.py")),
                    "--off",
                    str(paths[left].parent),
                    "--on",
                    str(paths[right].parent),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            checks.append({"left": left, "right": right, "stdout": done.stdout})
            if done.returncode or not any(line.startswith("PREFILL-SKIP-AB: PASS ") for line in done.stdout.splitlines()):
                raise ValueError(f"repeat comparison {left}/{right} failed (rc={done.returncode}): {done.stdout}{done.stderr}")
        # Equal IDs and full histograms imply equal tau. Do not pool identical repeats as extra observations.
        selected = current["0-1"]
        per_prompt = [{"name": name, **change([baseline[name]], [selected[name]])} for name in NAMES]
        sources = {"run6_result": args.baseline, "run6_prompts": args.baseline_prompts, "run7_prompts": input_path, **paths}
        report = {
            "scope": "MEASURED artifact-derived historical tau comparison; not an isolated causal effect of 0060",
            "caveat": "Supplied prompt files attest inputs, not runtime consumption. Retain revisions, argv, flags and exit verdicts separately; generated histories/configuration can differ between runs.",
            "repeat_checks": checks,
            "representative": "skip-0-1; all four runs have identical IDs/full histograms",
            "aggregate": change(list(baseline.values()), list(selected.values())),
            "per_prompt": per_prompt,
            "sources": {key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for key, path in sources.items()},
        }
        print("RUN7-DRAFT-ROWS: PASS " + json.dumps(report, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"RUN7-DRAFT-ROWS: FAIL {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

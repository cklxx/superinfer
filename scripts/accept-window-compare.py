"""Compare diagnostic MPK and reference agent-edit acceptance at the same 256-ID horizon."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from superinfer.mpk.adapters.mirage.accept_window import acceptance_window

NAMES = ("agent-edit-hints", "agent-edit-rename")


def indexed(rows: list) -> dict:
    result = {r["name"]: r for r in rows}
    if len(result) != len(rows) or not set(NAMES) <= result.keys():
        raise ValueError("missing or duplicate agent-edit prompts")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("result", "reference", "prompts", "reference-prompts"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = json.loads(args.result.read_text())
        reference = json.loads(args.reference.read_text())
        current_prompts = indexed(json.loads(args.prompts.read_text()))
        old_prompts = indexed(json.loads(args.reference_prompts.read_text()))
        if (
            data["world"] != 4
            or data["k"] != 5
            or data["base"] is not False
            or data["ranks_agree"] is not True
            or data["target_top2_diagnostic"]["head"] != "unfused"
            or reference["block"] != 5
        ):
            raise ValueError("require world4 k5 unfused-target diagnostics and k5 reference blocks")
        current, old = indexed(data["runs"]), indexed(reference["prompts"])
        rows = []
        for name in NAMES:
            prompt = current_prompts[name]["ids"]
            if (
                prompt != old_prompts[name]["ids"]
                or not prompt
                or prompt[-2:] != [128804, 128821]
                or any(type(t) is not int or t < 0 for t in prompt)
            ):
                raise ValueError(f"{name}: prompt IDs differ or generation prefix invalid")
            a, b = current[name], old[name]
            if a["prompt"] != len(prompt) or b["prompt"] != len(prompt) or a["decoded"] != len(a["ids"]):
                raise ValueError(f"{name}: prompt/output length mismatch")
            sparse = [0] * 256
            for record in a["accept_window"]["records"]:
                offset, count = record["offset"], record["accepted_plus_bonus"]
                if type(offset) is not int or not 0 <= offset < 256 or sparse[offset] or type(count) is not int or count <= 0:
                    raise ValueError(f"{name}: invalid/duplicate acceptance record")
                sparse[offset] = count
            measured = acceptance_window(sparse, a["decoded"], 5)
            if any(measured[key] != a["accept_window"][key] for key in ("horizon", "committed", "passes", "tau")):
                raise ValueError(f"{name}: inconsistent acceptance-window summary")
            greedy, drafts = b["greedy"], b["drafts"]
            if len(greedy) < 256 or len(drafts) != len(greedy) or any(len(d) != 5 for d in drafts):
                raise ValueError(f"{name}: incomplete reference horizon/draft blocks")
            if any(type(t) is not int or t < 0 for ids in (a["ids"], greedy, *drafts) for t in ids):
                raise ValueError(f"{name}: invalid token IDs")
            j = passes = 0
            while j + 5 < 256:
                accepted = next((i for i in range(5) if drafts[j][i] != greedy[j + 1 + i]), 5)
                j += accepted + 1
                passes += 1
            first = next((i for i in range(256) if a["ids"][i] != greedy[i]), None)
            rows.append(
                {
                    "name": name,
                    "mpk": {key: measured[key] for key in ("committed", "passes", "tau")},
                    "reference": {"committed": j, "passes": passes, "tau": j / passes},
                    "first_differing_decoded_index": first,
                    "common_prefix": 256 if first is None else first,
                }
            )
        report = {
            "scope": "MEASURED artifact-derived unfused-target diagnostic tau; 256-ID horizon, j+k<256 stop rule",
            "caveat": "Matched horizon is not matched generated history or precision; no production-head throughput or causal claim. Supplied prompt files do not prove runtime consumption.",
            "rows": rows,
            "sources": {
                key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for key, path in vars(args).items()
            },
        }
        print("ACCEPT-WINDOW-COMPARE: " + json.dumps(report, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"ACCEPT-WINDOW-COMPARE: FAIL {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

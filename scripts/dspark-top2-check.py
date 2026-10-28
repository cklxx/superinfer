"""Black-box synthetic result.json checks for dspark-top2-compare.py; no GPU/imports of production code."""

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CLI = Path(__file__).with_name("dspark-top2-compare.py")


def result(base: bool, ids: list[int]) -> dict:
    trace = [
        {
            "position": 2 + i,
            "decoded_index": i,
            "token": token,
            "ids": [token, token + 10],
            "values": [8, 7.5 if base else 7.75],
            "margin": 0.5 if base else 0.25,
        }
        for i, token in enumerate(ids)
    ]
    return {
        "base": base,
        "world": 4,
        "k": 5,
        "ranks_agree": True,
        "target_top2_diagnostic": {"head": "unfused", "logits_dtype": "bf16"},
        "runs": [{"name": "sample", "prompt": 2, "decoded": len(ids), "ids": ids, "target_top2": trace}],
    }


def main() -> None:
    count = 0
    with tempfile.TemporaryDirectory(prefix="top2-compare-check-") as temp:
        root = Path(temp)
        prompts = [{"name": "sample", "ids": [101, 102]}]

        def invoke(base: dict, verify: dict, other: list | None = None) -> subprocess.CompletedProcess:
            files = {"base": base, "verify": verify, "base-prompts": prompts, "verify-prompts": prompts if other is None else other}
            args = []
            for name, data in files.items():
                path = root / f"{name}.json"
                path.write_text(json.dumps(data))
                args += [f"--{name}", str(path)]
            return subprocess.run([sys.executable, "-I", str(CLI), *args], text=True, capture_output=True)

        for ids, status, index in [
            ([1, 3, 4], "diverged", 1),
            ([2, 3], "diverged", 0),
            ([1, 2, 3], "equal", None),
            ([1, 2], "length_mismatch", None),
        ]:
            done = invoke(result(True, [1, 2, 3]), result(False, ids))
            assert done.returncode == 0, done.stdout + done.stderr
            report = json.loads(done.stdout.split(": ", 1)[1])
            row = report["runs"][0]
            assert row["status"] == status and report["all_equal"] == (status == "equal")
            if index is not None:
                assert row["decoded_index"] == index and row["position"] == 2 + index
                assert row["r1"]["margin"] == 0.5 and row["r6"]["margin"] == 0.25
                assert row["r1"]["token"] == [1, 2, 3][index] and row["r6"]["token"] == ids[index]
            else:
                assert "r1" not in row and "r6" not in row
            count += 1
        for bad in (
            "missing_trace",
            "position",
            "nan",
            "margin",
            "winner",
            "missing_prompt",
            "duplicate",
            "role",
            "ranks",
            "k",
            "world",
            "history",
            "empty",
            "late_bad_row",
        ):
            base, verify = result(True, [1, 2, 3]), result(False, [1, 3, 4])
            row = verify["runs"][0]
            other = None
            if bad == "missing_trace":
                row.pop("target_top2")
            elif bad == "position":
                row["target_top2"][1]["position"] = 99
            elif bad == "nan":
                row["target_top2"][1]["values"][0] = float("nan")
            elif bad == "margin":
                row["target_top2"][1]["margin"] = 0.125
            elif bad == "winner":
                row["target_top2"][1]["ids"][0] = 7
            elif bad == "missing_prompt":
                verify["runs"] = []
            elif bad == "duplicate":
                verify["runs"].append(copy.deepcopy(row))
            elif bad == "role":
                verify["base"] = True
            elif bad == "ranks":
                verify["ranks_agree"] = False
            elif bad == "k":
                verify["k"] = 4
            elif bad == "world":
                verify["world"] = 8
            elif bad == "history":
                other = [{"name": "sample", "ids": [101, 103]}]
            elif bad == "empty":
                row.update(ids=[], target_top2=[], decoded=0)
            else:
                row["target_top2"][2]["decoded_index"] = 9
            done = invoke(base, verify, other)
            assert done.returncode == 1 and "DSPARK-TOP2-COMPARE: FAIL" in done.stdout, (bad, done.stdout)
            count += 1
    print(f"DSPARK-TOP2-CHECK: PASS {count} subprocess cases; synthetic results only")


if __name__ == "__main__":
    main()

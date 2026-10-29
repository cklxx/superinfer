"""CPU subprocess checks for optional exact acceptance-window diagnostics."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fixture() -> dict:
    trace = [0] * 256
    for offset in range(0, 255, 3):
        trace[offset] = 3
    return {
        "ids": [99, 98] + [1] * 256,
        "prompt": 2,
        "hist": [0, 0, 1, 85, 0, 0, 0],
        "accept_window": trace,
        "target_trace": {
            "vocab_size": 3,
            "shards": [{"vocab": [0, 3], "positions": [{"position": 2 + i, "ids": [1, 2], "values": [8, 7]} for i in range(256)]}],
        },
    }


def main() -> None:
    count = 0
    with tempfile.TemporaryDirectory(prefix="accept-window-check-") as temp:
        path = Path(temp) / "metrics.json"
        for case in (
            "good",
            "long",
            "crossing",
            "off",
            "missing_first",
            "missing_middle",
            "overlap",
            "past_end",
            "range",
            "float",
            "length",
            "short",
            "missing",
            "no_top2",
            "base",
            "k4",
        ):
            data = fixture()
            args = ["--target-top2", "--accept-window"]
            if case == "long":
                data["ids"] += [1] * 20
                data["target_trace"]["shards"][0]["positions"] += [
                    {"position": 258 + i, "ids": [1, 2], "values": [8, 7]} for i in range(20)
                ]
                data["accept_window"][255] = 3
            elif case == "crossing":
                data["accept_window"] = [0] * 256
                for offset in range(0, 250, 5):
                    data["accept_window"][offset] = 5
                data["accept_window"][250] = 6
            elif case == "off":
                args = ["--target-top2"]
            elif case == "missing_first":
                data["accept_window"][0] = 0
            elif case == "missing_middle":
                data["accept_window"][123] = 0
            elif case == "overlap":
                data["accept_window"][1] = 1
            elif case == "past_end":
                data["accept_window"][255] = 1
            elif case == "range":
                data["accept_window"][0] = 7
            elif case == "float":
                data["accept_window"][0] = 3.0
            elif case == "length":
                data["accept_window"].pop()
            elif case == "short":
                data["ids"].pop()
                data["target_trace"]["shards"][0]["positions"].pop()
            elif case == "missing":
                data.pop("accept_window")
            elif case == "no_top2":
                args = ["--accept-window"]
            elif case == "base":
                args += ["--base"]
            elif case == "k4":
                args += ["--k", "4"]
            path.write_text(json.dumps(data))
            done = subprocess.run(
                [sys.executable, "-m", "superinfer.mpk.adapters.mirage.dspark_launch", "--metrics-json", str(path), *args],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
                text=True,
                capture_output=True,
            )
            if case in ("good", "long", "crossing", "off"):
                assert done.returncode == 0, (case, done.stdout, done.stderr)
                report = json.loads(done.stdout.split("DSPARK-METRICS: ")[1])
                if case == "off":
                    assert "accept_window" not in report
                else:
                    window = report["accept_window"]
                    if case == "good":
                        saved_window = window
                    if case == "crossing":
                        assert (window["committed"], window["passes"]) == (256, 51)
                    else:
                        assert (window["committed"], window["passes"], window["tau"]) == (252, 84, 3)
                        assert len(window["records"]) == (86 if case == "long" else 85)
            else:
                assert done.returncode != 0, (case, done.stdout, done.stderr)
            count += 1
        for case in ("compare", "summary_mutant", "record_mutant", "prompt_mutant", "role_mutant", "short_reference"):
            names = ("agent-edit-hints", "agent-edit-rename")
            prompts = [{"name": name, "ids": [128804, 128821]} for name in names]
            rows = [{"name": name, "prompt": 2, "decoded": 256, "ids": [1] * 256, "accept_window": saved_window} for name in names]
            reference = {
                "block": 5,
                "prompts": [{"name": name, "prompt": 2, "greedy": [1] * 256, "drafts": [[1] * 5 for _ in range(256)]} for name in names],
            }
            data = {
                "world": 4,
                "k": 5,
                "base": False,
                "ranks_agree": True,
                "target_top2_diagnostic": {"head": "unfused"},
                "runs": json.loads(json.dumps(rows)),
            }
            old_prompts = json.loads(json.dumps(prompts))
            if case == "summary_mutant":
                data["runs"][0]["accept_window"]["committed"] = 256
            elif case == "record_mutant":
                data["runs"][0]["accept_window"]["records"].pop(1)
            elif case == "prompt_mutant":
                old_prompts[0]["ids"].insert(0, 1)
            elif case == "role_mutant":
                data["base"] = True
            elif case == "short_reference":
                reference["prompts"][0]["greedy"].pop()
            args = []
            for key, value in {"result": data, "reference": reference, "prompts": prompts, "reference-prompts": old_prompts}.items():
                file = Path(temp) / f"{key}.json"
                file.write_text(json.dumps(value))
                args += [f"--{key}", str(file)]
            done = subprocess.run(
                [sys.executable, "-I", str(ROOT / "scripts/accept-window-compare.py"), *args], text=True, capture_output=True
            )
            if case == "compare":
                assert done.returncode == 0, done.stdout + done.stderr
                comparison = json.loads(done.stdout.split(": ", 1)[1])
                assert all(
                    r["mpk"]["tau"] == 3 and r["reference"] == {"committed": 252, "passes": 42, "tau": 6} and r["common_prefix"] == 256
                    for r in comparison["rows"]
                )
            else:
                assert done.returncode == 1 and "ACCEPT-WINDOW-COMPARE: FAIL" in done.stdout, (case, done.stdout, done.stderr)
            count += 1
    print(f"ACCEPT-WINDOW-CHECK: PASS {count} subprocess cases; synthetic results only")


if __name__ == "__main__":
    main()

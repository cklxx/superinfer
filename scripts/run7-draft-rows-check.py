"""CPU-only public-CLI regression for the run7 draft-row report; synthetic data only."""

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CLI = Path(__file__).with_name("run7-draft-rows.py")
NAMES = ["prose", "code", "math", "json", "chat-en", "chat-zh", "agent-edit-hints", "agent-edit-rename", "agent-fnmatch", "agent-shlex"]


def fixture(passes: int) -> dict:
    hist = [0] * 7
    hist[2] = 1
    hist[12 // passes] += passes
    return {
        "base": False,
        "k": 5,
        "world": 4,
        "ranks_agree": True,
        "runs": [
            {
                "name": name,
                "prompt": 2,
                "ids": list(range(12)),
                "decoded": 12,
                "decode_passes": passes,
                "passes": passes + 1,
                "prefill_passes": 1,
                "prefill_rows": 6,
                "hist": hist.copy(),
            }
            for name in NAMES
        ],
    }


def main() -> None:
    count = 0
    with tempfile.TemporaryDirectory(prefix="run7-draft-check-") as temp:
        root = Path(temp)
        (root / "prompts").mkdir()
        prompt = [{"name": name, "ids": [128804, 128821]} for name in NAMES]
        (root / "prompts/mixed.json").write_text(json.dumps(prompt))
        for mode in ("0-1", "1-1", "1-2", "0-2"):
            (root / f"skip-{mode}").mkdir()
        for case in (
            "good",
            "same_mode_ids",
            "same_mode_hist",
            "cross_mode",
            "missing_repeat",
            "duplicate",
            "missing_prompt",
            "wrong_k",
            "wrong_rows",
            "rank_disagreement",
            "trace",
            "counts",
            "zero",
            "history",
            "historical_counts",
        ):
            rows = {mode: fixture(4) for mode in ("0-1", "1-1", "1-2", "0-2")}
            baseline = fixture(6)
            old_prompts = copy.deepcopy(prompt)
            target = rows["0-2"]["runs"][0]
            if case == "same_mode_ids":
                target["ids"][0] = 100
            elif case == "same_mode_hist":
                target["hist"][3] -= 1
                target["hist"][4] += 1
            elif case == "cross_mode":
                for mode in ("1-1", "1-2"):
                    rows[mode]["runs"][0]["ids"][0] = 100
            elif case == "duplicate":
                rows["0-2"]["runs"].append(copy.deepcopy(target))
            elif case == "missing_prompt":
                rows["0-2"]["runs"].pop()
            elif case == "wrong_k":
                rows["0-2"]["k"] = 4
            elif case == "wrong_rows":
                target["prefill_rows"] = 8
            elif case == "rank_disagreement":
                rows["0-2"]["ranks_agree"] = False
            elif case == "trace":
                rows["0-2"]["target_top2_diagnostic"] = {}
            elif case == "counts":
                target["decode_passes"] = 5
            elif case == "zero":
                target["decode_passes"] = 0
            elif case == "history":
                old_prompts[0]["ids"].insert(0, 1)
            elif case == "historical_counts":
                baseline["runs"][0]["decode_passes"] = 0
            for mode, data in rows.items():
                path = root / f"skip-{mode}/result.json"
                path.write_text(json.dumps(data))
                if case == "missing_repeat" and mode == "0-2":
                    path.unlink()
            (root / "baseline.json").write_text(json.dumps(baseline))
            (root / "baseline-prompts.json").write_text(json.dumps(old_prompts))
            done = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(CLI),
                    "--run",
                    str(root),
                    "--baseline",
                    str(root / "baseline.json"),
                    "--baseline-prompts",
                    str(root / "baseline-prompts.json"),
                ],
                text=True,
                capture_output=True,
            )
            if case == "good":
                assert done.returncode == 0, done.stdout + done.stderr
                report = json.loads(done.stdout.split("PASS ", 1)[1])
                assert report["aggregate"]["run6"]["tau"] == 2
                assert report["aggregate"]["run7"]["tau"] == 3 and report["aggregate"]["delta_tau"] == 1
                assert len(report["per_prompt"]) == 10 and len(report["sources"]) == 7
                assert [(c["left"], c["right"]) for c in report["repeat_checks"]] == [
                    ("0-1", "0-2"),
                    ("1-1", "1-2"),
                    ("0-1", "1-1"),
                    ("0-2", "1-2"),
                ]
            else:
                assert done.returncode == 1 and "RUN7-DRAFT-ROWS: FAIL" in done.stdout, (case, done.stdout, done.stderr)
                if case in ("same_mode_ids", "same_mode_hist", "cross_mode"):
                    assert "repeat comparison" in done.stdout, done.stdout
            count += 1
    print(f"RUN7-DRAFT-ROWS-CHECK: PASS {count} subprocess cases; synthetic results only")


if __name__ == "__main__":
    main()

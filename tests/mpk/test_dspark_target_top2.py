"""Public CPU metrics replay of target top2 rank merging and committed-position checks."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def fixture() -> dict:
    return {
        "ids": [99, 98, 97, 1, 6],
        "prompt": 3,
        "hist": [0, 0, 1, 1, 0, 0, 0],
        "target_trace": {
            "vocab_size": 8,
            "shards": [
                {
                    "vocab": [0, 4],
                    "positions": [
                        {"position": 3, "ids": [1, 2], "values": [10, 9]},
                        {"position": 4, "ids": [0, 3], "values": [4, 3]},
                    ],
                },
                {
                    "vocab": [4, 8],
                    "positions": [
                        {"position": 3, "ids": [4, 6], "values": [10, 8]},
                        {"position": 4, "ids": [6, 7], "values": [8, 7.5]},
                    ],
                },
            ],
        },
    }


def replay(tmp_path: Path, data: dict, *args: str) -> subprocess.CompletedProcess:
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(data))
    return subprocess.run(
        [sys.executable, "-m", "superinfer.mpk.adapters.mirage.dspark_launch", "--metrics-json", str(path), *args],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("base", [False, True])
def test_global_top2_position_ties_and_margin(tmp_path: Path, base: bool) -> None:
    data = fixture()
    data["target_trace"]["shards"].reverse()  # rank arrival order must not decide exact ties
    done = replay(tmp_path, data, "--target-top2", *(["--base"] if base else []))
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads(done.stdout.split("DSPARK-METRICS: ")[1])
    assert result["target_top2"] == [
        {"position": 3, "decoded_index": 0, "token": 1, "ids": [1, 4], "values": [10, 10], "margin": 0},
        {"position": 4, "decoded_index": 1, "token": 6, "ids": [6, 7], "values": [8, 7.5], "margin": 0.5},
    ]
    assert result["decoded"] == 2
    assert result["tau"] == (1 if base else 2)


@pytest.mark.parametrize(
    "bad",
    [
        "missing_rank",
        "overlap",
        "position",
        "missing_position",
        "duplicate_id",
        "out_of_vocab",
        "nan",
        "unsorted",
        "wrong_commit",
        "missing_trace",
        "null_trace",
    ],
)
def test_incomplete_or_misaligned_trace_fails(tmp_path: Path, bad: str) -> None:
    data = fixture()
    trace = data["target_trace"]
    row = trace["shards"][0]["positions"][0]
    if bad == "missing_rank":
        trace["shards"].pop()
    elif bad == "overlap":
        trace["shards"][1]["vocab"][0] = 3
    elif bad == "position":
        row["position"] = 4
    elif bad == "missing_position":
        trace["shards"][0]["positions"].pop()
    elif bad == "duplicate_id":
        row["ids"] = [1, 1]
    elif bad == "out_of_vocab":
        row["ids"][1] = 5
    elif bad == "nan":
        row["values"][0] = float("nan")
    elif bad == "unsorted":
        row["values"] = [9, 10]
    elif bad == "wrong_commit":
        data["ids"][3] = 4
    elif bad == "null_trace":
        data["target_trace"] = None
    else:
        del data["target_trace"]
    done = replay(tmp_path, data, "--target-top2")
    assert done.returncode == 1
    assert "DSPARK-STEP: FAIL" in done.stdout
    assert "DSPARK-METRICS:" not in done.stdout


def test_default_does_not_read_or_emit_trace(tmp_path: Path) -> None:
    data = fixture()
    data["target_trace"] = None
    done = replay(tmp_path, data)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "target_top2" not in json.loads(done.stdout.split("DSPARK-METRICS: ")[1])

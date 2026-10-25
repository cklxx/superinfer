"""`lab/compare.py --rows serve,mpk,ref` and the MPK pass rule (`lab.rules._mpk_verdict`).

The runs are fabricated: `fake_s3_runs/fake_{serve,mpk,ref}.json` hold a summary and records each, written
into a run directory per test. serve has p95 20 ms, mpk 15 ms (ratio 0.75), identical output ids.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from lab import compare, rules
from lab import run as runner
from lab.backends import FakeBackend, KernelBackend, Refused, ServeBackend
from lab.config import REPO, load

from ._support import clean_git, config_dict, shipped, write_config

FAKES = Path(__file__).parent / "fake_s3_runs"
LABELS = ("name", "experiment", "hypothesis", "decision", "source")


def fake(row: str) -> dict:
    return json.loads((FAKES / f"fake_{row}.json").read_text())


def write_run(tmp_path: Path, row: str, run: dict | None = None) -> Path:
    run = run or fake(row)
    path = tmp_path / f"fake_{row}"
    path.mkdir()
    (path / runner.SUMMARY).write_text(json.dumps(run["summary"]))
    (path / runner.RECORDS).write_text("".join(json.dumps(r) + "\n" for r in run["records"]))
    return path


def with_p95(row: str, p95: float) -> dict:
    run = fake(row)
    next(e for e in run["summary"]["evaluations"] if e["metric"] == "itl_p95_ms")["value"] = p95
    return run


def rows(tmp_path: Path, names: str = "serve,mpk,ref", **runs: dict) -> tuple[int, str]:
    paths = [str(write_run(tmp_path, n, runs.get(n))) for n in names.split(",")]
    out = io.StringIO()
    return compare.main(["--rows", names, *paths], stdout=out), out.getvalue()


# ---- the table -----------------------------------------------------------------------------------------


def test_three_rows_one_number_per_metric_per_run_and_keep(tmp_path):
    code, out = rows(tmp_path)
    assert code == 0
    table = [line for line in out.splitlines() if line.startswith("| ")]
    assert table[0].startswith("| row | engine | median(ttft_ms) | median(itl_p50_ms) | median(itl_p95_ms) | "
                               "median(accepted_tok_s) | max(peak_hbm_bytes) |")
    assert [line.split(" | ")[0:2] for line in table[1:]] == [["| serve", "deepinfer"], ["| mpk", "mpk"], ["| ref", "reference"]]
    assert "| mpk | mpk | 110 | 13 | 15 | 75 | 8e+10 |" in out
    assert out.splitlines()[-1].startswith("MPK: KEEP (p95 ratio 0.750 <= 0.80, first 32 token ids identical in 5 of 5")


def test_ref_row_is_optional_and_order_follows_rows(tmp_path):
    code, out = rows(tmp_path, "mpk,serve")
    assert code == 0 and "MPK: KEEP" in out
    table = [line for line in out.splitlines() if line.startswith("| ")]
    assert table[1].startswith("| mpk |") and table[2].startswith("| serve |")


# ---- the pass rule: two states -------------------------------------------------------------------------


@pytest.mark.parametrize("p95,verdict", [(16.0, "KEEP"), (16.000001, "STOP"), (17.0, "STOP"), (20.0, "STOP"), (25.0, "STOP")])
def test_p95_ratio_threshold(tmp_path, p95, verdict):
    code, out = rows(tmp_path, mpk=with_p95("mpk", p95))
    assert out.splitlines()[-1].startswith(f"MPK: {verdict} ")
    assert code == (0 if verdict == "KEEP" else 1)


@pytest.mark.parametrize("position,verdict", [(0, "STOP"), (31, "STOP"), (32, "KEEP"), (47, "KEEP")])
def test_token_ids_identical_for_the_first_32(tmp_path, position, verdict):
    mpk = fake("mpk")
    mpk["records"][3]["detail"]["output_ids"][position] += 1
    code, out = rows(tmp_path, mpk=mpk)
    assert out.splitlines()[-1].startswith(f"MPK: {verdict} ")
    if verdict == "STOP":
        assert "first 32 token ids identical in 4 of 5 requests" in out


def test_fast_but_wrong_tokens_is_stop(tmp_path):
    mpk = with_p95("mpk", 5.0)
    mpk["records"][0]["detail"]["output_ids"][0] += 1
    assert rows(tmp_path, mpk=mpk)[0] == 1


def test_missing_values_or_requests_are_stop_not_a_third_state():
    serve, mpk = fake("serve")["records"], fake("mpk")["records"]
    cases = [
        (20.0, None, serve, mpk),  # no p95
        (20.0, float("nan"), serve, mpk),
        (20.0, 15.0, serve, mpk[:4]),  # an mpk request failed
        (20.0, 15.0, serve, []),
        (20.0, 15.0, serve, [r | {"detail": {}} for r in mpk]),  # no ids
        (20.0, 15.0, serve, [r | {"detail": {"output_ids": r["detail"]["output_ids"][:31]}} for r in mpk]),
    ]
    for p95_serve, p95_mpk, a, b in cases:
        assert rules._mpk_verdict(p95_serve, p95_mpk, a, b)["verdict"] == rules._STOP
    assert {rules._mpk_verdict(20.0, p, serve, mpk)["verdict"] for p in (1.0, 16.0, 16.5, 40.0)} == {rules._KEEP, rules._STOP}


# ---- refusals ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("row,field,value,label", [
    ("mpk", "load", {"repetitions": 6}, "load differs"),
    ("ref", "load", {"sweep": {"batch_sizes": [1], "input_lengths": [1024], "output_lengths": [256]}}, "load differs"),
    ("mpk", "model_revision", "other-revision", "model revision differs"),
    ("ref", "driver", "other-driver", "driver differs"),
])
def test_refuses_runs_that_differ_and_names_the_field(tmp_path, row, field, value, label):
    run = fake(row)
    run["summary"][field] = run["summary"][field] | value if isinstance(value, dict) else value
    code, out = rows(tmp_path, **{row: run})
    assert code == 3 and out.startswith(f"REFUSED: {label}: serve ")
    assert repr(run["summary"][field]) in out


@pytest.mark.parametrize("field", ["model_revision", "driver", "load"])
def test_refuses_a_run_that_records_no_value(tmp_path, field):
    run = fake("mpk")
    run["summary"][field] = None
    code, out = rows(tmp_path, mpk=run)
    assert code == 3 and "records none" in out


def test_refuses_serve_and_mpk_from_two_nodes(tmp_path):
    run = fake("mpk")
    run["summary"]["node"] = "other-node"
    code, out = rows(tmp_path, mpk=run)
    assert code == 3 and out.startswith("REFUSED: node differs")


@pytest.mark.parametrize("names,runs,message", [
    ("serve,ref", {}, "serve and mpk required"),
    ("serve,mpk,mpk", {}, "each row once"),
    ("serve,mpk,vllm", {}, "unknown row 'vllm'"),
    ("serve,mpk", {"mpk": fake("serve")}, "row mpk needs engine 'mpk'"),
    ("serve,mpk,ref", {"ref": fake("mpk")}, "row ref is the vLLM/SGLang reference"),
])
def test_refuses_bad_rows(tmp_path, names, runs, message):
    paths = []
    for i, name in enumerate(names.split(",")):  # a directory each: a row may repeat
        (tmp_path / str(i)).mkdir()
        paths.append(str(write_run(tmp_path / str(i), name if name in compare._ROWS else "ref", runs.get(name))))
    out = io.StringIO()
    assert compare.main(["--rows", names, *paths], stdout=out) == 3
    assert message in out.getvalue()


def test_refuses_a_row_count_that_does_not_match_the_runs(tmp_path):
    out = io.StringIO()
    assert compare.main(["--rows", "serve,mpk,ref", str(write_run(tmp_path, "serve")), str(write_run(tmp_path, "mpk"))],
                        stdout=out) == 3
    assert "names 3 rows but 2 run directories" in out.getvalue()


# ---- the configs and the pipeline ----------------------------------------------------------------------


@pytest.mark.parametrize("candidate,baseline", [("s3_mpk", "s3_serve"), ("m1_mpk", "m1_gemm")])
def test_mpk_configs_differ_from_their_baseline_only_in_engine(candidate, baseline):
    a, b = config_dict(candidate), config_dict(baseline)
    assert a.pop("engine") == "mpk" and b.pop("engine", "deepinfer") == "deepinfer"
    for label in LABELS:
        a.pop(label), b.pop(label)
    assert a == b
    assert runner._load(load(shipped(candidate))) == runner._load(load(shipped(baseline)))


def test_s3_load_is_the_fixed_load():
    s3 = load(shipped("s3_mpk"))
    assert s3.sweep == {"batch_sizes": (1,), "input_lengths": (2048,), "output_lengths": (256,)}
    assert s3.request == {"speculation": {"draft_tokens": 0}}  # DSpark off
    assert s3.model_revision == load(shipped("s3_serve")).model_revision is not None


def test_dry_runs_of_both_configs_compare_end_to_end(tmp_path):
    paths = [runner.run_experiment(load(shipped(c)), FakeBackend(), tmp_path, git=clean_git)[0] for c in ("s3_serve", "s3_mpk")]
    result = compare._compare_rows(["serve", "mpk"], paths)
    assert [r["engine"] for r in result["rows"]] == ["deepinfer", "mpk"]
    assert all(len(r["values"]) == 5 and None not in r["values"].values() for r in result["rows"])
    # The fake backend gives both engines the same latency model and ids: identical, but no 20% gain.
    assert result["verdict"]["identical"] == 5 and result["verdict"]["verdict"] == rules._STOP


def test_m1_runs_of_two_engines_compare_rule_by_rule(tmp_path):
    paths = [runner.run_experiment(load(shipped(c)), FakeBackend(), tmp_path, git=clean_git)[0] for c in ("m1_gemm", "m1_mpk")]
    [block] = compare.compare_runs(paths)
    assert any("engine deepinfer vs mpk" in n for n in block["notes"])
    with pytest.raises(compare.RunError, match="is experiment"):
        compare.compare_runs([paths[0], runner.run_experiment(load(shipped("m3_indexer")), FakeBackend(), tmp_path, git=clean_git)[0]])


def test_cli_dry_run_of_s3_mpk_prints_the_five_metrics(tmp_path):
    proc = subprocess.run([sys.executable, str(REPO / "lab" / "run.py"), str(shipped("s3_mpk")), "--dry-run", "--allow-dirty",
                           "--out", str(tmp_path)], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "engine mpk" in proc.stdout and "SYNTHETIC" in proc.stdout
    for rule in load(shipped("s3_mpk")).rules:
        assert f"{rule.aggregate}({rule.metric})" in proc.stdout
    assert len(load(shipped("s3_mpk")).rules) == 5


def test_backends_refuse_another_engine(tmp_path):
    from fastapi.testclient import TestClient

    from superinfer.engine.stub import StubEngine
    from superinfer.models.registry import ModelFamily, spec_for
    from superinfer.models.tokenizer import ByteTokenizer
    from superinfer.server.app import create_app

    with pytest.raises(Refused, match="engine mpk"):
        KernelBackend(device="cpu").open(load(shipped("m1_mpk")))
    app = create_app(StubEngine(model_id="stub-model", max_model_len=64), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
    with TestClient(app) as client, pytest.raises(Refused, match="reports engine 'stub'; s3_mpk measures engine 'mpk'"):
        ServeBackend("http://testserver", client=client).open(load(write_config(tmp_path, "s3_mpk")))


def test_compare_rows_script_runs(tmp_path):
    paths = [str(write_run(tmp_path, n)) for n in ("serve", "mpk", "ref")]
    proc = subprocess.run([sys.executable, str(REPO / "lab" / "compare.py"), "--rows", "serve,mpk,ref", *paths],
                          cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MPK: KEEP" in proc.stdout


def test_fixtures_are_one_run_per_row():
    runs = {row: fake(row) for row in ("serve", "mpk", "ref")}
    assert {row: r["summary"]["engine"] for row, r in runs.items()} == {"serve": "deepinfer", "mpk": "mpk", "ref": "reference"}
    assert runs["serve"]["summary"]["load"] == runs["mpk"]["summary"]["load"] == runs["ref"]["summary"]["load"]

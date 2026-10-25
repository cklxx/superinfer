"""The lab CLIs compare serving rows and preserve the MPK engine boundary."""

from __future__ import annotations

import io
import json
import math
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from lab import compare
from lab.backends import Refused, ServeBackend
from lab.config import load

pytestmark = pytest.mark.portable  # CR-MPKRT-2: needs no device runtime adapter

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "lab" / "configs"
SYNTHETIC_RUNS = Path(__file__).parent / "synthetic_s3_runs"
METRICS = ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "accepted_tok_s", "peak_hbm_bytes")


@contextmanager
def case(name):
    try:
        yield
    except (Exception, pytest.fail.Exception) as exc:
        exc.add_note(f"comparison case: {name}")
        raise


def synthetic(row: str) -> dict:
    return json.loads((SYNTHETIC_RUNS / f"synthetic_{row}.json").read_text())


def write_run(path: Path, row: str, run: dict | None = None) -> Path:
    run = synthetic(row) if run is None else run
    path.mkdir(parents=True)
    (path / "summary.json").write_text(json.dumps(run["summary"]))
    (path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in run["records"]))
    return path


def with_p95(p95: float | None) -> dict:
    run = synthetic("mpk")
    next(e for e in run["summary"]["evaluations"] if e["metric"] == "itl_p95_ms")["value"] = p95
    return run


def rows(tmp_path: Path, names: str = "serve,mpk,ref", **runs: dict) -> tuple[int, str]:
    paths = [str(write_run(tmp_path / str(i), name if name in ("serve", "mpk", "ref") else "ref", runs.get(name)))
             for i, name in enumerate(names.split(","))]
    out = io.StringIO()
    return compare.main(["--rows", names, *paths], stdout=out), out.getvalue()


def test_rows_cli_metrics_order_and_mpk_verdicts(tmp_path, lab_cli):
    for names in ("serve,mpk,ref", "mpk,serve"):
        with case(f"row order {names}"):
            code, out = rows(tmp_path / names, names)
            assert code == 0, out
            table = [line for line in out.splitlines() if line.startswith("| ")]
            assert table[0].startswith("| row | engine | median(ttft_ms) | median(itl_p50_ms) | median(itl_p95_ms) | "
                                       "median(accepted_tok_s) | max(peak_hbm_bytes) |")
            engines = {"serve": "deepinfer", "mpk": "mpk", "ref": "reference"}
            assert [line.split(" | ")[:2] for line in table[1:]] == [
                [f"| {name}", engines[name]] for name in names.split(",")]
            assert "| mpk | mpk | 110 | 13 | 15 | 75 | 8e+10 |" in out
            assert out.splitlines()[-1].startswith(
                "MPK: KEEP (p95 ratio 0.750 <= 0.80, first 32 token ids identical in 5 of 5")

    for p95, verdict in ((1.0, "KEEP"), (16.0, "KEEP"), (16.000001, "STOP"), (16.5, "STOP"),
                         (17.0, "STOP"), (20.0, "STOP"), (25.0, "STOP"), (40.0, "STOP")):
        with case(f"p95 {p95}"):
            code, out = rows(tmp_path / f"p95-{p95}", mpk=with_p95(p95))
            assert out.splitlines()[-1].startswith(f"MPK: {verdict} "), out
            assert code == (0 if verdict == "KEEP" else 1), out

    for position, verdict in ((0, "STOP"), (31, "STOP"), (32, "KEEP"), (47, "KEEP")):
        with case(f"token mismatch at {position}"):
            mpk = synthetic("mpk")
            mpk["records"][3]["detail"]["output_ids"][position] += 1
            code, out = rows(tmp_path / f"token-{position}", mpk=mpk)
            assert out.splitlines()[-1].startswith(f"MPK: {verdict} "), out
            assert code == (0 if verdict == "KEEP" else 1), out
            if verdict == "STOP":
                assert "first 32 token ids identical in 4 of 5 requests" in out

    missing = with_p95(None)
    nonfinite = with_p95(float("nan"))
    incomplete, empty, no_ids, short_ids = (synthetic("mpk") for _ in range(4))
    incomplete["records"] = incomplete["records"][:4]
    empty["records"] = []
    for record in no_ids["records"]:
        record["detail"] = {}
    for record in short_ids["records"]:
        record["detail"]["output_ids"] = record["detail"]["output_ids"][:31]
    fast_wrong = with_p95(5.0)
    fast_wrong["records"][0]["detail"]["output_ids"][0] += 1
    for name, mpk in (("missing-p95", missing), ("nan-p95", nonfinite), ("missing-request", incomplete),
                      ("no-requests", empty), ("no-token-ids", no_ids), ("short-token-ids", short_ids),
                      ("fast-wrong-tokens", fast_wrong)):
        with case(name):
            code, out = rows(tmp_path / name, mpk=mpk)
            assert code == 1 and out.splitlines()[-1].startswith("MPK: STOP "), out

    paths = [write_run(tmp_path / "script" / row, row) for row in ("serve", "mpk", "ref")]
    result = lab_cli("compare", "--rows", "serve,mpk,ref", *paths)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MPK: KEEP" in result.stdout


def test_rows_cli_refuses_incompatible_or_invalid_runs(tmp_path):
    for row, field, value, label in (
        ("mpk", "load", {"repetitions": 6}, "load differs"),
        ("ref", "load", {"sweep": {"batch_sizes": [1], "input_lengths": [1024], "output_lengths": [256]}}, "load differs"),
        ("mpk", "model_revision", "other-revision", "model revision differs"),
        ("ref", "driver", "other-driver", "driver differs"),
        ("mpk", "node", "other-node", "node differs"),
    ):
        with case(f"mismatched {row} {field}"):
            run = synthetic(row)
            run["summary"][field] = run["summary"][field] | value if isinstance(value, dict) else value
            code, out = rows(tmp_path / f"{row}-{field}", **{row: run})
            assert code == 3 and out.startswith(f"REFUSED: {label}: serve "), out
            assert repr(run["summary"][field]) in out

    for field in ("model_revision", "driver", "load"):
        with case(f"missing {field}"):
            run = synthetic("mpk")
            run["summary"][field] = None
            code, out = rows(tmp_path / f"missing-{field}", mpk=run)
            assert code == 3 and "records none" in out, out

    for names, runs, message in (
        ("serve,ref", {}, "serve and mpk required"),
        ("serve,mpk,mpk", {}, "each row once"),
        ("serve,mpk,vllm", {}, "unknown row 'vllm'"),
        ("serve,mpk", {"mpk": synthetic("serve")}, "row mpk needs engine 'mpk'"),
        ("serve,mpk,ref", {"ref": synthetic("mpk")}, "row ref is the vLLM/SGLang reference"),
    ):
        with case(f"invalid rows {names}: {message}"):
            code, out = rows(tmp_path / names, names, **runs)
            assert code == 3 and message in out, out

    paths = [str(write_run(tmp_path / "count" / row, row)) for row in ("serve", "mpk")]
    out = io.StringIO()
    assert compare.main(["--rows", "serve,mpk,ref", *paths], stdout=out) == 3
    assert "names 3 rows but 2 run directories" in out.getvalue()


def test_mpk_configs_run_and_compare_through_public_boundaries(tmp_path, lab_cli, experiment_run):
    paths = {}
    summaries = {}
    for candidate, baseline in (("s3_mpk", "s3_serve"), ("m1_mpk", "m1_gemm")):
        with case(f"equivalent config loads {baseline}/{candidate}"):
            configs = []
            for name, engine in ((baseline, "deepinfer"), (candidate, "mpk")):
                result, paths[name] = experiment_run(name)
                assert f"engine {engine}" in result.stdout and "SYNTHETIC" in result.stdout
                if name == "s3_mpk":
                    for metric in METRICS:
                        aggregate = "max" if metric == "peak_hbm_bytes" else "median"
                        assert f"{aggregate}({metric})" in result.stdout, metric
                summaries[name] = json.loads((paths[name] / "summary.json").read_text())
                assert summaries[name]["engine"] == engine
                config = yaml.safe_load((paths[name] / "config.yaml").read_text())
                assert config.pop("engine", "deepinfer") == engine
                for label in ("name", "experiment", "hypothesis", "decision", "source"):
                    config.pop(label)
                configs.append(config)
            assert configs[0] == configs[1]
            assert summaries[baseline]["load"] == summaries[candidate]["load"]

    s3 = summaries["s3_mpk"]
    assert s3["load"]["sweep"] == {"batch_sizes": [1], "input_lengths": [2048], "output_lengths": [256]}
    assert s3["load"]["request"] == {"speculation": {"draft_tokens": 0}}
    assert s3["model_revision"] == summaries["s3_serve"]["model_revision"] is not None
    result = lab_cli("compare", "--rows", "serve,mpk", paths["s3_serve"], paths["s3_mpk"])
    assert result.returncode == 1, result.stdout + result.stderr
    for row, engine in (("serve", "deepinfer"), ("mpk", "mpk")):
        with case(f"synthetic {row} metrics"):
            line = next(line for line in result.stdout.splitlines() if line.startswith(f"| {row} | {engine} |"))
            values = line.split(" | ")[2:-1]
            assert len(values) == len(METRICS) and all(math.isfinite(float(value)) for value in values)
    # The same synthetic latency model and token ids do not supply the required 20% gain.
    assert "MPK: STOP (p95 ratio " in result.stdout and " > 0.80;" in result.stdout
    records = [json.loads(line) for line in (paths["s3_serve"] / "records.jsonl").read_text().splitlines()]
    mpk_records = [json.loads(line) for line in (paths["s3_mpk"] / "records.jsonl").read_text().splitlines()]
    measured = [r for r in records if r["repetition"] is not None]
    mpk_measured = [r for r in mpk_records if r["repetition"] is not None]
    assert len(measured) == len(mpk_measured) == 5
    assert [r["detail"]["output_ids"][:32] for r in measured] == [r["detail"]["output_ids"][:32] for r in mpk_measured]
    for metric in METRICS:
        assert metric in result.stdout, metric

    result = lab_cli("compare", paths["m1_gemm"], paths["m1_mpk"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "engine deepinfer vs mpk" in result.stdout
    _, other = experiment_run("m3_indexer")
    result = lab_cli("compare", paths["m1_gemm"], other)
    assert result.returncode == 3 and "is experiment" in result.stdout, result.stdout + result.stderr

    result = lab_cli("run", CONFIGS / "m1_mpk.yaml", "--backend", "cpu", "--allow-dirty", "--out", tmp_path / "refused")
    assert result.returncode == 3 and "engine mpk" in result.stdout, result.stdout + result.stderr

    from fastapi.testclient import TestClient

    from superinfer.engine.stub import StubEngine
    from superinfer.models.registry import ModelFamily, spec_for
    from superinfer.models.tokenizer import ByteTokenizer
    from superinfer.server.app import create_app

    app = create_app(StubEngine(model_id="stub-model", max_model_len=64), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
    with TestClient(app) as client, pytest.raises(Refused, match="reports engine 'stub'; s3_mpk measures engine 'mpk'"):
        ServeBackend("http://testserver", client=client).open(load(CONFIGS / "s3_mpk.yaml"))

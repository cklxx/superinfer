"""Run logs from outside: the writer's files, and lab/compare.py --rows deepinfer,mpk refusing unequal runs."""

import json

import pytest

from superinfer.logs.run_log import RunLog, SchemaError, read_run

MODEL = {"path": "/m", "revision": "rev-a", "config_sha256": "c" * 64}
COMMIT = {"sha": "a" * 40, "dirty": False}
LOAD = {"config_sha256": "l" * 64, "batch": 1, "input_len": 2048, "output_len": 256, "repetitions": 5, "seed": 0}
H200 = {"name": "NVIDIA H200", "cc": "9.0", "count": 1}


def write_run(root, engine, *, tokens=(7, 8, 9), summary=None, runtime=None, device=H200, **run):
    facts = {"model": MODEL, "commit": COMMIT, "load": LOAD} | run
    with RunLog(root / engine) as log:
        log.run(engine=engine, runtime=runtime or ("mirage" if engine == "mpk" else "deepinfer"), device=device, **facts)
        for i, token in enumerate(tokens):
            log.step(request_id="m0", step=i, token_id=token, latency_us=None, hbm_bytes=None)
        log.summary(**(summary or dict.fromkeys(("ttft_ms", "itl_p50_ms", "itl_p95_ms", "tok_s", "peak_hbm_bytes"))))
    return log.dir


def test_writer_rotates_timestamps_every_record_and_refuses_off_schema(tmp_path):
    with RunLog(tmp_path / "mpk-run", max_bytes=200) as log:
        log.run(model=MODEL, commit=COMMIT, engine="mpk", runtime="fake", load=LOAD, device="cpu")
        for i in range(20):
            log.step(request_id="m0", step=i, token_id=i, latency_us=None, hbm_bytes=None)
        with pytest.raises(SchemaError, match="'itl_p50_ms' is a required property"):
            log.write("summary", ttft_ms=1.0)
        with pytest.raises(SchemaError, match="unknown record type"):
            log.write("note")
    rotated = len(list(log.dir.glob("run.*.jsonl")))
    files = [log.dir / "run.jsonl", *(log.dir / f"run.{i}.jsonl" for i in range(1, rotated + 1))]
    assert rotated >= 1 and all(f.is_file() for f in files)
    records = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    assert len(records) == 21 and all(r["time"].endswith("Z") for r in records)
    assert [s["token_id"] for s in read_run(log.dir)["steps"]] == list(range(20))
    files[0].write_text(files[0].read_text().replace('"time": ', '"when": ', 1))
    with pytest.raises(SchemaError, match="'time' is a required property"):
        read_run(log.dir)


@pytest.mark.parametrize("field, change", [
    ("model.revision", {"model": MODEL | {"revision": "rev-b"}}),
    ("model.config_sha256", {"model": MODEL | {"config_sha256": "d" * 64}}),
    ("load.input_len", {"load": LOAD | {"input_len": 4096}}),
    ("commit.sha", {"commit": COMMIT | {"sha": "b" * 40}}),
    ("commit.dirty", {"commit": COMMIT | {"dirty": True}}),
])
def test_compare_refuses_runs_that_differ_and_names_the_field(lab_cli, tmp_path, field, change):
    deepinfer = write_run(tmp_path, "deepinfer")
    mpk = write_run(tmp_path, "mpk", **change)
    result = lab_cli("compare", "--rows", "deepinfer,mpk,ref", deepinfer, mpk, "pending")
    assert result.returncode == 3, result.stdout + result.stderr
    assert result.stdout.startswith(f"REFUSED: {field}")


def test_compare_prints_pending_device_for_fake_and_null_cells(lab_cli, tmp_path):
    deepinfer = write_run(tmp_path, "deepinfer", summary={"ttft_ms": 40.0, "itl_p50_ms": 4.0, "itl_p95_ms": 5.0,
                                                          "tok_s": 220.0, "peak_hbm_bytes": None})
    mpk = write_run(tmp_path, "mpk", tokens=(7, 6, 9), runtime="fake", device="cpu",
                    summary={"ttft_ms": 1.0, "itl_p50_ms": 1.0, "itl_p95_ms": 1.0, "tok_s": 1.0, "peak_hbm_bytes": 1.0})
    result = lab_cli("compare", "--rows", "serve,mpk,ref", deepinfer, mpk, "pending")
    assert result.returncode == 0, result.stdout + result.stderr
    table = {line.split(" | ")[0].strip("| "): line for line in result.stdout.splitlines() if line.startswith("| ")}
    assert "| 40 | 4 | 5 | 220 | pending device |" in table["deepinfer"]
    assert table["mpk"].count("pending device") == 5 and table["ref"].count("pending device") == 5
    assert "m0: first diff at 1: 8 vs 6" in result.stdout
    assert result.stdout.rstrip().endswith("VERDICT: pending device")


def test_ref_backend_measures_an_openai_server_and_compare_prints_its_row(lab_cli, tmp_path):
    import socket
    import subprocess
    import sys
    import time
    import urllib.request

    from tests.server.lab.conftest import ROOT

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "superinfer.server", "--engine", "stub", "--port", str(port)],
                              cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        result = lab_cli("run", ROOT / "lab" / "configs" / "s3_serve.yaml", "--backend", "ref", "--url",
                         f"http://127.0.0.1:{port}", "--allow-dirty", "--out", tmp_path / "lab")
    finally:
        server.terminate()
        server.wait(timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    lab = next((tmp_path / "lab").iterdir())
    collect = subprocess.run([sys.executable, "-m", "superinfer.logs.run_log", "collect", tmp_path / "ref", "--engine", "ref",
                              "--runtime", "external", "--lab", lab, "--not-run"], cwd=ROOT, capture_output=True, text=True)
    assert collect.returncode == 0, collect.stderr
    run = read_run(tmp_path / "ref")
    assert (run["run"]["engine"], run["run"]["runtime"], run["run"]["commit"]["sha"]) == ("ref", "external", "unknown")
    assert len(run["steps"]) == 5 * 256 and run["summary"]["ttft_ms"] is not None
    result = lab_cli("compare", "--rows", "deepinfer,mpk,ref", "pending", "pending", tmp_path / "ref")
    assert result.returncode == 0, result.stdout + result.stderr
    ref_row = next(line for line in result.stdout.splitlines() if line.startswith("| ref |"))
    assert "| external | cpu |" in ref_row and ref_row.count("pending device") == 5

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


@pytest.mark.portable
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


@pytest.mark.portable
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


@pytest.mark.portable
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


@pytest.mark.portable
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


@pytest.mark.portable
def test_optimise_top_ranks_only_device_timings_and_judge_keeps_only_faster_identical_runs(tmp_path):
    import subprocess
    import sys

    from tests.server.lab.conftest import ROOT

    def optimise(*arguments):
        return subprocess.run([sys.executable, str(ROOT / "lab" / "optimise.py"), *map(str, arguments)],
                              cwd=tmp_path, capture_output=True, text=True, timeout=60)

    def timed_run(name, *, runtime, device, p95, tokens=(7, 8, 9), total_us=(None, None, None),
                  ops=("attend_split", "experts_w13", "attn_norm")):
        summary = {"ttft_ms": 40.0, "itl_p50_ms": 4.0, "itl_p95_ms": p95, "tok_s": 200.0, "peak_hbm_bytes": 1e9}
        directory = write_run(tmp_path / name, "mpk", runtime=runtime, device=device, tokens=tokens, summary=summary)
        with RunLog(directory) as log:  # the shape of an mpk_kernels event: a plan op per record
            for role, op, kernel, us in zip(("attn", "moe", "attn"), ops, ("v41_sm90_sparse_mla_split", None, "rmsnorm_hopper"),
                                            total_us, strict=True):
                log.kernel(role=role, op=op, kernel=kernel, launches=10, total_us=us)
        return directory

    fake = timed_run("fake", runtime="fake", device="cpu", p95=5.0)
    result = optimise("top", fake)
    assert result.returncode == 0 and "pending device (fake runtime or cpu): no ranking" in result.stdout
    untimed = timed_run("untimed", runtime="mirage", device=H200, p95=5.0)
    assert "pending device (total_us is null)" in optimise("top", untimed).stdout
    before = timed_run("before", runtime="mirage", device=H200, p95=5.0, total_us=(300.0, 900.0, 20.0))
    rows = [line for line in optimise("top", before).stdout.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert [row.split(" | ")[1] for row in rows] == ["moe", "attention", "attn_norm"]  # attend_split ranks as attention
    assert "m_grouped_fp8_fp4_gemm_nt_contiguous" in rows[0] and "flashinfer_mla_sparse_sm90" in rows[1]
    assert rows[2].endswith("| no matrix role |")
    unknown = timed_run("unknown", runtime="mirage", device=H200, p95=5.0, ops=("attend_split", "experts_w13", "new_op"))
    result = optimise("top", unknown)
    assert result.returncode == 3 and "'new_op' is not in lab/optimise.py OP_ROLES" in result.stdout
    from lab.optimise import OP_ROLES  # §10 I-7 covers every op of the full fixture plan
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    plan = build_v41_graph(json.loads((ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json").read_text()),
                           seq_len=2048, max_new=256)
    assert {op.name for op in plan.ops} == set(OP_ROLES)

    ledger = tmp_path / "ledger.jsonl"
    faster = timed_run("faster", runtime="mirage", device=H200, p95=4.0, total_us=(300.0, 700.0, 20.0))
    result = optimise("judge", before, faster, "--ledger", ledger)
    assert result.returncode == 0 and "JUDGE: KEEP" in result.stdout
    drifted = timed_run("drifted", runtime="mirage", device=H200, p95=3.0, tokens=(7, 6, 9), total_us=(1.0, 1.0, 1.0))
    result = optimise("judge", before, drifted, "--ledger", ledger)
    assert result.returncode == 1 and "JUDGE: REVERT (first 32 token ids differ" in result.stdout
    assert optimise("judge", before, fake, "--ledger", ledger).returncode == 2
    other_load = write_run(tmp_path / "other", "mpk", load=LOAD | {"input_len": 4096})
    result = optimise("judge", before, other_load, "--ledger", ledger)
    assert result.returncode == 3 and result.stdout.startswith("REFUSED: load.input_len differs")
    assert [json.loads(line)["verdict"] for line in ledger.read_text().splitlines()] == ["KEEP", "REVERT", "pending device"]


def test_run_script_refuses_what_the_ledger_stop_rules_forbid_and_books_every_run(tmp_path):
    import subprocess

    from tests.server.lab.conftest import ROOT

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    text = (ROOT / "scripts" / "run-v41-mpk.sh").read_text()  # the smoke needs a device: check its command and pass rule
    smoke = text[text.index("smoke() {"):text.index("\n}\n", text.index("smoke() {"))]
    assert 'CUDA_VISIBLE_DEVICES=0 timeout 5m "$PY" -m superinfer.mpk.adapters.mirage.wire --smoke "$model" --tokens 8' in smoke
    assert all(line in smoke for line in ("^SMOKE runtime mirage$", "^SMOKE PASS$", "^SMOKE launches 2"))

    def script(ledger_rows, *arguments):
        (tmp_path / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ledger_rows))
        return subprocess.run(["bash", str(ROOT / "scripts" / "run-v41-mpk.sh"), *arguments], cwd=ROOT,
                              env={**__import__("os").environ, "RUNS": str(tmp_path)}, capture_output=True, text=True,
                              timeout=120)

    smoke = [{"kind": "smoke", "stamp": f"s{i}", "commit": head, "verdict": "FAIL",
              "failure": f"superinfer: no SM90 task at 2026-10-25T0{i}:00:00Z"} for i in (1, 2)]
    full = [{"kind": "full", "stamp": "f1", "commit": head, "verdict": "FAIL", "failed_step": "mpk",
             "failure": "superinfer: MPK V4.1: checkpoint tensor is F8_E4M3", "before_health": True}]
    judged = [{"kind": "judge", "stamp": f"j{i}", "commit": head, "verdict": "REVERT"} for i in (1, 2)]
    for rows, arguments, rule in ((smoke, ["--smoke"], "(a)"), (full, ["/nonexistent"], "(b)"),
                                  (full, ["/nonexistent", "--after-fix", head], "(b)"), (judged, ["/nonexistent"], "(c)")):
        result = script(rows, *arguments)
        assert result.returncode == 3, result.stdout + result.stderr
        assert result.stdout.startswith(f"REFUSED: stop rule {rule}")
        assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == len(rows)  # a refusal spends nothing
    result = script(judged[:1], "/nonexistent")
    assert result.returncode == 1, result.stdout + result.stderr
    booked = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[-1])
    assert {k: booked[k] for k in ("kind", "verdict", "failed_step", "gpu_min")} == {
        "kind": "full", "verdict": "FAIL", "failed_step": "preflight", "gpu_min": 0.0}
    assert booked["failure"] and booked["failure"] in result.stdout  # the step's last line: no config.json, or a dirty tree

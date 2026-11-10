# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU integration: real producers feed the AA scorecard.

Runs the real suite runner, replay client and sweep cell writer against
local fake endpoints, then scores their actual output files. Hand-built
fixtures cannot catch producer/consumer format drift.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "tools/benchsuite"
PLAN_PATH = ROOT / "tools/sweep/plan.json"
REFERENCE = BENCH / "data/aa-reference/deepseek-v4.1-flash-1017.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scorecard = _load("it_aa_scorecard", BENCH / "aa_scorecard.py")
run_suite = _load("it_run_suite", BENCH / "run_suite.py")
run_suite_tests = _load("it_run_suite_tests", BENCH / "test_run_suite.py")
replay_tests = _load("it_replay_tests", BENCH / "test_replay_traces.py")
run_plan = _load("it_run_plan", ROOT / "tools/sweep/run_plan.py")


def _write_suite_datasets(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    tasks = {
        "math": [
            {"id": f"math-{index}", "prompt": "1+1?", "reference": "2"}
            for index in range(2)
        ],
        "science": [
            {"id": f"science-{index}", "prompt": "2+2?", "reference": "2"}
            for index in range(2)
        ],
    }
    for name, rows in tasks.items():
        (root / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
    suite = {
        "repeats": 1,
        "workloads": [
            {
                "name": name,
                "dataset": f"{name}.jsonl",
                "scorer": "numeric-match",
                "tasks": 2,
            }
            for name in ("math", "science")
        ],
    }
    path = root / "suite.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    return path


def _run_suite_producer(run_dir: Path, monkeypatch, ttft_delay: float) -> None:
    root = run_dir / "suite-root"
    suite_path = _write_suite_datasets(root)
    endpoint = run_suite_tests.FakeEndpoint()
    try:
        for _ in range(8):
            endpoint.push(run_suite_tests._text_script("2", ttft_delay=ttft_delay))
        monkeypatch.setattr(
            run_suite.sys,
            "argv",
            [
                "run_suite.py",
                "--suite",
                str(suite_path),
                "--root",
                str(root),
                "--url",
                endpoint.url,
                "--model",
                "test-model",
                "--model-revision",
                "rev-1",
                "--out",
                str(run_dir / "suite"),
                "--concurrency",
                "1,10",
            ],
        )
        assert run_suite.main() == 0
    finally:
        endpoint.close()


def _start_replay_server(slow: bool):
    replay_tests.STATE = replay_tests.State()
    replay_tests.STATE.chunk_cap = 4
    if slow:
        replay_tests.STATE.mode = "slow_stream"
        replay_tests.STATE.delay = 0.01
        replay_tests.STATE.chunks = 4
    server = replay_tests.QuietServer(("127.0.0.1", 0), replay_tests.Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _run_replay_producer(run_dir: Path, slow: bool) -> None:
    _, traces, archive = replay_tests.make_kit(
        run_dir / "replay-kit", replay_tests.HISTORIES, replay_tests.TURNS
    )
    server, thread = _start_replay_server(slow)
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        for concurrency in (1, 10):
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(replay_tests.REPLAY),
                    "--traces",
                    str(traces),
                    "--histories",
                    str(archive),
                    "--out",
                    str(run_dir / "replay" / f"c{concurrency}"),
                    "--url",
                    url,
                    "--model",
                    "test-model",
                    "--no-verify",
                    "--concurrency",
                    str(concurrency),
                    "--natural-length",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert result.returncode == 0, result.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _measure_request(url: str) -> dict:
    body = json.dumps(
        {
            "model": "test-model",
            "messages": [{"role": "user", "content": "q"}],
            "max_tokens": 8,
            "stream": True,
        }
    ).encode()
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    first = None
    last = None
    gaps: list[float] = []
    tokens = 0
    prompt_tokens = 10
    with urllib.request.urlopen(request, timeout=10) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            data = json.loads(payload)
            usage = data.get("usage")
            if usage:
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
            for choice in data.get("choices", []):
                if "content" not in (choice.get("delta") or {}):
                    continue
                now = time.monotonic()
                if first is None:
                    first = now
                else:
                    gaps.append(now - last)
                last = now
                tokens += 1
    ttft = (first or started) - started
    return {
        "ttft": ttft,
        "itls": gaps,
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
    }


def _sweep_results(cell_map: dict, chunk_delay: float):
    endpoint = run_suite_tests.FakeEndpoint()
    results = {}
    try:
        for name, cell in sorted(cell_map.items()):
            prompts = cell["num_prompts"]
            for _ in range(prompts):
                endpoint.push(
                    run_suite_tests._text_script(
                        "x" * 8, pieces=8, chunk_delay=chunk_delay
                    )
                )
            started = time.monotonic()
            measured = [_measure_request(endpoint.url) for _ in range(prompts)]
            wall = time.monotonic() - started
            output = sum(item["tokens"] for item in measured)
            results[name] = {
                "ttfts": [item["ttft"] for item in measured],
                "itls": [item["itls"] for item in measured],
                "output_lens": [item["tokens"] for item in measured],
                "input_lens": [item["prompt_tokens"] for item in measured],
                "errors": [None] * len(measured),
                "request_ids": [f"run0-p{index}" for index in range(len(measured))],
                "duration": wall,
                "num_prompts": len(measured),
                "runs": 1,
                "total_output_tokens": output,
                "output_throughput": output / wall if wall > 0 else 0.0,
            }
    finally:
        endpoint.close()
    return results


def _run_sweep_producer(run_dir: Path, chunk_delay: float) -> None:
    plan = run_plan.load_plan(PLAN_PATH)
    for workload in plan["aa"]["workloads"]:
        workload["output_len"] = 8
        workload["min_output"] = 8
        workload["num_prompts"] = 2
    cells, _ = run_plan.bench_cells(plan)
    selected = {
        cell["_benchmark_name"]: cell
        for cell in cells
        if cell["_workload"]["id"] in ("1k", "10k", "100k")
        and cell["_concurrency"] in (1, 10)
    }
    results = _sweep_results(selected, chunk_delay)
    serving = {
        "config": "integration",
        "model_id": "test-model",
        "revision": "rev-1",
    }
    run_meta = {
        "run_id": run_dir.name,
        "plan_hash": "a" * 64,
        "serving_hash": "b" * 64,
        "sampling_profile": "temperature=0.6,top_p=1.0",
        "node_usd_per_hour": 2.0,
    }
    written = run_plan.write_cell_records(
        run_dir / "sweep", selected, results, plan, serving, run_meta
    )
    assert written


def _make_run(tmp_path: Path, monkeypatch, name: str, slow: bool) -> Path:
    run_dir = tmp_path / name
    _run_suite_producer(run_dir, monkeypatch, ttft_delay=0.02 if slow else 0.0)
    _run_replay_producer(run_dir, slow=slow)
    _run_sweep_producer(run_dir, chunk_delay=0.01 if slow else 0.0)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "reference_profile": "deepseek-v4.1-flash-1017",
                "node_usd_per_hour": 2.0,
                "model": "test-model",
                "model_revision": "rev-1",
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def test_real_producers_feed_scorecard_score_and_compare(tmp_path, monkeypatch):
    baseline = _make_run(tmp_path, monkeypatch, "baseline", slow=True)
    candidate = _make_run(tmp_path, monkeypatch, "candidate", slow=False)
    reference = scorecard.load_reference(REFERENCE)

    scored = scorecard.score_run(baseline, reference, samples=200, seed=0)
    block = scored["per_concurrency"]["1"]
    assert block["status"] == "MEASURED"
    assert block["primary"]["time_per_index_task_s"]["r"] == 1.0
    assert block["constraints"]["accuracy"]["status"] == "MEASURED"
    assert block["diagnostics"]["suite_cap_hit_rate"] == 0.0

    compared = scorecard.compare_runs(
        candidate, baseline, reference, samples=200, seed=0
    )
    compared_block = compared["per_concurrency"]["1"]
    assert compared["metadata_gate"]["status"] == "PASS"
    assert compared["task_set_gate"]["status"] == "PASS"
    assert compared_block["gates"]["accuracy"]["status"] == "PASS"
    assert compared_block["gates"]["token_profile"]["status"] == "PASS"
    assert compared_block["gates"]["error_rate"]["status"] == "PASS"
    delta = compared_block["primary_delta"]
    assert delta["status"] == "MEASURED"
    assert delta["time_delta_s"]["value"] < 0
    assert delta["self_hosted_delta_usd"]["value"] < 0


def test_real_suite_rows_carry_stable_task_ids(tmp_path, monkeypatch):
    run_dir = _make_run(tmp_path, monkeypatch, "ids", slow=False)
    rows = [
        json.loads(line)
        for line in (run_dir / "suite" / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert rows
    for row in rows:
        assert isinstance(row["task_id"], str) and row["task_id"]
        assert row["task_id"] == f"{row['workload']}-{row['task']}"

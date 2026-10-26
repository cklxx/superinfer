"""The base bench shares the smoke report and measures both layouts, with honest CPU/alpha provenance."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.bench_w4a8 import measured_alpha
from superinfer.mpk.adapters.mirage import single_card as sc

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/bench-w4a8.sh"


def _bench(tmp_path: Path, *args: str, py: str | Path = sys.executable, runs: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PY": str(py),
        "RUNS": str(runs or tmp_path / "runs"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)


def test_bench_two_cpu_layouts_emit_the_smoke_fields_and_the_measured_alpha(tmp_path: Path) -> None:
    done = _bench(tmp_path, "--dry-run", "--prompt", "1", "--out", "2", "--warmup", "0", "--reps", "1")
    assert done.returncode == 0, done.stdout + done.stderr
    reports = [json.loads(line.removeprefix("REPORT ")) for line in done.stdout.splitlines() if line.startswith("REPORT ")]
    assert len(reports) == 2
    assert [r["layout"] for r in reports] == [[1, 1, 1], [8, 8, 8]]
    assert [r["collective_count"] for r in reports] == [0, 81]
    assert [r["collective_ms"] for r in reports] == [0, 2.80908]
    # Report the largest card: uneven Engram row cuts put it 264 B above the design's rank-0 number.
    assert reports[1]["target_stored_bytes_per_card"] == 64_776_101_896
    assert reports[0]["target_mapped_weight_bytes_per_card"] == 61_804_632_576
    for r in reports:
        for key in ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "e2e_tok_s"):
            assert r[key] > 0, key
        assert r["collective_alpha_us"] == 34.68
        assert r["peak_hbm_bytes"] is None and r["runtime"] == "cpu" and r["dry_run"]
        assert r["measurement_scope"] == "tiny CPU synthetic" and "estimate" in r["collective_time_source"]
        assert r["deterministic"] and r["out_lengths"] == [2] and len(r["first_ids"]) == 2
        if r["cards"] == 1:
            assert r["target_device_refusal"] is None  # generated fixture has no Engram module
        else:
            assert "Engram refused" in r["target_device_refusal"]
    (artifact,) = (tmp_path / "runs").glob("bench-w4a8-*/report.jsonl")
    assert [json.loads(line) for line in artifact.read_text().splitlines()] == reports
    last = done.stdout.strip().splitlines()[-1]
    assert last.startswith("BENCH-W4A8: DRY-RUN PASS mpk/cpu bf16 activations, w4a8 weights, in "), last
    assert last.endswith("; layouts (1, 1, 1), (8, 8, 8)"), last


@pytest.mark.parametrize(
    "body, reason",
    [
        ("exit 3", "exit 3 without a verdict"),
        ("exit 0", "exit 0 without a verdict line"),
        ("kill -SEGV $$", "killed by signal 11"),
        ("echo 'CUDA error: out of memory'; echo 'BENCH-W4A8: PASS bad'", "out of memory"),
    ],
)
def test_bench_shell_breaks_always_print_fail(tmp_path: Path, body: str, reason: str) -> None:
    py = tmp_path / "stand-in-python"
    py.write_text("#!/usr/bin/env bash\nexport TMPDIR=/data/tmp\n" + body + "\n")
    py.chmod(0o755)
    done = _bench(tmp_path, "--dry-run", py=py)
    assert done.returncode != 0
    last = done.stdout.strip().splitlines()[-1]
    assert last.startswith("BENCH-W4A8: FAIL ") and reason in last, done.stdout


def test_bench_setup_failure_is_also_a_fail_line(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("cannot create a directory below a file")
    done = _bench(tmp_path, "--dry-run", runs=blocked)
    assert done.returncode != 0
    assert done.stdout.strip().splitlines()[-1].startswith("BENCH-W4A8: FAIL ")


@pytest.mark.parametrize("args", [("--out", "1"), ("--reps", "0"), ("--warmup", "-1"), ("--unknown",)])
def test_bench_invalid_protocol_is_a_fail_line(args: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> None:
    assert sc.main(["bench", "--dry-run", *args]) == 1
    assert capsys.readouterr().out.strip().startswith("BENCH-W4A8: FAIL ")


def test_bench_missing_or_changed_alpha_source_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        measured_alpha(tmp_path / "absent.md")
    path = tmp_path / "alpha.md"
    path.write_text("no measured alpha")
    with pytest.raises(sc.Refused, match="cannot read the measured alpha"):
        measured_alpha(path)


def test_bench_caller_supplies_alpha_to_every_report(tmp_path: Path) -> None:
    path = tmp_path / "measured.md"
    path.write_text("# Measured NCCL: 17.34 µs per 10,240 B allreduce\n")
    done = _bench(tmp_path, "--dry-run", "--alpha-report", str(path),
                  "--prompt", "1", "--out", "2", "--warmup", "0", "--reps", "1")
    assert done.returncode == 0, done.stdout + done.stderr
    reports = [json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith("REPORT ")]
    assert len(reports) == 2
    assert [r["collective_alpha_us"] for r in reports] == [17.34, 17.34]
    assert [r["alpha_us"] for r in reports] == [17.34, 17.34]
    assert [r["collective_ms"] for r in reports] == [0, 1.40454]
    assert [r["collective_ms_per_token"] for r in reports] == [0, 1.4045]
    assert "[layout (8, 8, 8)]; layouts (1, 1, 1), (8, 8, 8)" in done.stdout.splitlines()[-1]


@pytest.mark.parametrize("alpha", [0, -1, float("nan"), float("inf")])
def test_bench_invalid_injected_alpha_fails_closed(alpha: float, capsys: pytest.CaptureFixture[str]) -> None:
    assert sc.bench(["--dry-run"], alpha=alpha) == 1
    assert "BENCH-W4A8: FAIL invalid measured alpha" in capsys.readouterr().out


@pytest.mark.parametrize("phase", ["target", "cpu"])
@pytest.mark.parametrize("count", [80, 82])
def test_bench_changed_shard_collective_count_fails_before_measurement(
    phase: str,
    count: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from superinfer.mpk.builders import tp_shard

    original = tp_shard.tp_shards
    calls = 0

    def changed_shards(*args: object, **kwargs: object) -> list[tp_shard.TPShard]:
        nonlocal calls
        calls += 1
        shards = original(*args, **kwargs)
        # Change a real shard after its builder validation. The target is checked first,
        # then the tiny CPU plan; rank 7 catches guards that only inspect rank 0.
        if calls == (1 if phase == "target" else 2):
            shard = shards[7]
            argmax = next(op for op in shard.plan.ops if op.name == "argmax_allreduce")
            ops = (
                [op for op in shard.plan.ops if op is not argmax]
                if count == 80
                else [*shard.plan.ops, replace(argmax, index=len(shard.plan.ops))]
            )
            shards[7] = replace(shard, plan=replace(shard.plan, ops=ops))
            assert len(shards[7].allreduces) == count
        return shards

    def unexpected_measurement(*args: object, **kwargs: object) -> None:
        pytest.fail("a changed collective count must be refused before measurement")

    monkeypatch.setattr(tp_shard, "tp_shards", changed_shards)
    monkeypatch.setattr(sc, "measure", unexpected_measurement)
    assert sc.main(["bench", "--dry-run", "--layout", "eight"]) == 1
    lines = capsys.readouterr().out.splitlines()
    (report,) = [json.loads(line[7:]) for line in lines if line.startswith("REPORT ")]
    assert report["status"] == "fail"
    assert f"[81, 81, 81, 81, 81, 81, 81, {count}]" in report["reason"]
    assert ("CPU measurement" if phase == "cpu" else "expected 81 per rank/token") in report["reason"]
    assert lines[-1].startswith("BENCH-W4A8: FAIL ")
    assert not any(line.startswith("BENCH-W4A8: DRY-RUN PASS") for line in lines)


@pytest.mark.parametrize("count", [80, 82])
def test_bench_device_model_changed_collective_count_is_refused_before_launch(
    count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.builders import tp_shard, weights

    original = tp_shard.tp_shards

    def changed_shards(*args: object, **kwargs: object) -> list[tp_shard.TPShard]:
        shards = original(*args, **kwargs)
        shard = shards[7]
        argmax = next(op for op in shard.plan.ops if op.name == "argmax_allreduce")
        ops = (
            [op for op in shard.plan.ops if op is not argmax]
            if count == 80
            else [*shard.plan.ops, replace(argmax, index=len(shard.plan.ops))]
        )
        shards[7] = replace(shard, plan=replace(shard.plan, ops=ops))
        assert len(shards[7].allreduces) == count
        return shards

    def unexpected_wiring(*args: object, **kwargs: object) -> None:
        pytest.fail("a changed collective count must be refused before device wiring or MPI launch")

    monkeypatch.setattr(weights, "open_checkpoint", lambda _: weights.release_index())
    monkeypatch.setattr(tp_shard, "tp_shards", changed_shards)
    monkeypatch.setattr(wire, "require_engram_support", unexpected_wiring)
    with pytest.raises(sc.Refused, match="81 collectives per rank/token"):
        sc.bench_eight(Path("not-loaded"), sc.PROTOCOL)


def test_bench_live_layout_failures_both_report_and_end_in_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checked = []

    def unavailable(cards: int, need_bytes: int) -> str:
        checked.append((cards, need_bytes))
        return "test: no H200"

    monkeypatch.setattr(sc, "device_problem", unavailable)
    assert sc.main(["bench", "--fixture", str(tmp_path / "not-written")]) == 1
    lines = capsys.readouterr().out.splitlines()
    reports = [json.loads(line[7:]) for line in lines if line.startswith("REPORT ")]
    assert len(reports) == 2 and all(r["status"] == "fail" for r in reports)
    assert checked == [(1, reports[0]["target_mapped_weight_bytes_per_card"])]
    assert "no H200" in reports[0]["reason"] and "--model" in reports[1]["reason"]
    assert lines[-1].startswith("BENCH-W4A8: FAIL ")
    assert not (tmp_path / "not-written").exists()


def test_bench_rank_fused_loader_matches_the_cpu_group_slices(tmp_path: Path) -> None:
    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.adapters.cpu.runtime import CPUGroupRuntime
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.packed_weight import PackedWeight

    model = weights.write_synthetic(tmp_path / "tiny", layers=1, experts=8, tiny=True, quant="packed", widths=sc.BENCH_WIDTHS)
    index = weights.open_checkpoint(model)
    plan = build_v41_graph(index.config, seq_len=1, max_new=2)
    pmap = weights.map_parameters(index, plan)
    group = CPUGroupRuntime(plan, world=8, config=index.config, max_batch_size=1, max_model_len=3, weights=pmap)
    load_checkpoint(model, group.load_weight)
    for rank in (group.ranks[0], group.ranks[7]):
        loader = weights.FusedLoader(rank.weights, "cpu")
        sink = SimpleNamespace(weights=rank.weights, load_weight=loader.load)
        load_checkpoint(model, sc.rank_loader(sink, plan, rank.tp.rank, 8))
        actual = loader.fused(rank.plan)
        expected = weights.fuse_weights(rank.plan, rank.weights, rank.tensors)
        assert actual.keys() == expected.keys()
        for key, want in expected.items():
            got = actual[key]
            if isinstance(want, PackedWeight):
                assert torch.equal(got.codes, want.codes), key
                assert torch.equal(got.scale, want.scale), key
            else:
                assert torch.equal(got, want), key


def test_bench_engram_refusal_precedes_the_mpi_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.builders import weights

    monkeypatch.setattr(weights, "open_checkpoint", lambda _: weights.release_index())
    with pytest.raises(wire.WiringError, match="Engram refused"):
        sc.bench_eight(Path("not-loaded"), sc.PROTOCOL)


def test_bench_empty_exception_still_reports_both_layout_failures(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken_plan(*_: object, **__: object) -> None:
        raise RuntimeError()

    monkeypatch.setattr(sc, "target_plan", broken_plan)
    assert sc.main(["bench", "--dry-run"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.startswith("REPORT ") for line in lines) == 2
    assert lines[-1].startswith("BENCH-W4A8: FAIL ")


def test_bench_wall_clock_cap_is_a_fail_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    py = tmp_path / "sleep-python"
    py.write_text("#!/usr/bin/env bash\nexport TMPDIR=/data/tmp\nexec sleep 30\n")
    py.chmod(0o755)
    monkeypatch.setenv("W4A8_CAP_MIN", "0.001")
    done = _bench(tmp_path, "--dry-run", py=py)
    assert done.returncode != 0
    assert done.stdout.strip().splitlines()[-1].startswith("BENCH-W4A8: FAIL wall-clock cap of 0.001 min reached")


def test_bench_missing_interpreter_prints_fail(tmp_path: Path) -> None:
    done = _bench(tmp_path, "--dry-run", py=tmp_path / "absent-python")
    assert done.returncode != 0
    assert done.stdout.strip().splitlines()[-1].startswith("BENCH-W4A8: FAIL ")

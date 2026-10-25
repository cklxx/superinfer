from __future__ import annotations

import io
import json
import math
import subprocess
import sys
from datetime import UTC, datetime

import pytest

from lab import run as runner
from lab.backends import FakeBackend, KernelBackend, Refused, ServeBackend
from lab.config import REPO, load, resolve_kernels

from ._support import CLEAN, SHIPPED, clean_git, config_dict, profile_options, shipped, write_config

REQUIRED_RECORD_KEYS = {
    "run_id", "experiment", "config_sha256", "git_sha", "git_dirty", "backend", "synthetic", "platform", "index",
    "seed", "point", "repetition", "candidate", "status", "error", "kernels", "fallback_hits", "fallback_roles",
    "ttft_ms", "itl_p50_ms", "itl_p95_ms", "accepted_tok_s", "peak_hbm_bytes", "latency_p50_ms", "latency_p95_ms",
    "metrics", "finite", "has_nan", "detail",
}
NOW = datetime(2026, 10, 25, 12, 0, 0, tzinfo=UTC)


def _run(experiment, tmp_path, backend=None, **kw):
    return runner.run_experiment(experiment, backend or FakeBackend(), tmp_path / "runs", git=kw.pop("git", clean_git), now=NOW, **kw)


def _records(run_dir):
    return [json.loads(line) for line in (run_dir / runner.RECORDS).read_text().splitlines()]


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_dry_run_of_every_config_completes_and_passes(path, tmp_path):
    run_dir, summary = _run(load(path), tmp_path)
    assert run_dir.name == f"{path.stem}-20261025T120000Z-0123456-dry"
    assert {p.name for p in run_dir.iterdir()} == {"config.yaml", "records.jsonl", "summary.json"}
    assert (run_dir / "config.yaml").read_text() == path.read_text()
    assert summary["status"] == "complete" and summary["synthetic"] is True
    assert summary["measurements"] == summary["measurements_planned"] == summary["estimate"]["measurements"]
    assert all(e["status"] in ("PASS", "RECORDED") for e in summary["evaluations"])
    assert runner.exit_code(summary) == 0
    assert json.loads((run_dir / "summary.json").read_text())["records"] == len(_records(run_dir))


def test_records_carry_every_required_field_from_the_profile(tmp_path):
    experiment = load(shipped("m2_attention"))
    run_dir, _ = _run(experiment, tmp_path)
    records = _records(run_dir)
    kernels = resolve_kernels(experiment)
    fallbacks = sorted(role for role, k in kernels.items() if k.fallback)
    assert len(records) == len(experiment.points()) * len(experiment.seeds)
    for r in records:
        assert REQUIRED_RECORD_KEYS <= r.keys()
        assert r["kernels"] == {role: k.kernel for role, k in kernels.items()}
        assert r["git_sha"] == CLEAN[0] and r["git_dirty"] is False
        assert r["fallback_roles"] == fallbacks and r["fallback_hits"] == len(fallbacks)
        assert r["latency_p95_ms"] >= r["latency_p50_ms"] > 0 and r["peak_hbm_bytes"] > 0
        assert r["ttft_ms"] is None  # a kernel step measures no serving metric


def test_serve_records_carry_serving_metrics(tmp_path):
    run_dir, summary = _run(load(shipped("s3_serve")), tmp_path)
    records = _records(run_dir)
    assert [r["repetition"] for r in records] == [0, 1, 2, 3, 4]
    for r in records:
        assert r["ttft_ms"] > 0 and r["itl_p95_ms"] >= r["itl_p50_ms"] > 0 and r["accepted_tok_s"] > 0
    assert summary["gpus"] == 8


def test_same_config_and_seed_give_the_same_records(tmp_path):
    experiment = load(shipped("m7_low_m"))
    a, _ = _run(experiment, tmp_path)
    b, _ = _run(experiment, tmp_path)
    assert a != b and b.name.endswith(".2")
    strip = lambda rs: [{k: v for k, v in r.items() if k != "run_id"} for r in rs]
    assert strip(_records(a)) == strip(_records(b))
    other, _ = _run(load(write_config(tmp_path, "m7_low_m", seeds=[1])), tmp_path)
    assert [r["latency_p50_ms"] for r in _records(other)] != [r["latency_p50_ms"] for r in _records(a)]
    assert [r.keys() for r in _records(other)] == [r.keys() for r in _records(a)]


def test_dirty_tree_is_refused_unless_allowed(tmp_path):
    experiment = load(shipped("m1_gemm"))
    dirty = lambda: (CLEAN[0], [" M lab/run.py"])
    with pytest.raises(runner.DirtyTree, match="dirty"):
        _run(experiment, tmp_path, git=dirty)
    assert not (tmp_path / "runs").exists()
    _, summary = _run(experiment, tmp_path, git=dirty, allow_dirty=True)
    assert summary["git_dirty"] is True


def test_git_state_reads_a_real_repository(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a").write_text("x")
    git("add", "a")
    git("commit", "-qm", "a")
    sha, dirty = runner.git_state(tmp_path)
    assert len(sha) == 40 and dirty == []
    (tmp_path / "b").write_text("untracked")
    assert runner.git_state(tmp_path)[1] == ["?? b"]


def test_nan_aborts_the_run(tmp_path):
    run_dir, summary = _run(load(shipped("m1_gemm")), tmp_path, FakeBackend(nan_at=frozenset({3})))
    records = _records(run_dir)
    assert summary["status"] == "aborted" and "non-finite" in summary["abort_reason"]
    assert len(records) == 4 and records[-1]["status"] == "abort"
    assert runner.exit_code(summary) == runner.EXIT_ABORT


def test_nan_without_on_nan_is_recorded_not_aborted(tmp_path):
    experiment = load(write_config(tmp_path, "m3_indexer", abort={"on_nan": False}))
    run_dir, summary = _run(experiment, tmp_path, FakeBackend(nan_at=frozenset({0})))
    assert summary["status"] == "complete" and _records(run_dir)[0]["has_nan"] is True
    # A NaN measurement never passes a min() rule, wherever it sits in the records.
    assert summary["evaluations"][0]["status"] == "NON-FINITE" and runner.exit_code(summary) == runner.EXIT_FAIL


def test_peak_hbm_aborts_the_run(tmp_path):
    experiment = load(shipped("m2_attention"))
    _, summary = _run(experiment, tmp_path, FakeBackend(hbm_bytes_at={2: 130 * 10**9}))
    assert summary["status"] == "aborted" and "peak HBM 130.0 GB" in summary["abort_reason"]
    assert summary["measurements"] == 3


def test_wall_clock_cap_aborts_before_the_next_measurement(tmp_path):
    experiment = load(write_config(tmp_path, "m1_gemm", abort={"max_minutes": 5.5}))
    _, summary = _run(experiment, tmp_path)
    assert summary["status"] == "aborted" and "cap 5.5 min" in summary["abort_reason"]
    assert 0 < summary["measurements"] < summary["measurements_planned"]


def test_failed_measurements_count_against_max_errors(tmp_path):
    experiment = load(shipped("s3_serve"))
    run_dir, summary = _run(experiment, tmp_path, FakeBackend(error_at=frozenset({1})))
    assert summary["status"] == "aborted" and summary["errors"] == 1
    failed = _records(run_dir)[-1]
    assert failed["status"] == "error" and "injected" in failed["error"] and failed["ttft_ms"] is None
    tolerant = load(write_config(tmp_path, "s3_serve", abort={"max_errors": 1}))
    _, summary = _run(tolerant, tmp_path, FakeBackend(error_at=frozenset({1})))
    assert summary["status"] == "complete" and summary["records"] == 5


def test_failing_threshold_exits_one(tmp_path):
    experiment = load(shipped("m1_gemm"))
    gated = next(r for r in experiment.rules if r.threshold is not None)
    _, summary = _run(experiment, tmp_path, FakeBackend(scale_metric={gated.metric: 100.0}))
    assert next(e for e in summary["evaluations"] if e["rule"] == gated.name)["status"] == "FAIL"
    assert runner.exit_code(summary) == runner.EXIT_FAIL


def _other_decode_index(name):
    """The last decode_index option of a shipped config, which is not its default."""
    default, *_, other = profile_options(load(shipped(name)), "decode_index")
    assert other.kernel != default.kernel
    return other.kernel


def test_kernel_override_changes_the_fake_numbers(tmp_path):
    base = load(write_config(tmp_path, "m3_indexer", roles_under_test=["decode_index"]))
    over = load(write_config(tmp_path, "m3_indexer", roles_under_test=["decode_index"],
                             kernel_overrides={"decode_index": _other_decode_index("m3_indexer")}))
    a, _ = _run(base, tmp_path)
    b, summary = _run(over, tmp_path)
    assert summary["kernels"]["decode_index"]["overridden"] is True
    assert all(y["latency_p50_ms"] > x["latency_p50_ms"] for x, y in zip(_records(a), _records(b)))


def test_device_backends_refuse_what_they_cannot_measure(tmp_path):
    over = load(write_config(tmp_path, "m3_indexer", kernel_overrides={"decode_index": _other_decode_index("m3_indexer")}))
    with pytest.raises(Refused, match="override"):
        KernelBackend().open(over)
    with pytest.raises(Refused, match="serve experiment"):
        KernelBackend().open(load(shipped("s3_serve")))
    with pytest.raises(Refused, match="kernel experiment"):
        ServeBackend("http://x").open(load(shipped("m1_gemm")))


def test_serve_backend_against_the_stub_server(tmp_path):
    from fastapi.testclient import TestClient

    from superinfer.engine.stub import StubEngine
    from superinfer.models.registry import ModelFamily, spec_for
    from superinfer.models.tokenizer import ByteTokenizer
    from superinfer.server.app import create_app

    sweep = config_dict("s3_serve")["sweep"] | {"input_lengths": [16], "output_lengths": [8]}
    experiment = load(write_config(tmp_path, "s3_serve", sweep=sweep, repetitions=2, engine="stub"))
    app = create_app(StubEngine(model_id="stub-model", max_model_len=64), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
    with TestClient(app) as client:
        run_dir, summary = _run(experiment, tmp_path, ServeBackend("http://testserver", client=client))
    assert summary["status"] == "complete" and summary["synthetic"] is False
    assert summary["device"]["server_info"]["model_id"] == "stub-model"
    for r in _records(run_dir):
        assert r["metrics"]["output_tokens"] == 8 and r["ttft_ms"] >= 0 and math.isfinite(r["itl_p50_ms"])


def _main(argv):
    out = io.StringIO()
    return runner.main(argv, stdout=out), out.getvalue()


def test_cli_dry_run_prints_the_summary_table(tmp_path):
    experiment = load(shipped("m1_gemm"))
    code, out = _main([str(experiment.path), "--dry-run", "--allow-dirty", "--out", str(tmp_path)])
    assert code == 0
    assert "SYNTHETIC" in out and "PASS" in out and "COMPLETE" in out
    assert all(rule.name in out for rule in experiment.rules)
    run_dir = next(tmp_path.iterdir())
    assert f"artifacts: {run_dir / 'records.jsonl'}" in out


def test_cli_refusals_exit_three(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "git_state", lambda: (CLEAN[0], ["?? junk"]))
    code, out = _main([str(shipped("m1_gemm")), "--dry-run", "--out", str(tmp_path)])
    assert code == 3 and out.startswith("REFUSED: git tree is dirty")
    code, out = _main([str(write_config(tmp_path, "m1_gemm", oops=1)), "--dry-run", "--allow-dirty"])
    assert code == 3 and "oops: unknown key" in out
    serve = shipped("s3_serve")
    code, out = _main([str(serve), "--allow-dirty"])
    assert code == 3 and "--url" in out


def test_script_entry_point_runs_from_any_directory(tmp_path):
    proc = subprocess.run([sys.executable, str(REPO / "lab" / "run.py"), str(shipped("m1_gemm")), "--dry-run", "--allow-dirty",
                           "--out", str(tmp_path)], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    experiment = load(shipped("m1_gemm"))
    assert f"RUN {experiment.name} ({experiment.experiment_id})" in proc.stdout


@pytest.mark.parametrize("name,sweep", [
    ("m1_gemm", {"shapes": ["attn.q_b_proj", "routed_expert.w2"], "batch_sizes": [1, 8]}),
    ("m2_attention", {"context_lengths": [1024], "batch_sizes": [1, 2]}),
    ("m3_indexer", {"context_lengths": [2048], "batch_sizes": [1, 2]}),
    ("m7_low_m", {"shapes": ["moe.gate", "attn.wv_group"], "batch_sizes": [1, 2]}),
])
def test_kernel_backend_on_cpu_runs_the_bench_cases(name, sweep, tmp_path):
    """The real backend, through superinfer.bench.kernels' CPU emulation; skipped where torch is absent."""
    pytest.importorskip("torch")
    experiment = load(write_config(tmp_path, name, sweep=sweep, repetitions=2, warmups=1))
    run_dir, summary = _run(experiment, tmp_path, KernelBackend(device="cpu"))
    assert summary["status"] == "complete" and summary["device"]["arch"] == "cpu" and summary["synthetic"] is False
    assert all(e["status"] in ("PASS", "RECORDED") for e in summary["evaluations"])
    for r in _records(run_dir):
        assert r["latency_p95_ms"] >= r["latency_p50_ms"] > 0 and r["peak_hbm_bytes"] is None and r["finite"]


def test_the_run_resolves_kernels_from_the_backends_capabilities(tmp_path):
    """A backend measuring on a build with FlashInfer (say) records the kernel the engine would pick there."""
    from dataclasses import dataclass

    from ._support import build_capabilities

    @dataclass
    class Built(FakeBackend):
        def capabilities(self, experiment):
            return build_capabilities()

    experiment = load(shipped("m2_attention"))
    _, static = _run(experiment, tmp_path)
    _, built = _run(experiment, tmp_path, Built())
    assert static["capabilities"] is None and built["capabilities"] == sorted(build_capabilities())
    expected = resolve_kernels(experiment, build_capabilities())
    assert {role: k["kernel"] for role, k in built["kernels"].items()} == {role: k.kernel for role, k in expected.items()}
    assert built["kernels"] != static["kernels"]
    assert KernelBackend(device="cpu").capabilities(experiment) is None

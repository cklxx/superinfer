"""M-SPEC's shape: a `draft_lengths` serve sweep, one server per draft length, judged against the baseline."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime

import pytest

from lab import run as runner
from lab.backends import FakeBackend, Refused, ServeBackend
from lab.config import DRAFT, DRAFT_AXIS, ConfigError, load

from ._support import clean_git, config_dict, shipped, write_config

SPEC = config_dict("m-spec")


def _spec(tmp_path, **changes):
    return load(write_config(tmp_path, "m-spec", **changes))


def _run(experiment, tmp_path, backend=None):
    return runner.run_experiment(experiment, backend or FakeBackend(), tmp_path / "runs", git=clean_git,
                                 now=datetime(2026, 10, 25, tzinfo=UTC))


def test_the_draft_axis_is_outermost_and_renders_into_launch_and_request():
    experiment = load(shipped("m-spec"))
    drafts = tuple(SPEC["sweep"][DRAFT_AXIS])
    assert experiment.axes[0] == DRAFT_AXIS and experiment.baseline_draft == drafts[0]
    assert [p["draft"] for p in experiment.points()] == list(drafts)  # every other axis has one value
    for draft in drafts:
        env = experiment.server_env(draft)
        assert env == SPEC["launch"]["fixed_env"] | {k: v.replace(DRAFT, str(draft)) for k, v in SPEC["launch"]["per_draft_env"].items()}
        body = experiment.request_extra(draft)
        assert body["speculation"] == {"draft_tokens": draft} and body["sampling"] == SPEC["request"]["sampling"]


def test_dspark_keeps_confidence_scheduling_and_prices_all_resident_replicas():
    """All endpoints must be ready at open; an eight-GPU estimate would underprice four EP8 replicas."""
    experiment = load(shipped("m-spec"))
    assert experiment.sweep[DRAFT_AXIS] == (0, 1, 3, 5)
    assert experiment.gpus == len(experiment.sweep[DRAFT_AXIS]) * 8
    assert experiment.cost.setup_minutes >= 7  # S3's concurrent per-node readiness allowance
    for draft in experiment.sweep[DRAFT_AXIS]:
        env = experiment.server_env(draft)
        assert env["DEEPINFER_ENABLE_MTP_VARLEN"] == "1"
        assert env["DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE"] == "1.0"
        assert env["DEEPINFER_BATCH_INVARIANT"] == "1"


@pytest.mark.parametrize("changes,message", [
    ({"launch": SPEC["launch"] | {"fixed_env": {"X": DRAFT}}}, "belongs in per_draft_env"),
    ({"launch": {}, "request": SPEC["request"] | {"speculation": {}}}, "every draft length would measure the same server"),
    ({"sweep": {k: v for k, v in SPEC["sweep"].items() if k != DRAFT_AXIS}}, "needs sweep.draft_lengths"),
    ({"sweep": SPEC["sweep"] | {DRAFT_AXIS: [0]}}, "at least one candidate"),
    ({"sweep": SPEC["sweep"] | {DRAFT_AXIS: [0, 1, 1]}}, "distinct"),
    ({"request": SPEC["request"] | {"sampling": {"max_new_tokens": 3}}}, "set by sweep.output_lengths"),
    ({"request": SPEC["request"] | {"stream": False}}, "stream: unknown key"),
    ({"launch": SPEC["launch"] | {"per_draft_env": {"X": 1}}}, "expected NAME -> string value"),
])
def test_bad_draft_sweeps_are_refused_at_load(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        _spec(tmp_path, **changes)


def test_kernel_configs_take_no_launch_or_request(tmp_path):
    with pytest.raises(ConfigError, match="serve experiments only"):
        load(write_config(tmp_path, "m1_gemm", request={"sampling": {"seed": 1}}))


def test_dry_run_judges_each_candidate_against_the_baseline(tmp_path):
    experiment = load(shipped("m-spec"))
    _, summary = _run(experiment, tmp_path)
    candidates = experiment.sweep[DRAFT_AXIS][1:]
    rows = summary["draft_evaluations"]
    assert [(r["draft"], r["rule"]) for r in rows] == [(d, rule.name) for d in candidates for rule in experiment.rules]
    assert all(r["status"] == "PASS" and r["baseline_draft"] == experiment.baseline_draft for r in rows)
    assert summary["decision_draft"] == min(candidates) and runner.exit_code(summary) == runner.EXIT_OK
    assert summary["server_env"] == {d: experiment.server_env(d) for d in experiment.sweep[DRAFT_AXIS]}


def test_no_passing_draft_length_exits_one(tmp_path):
    threshold = next(r for r in load(shipped("m-spec")).rules if r.threshold is not None and r.better == "higher")
    _, summary = _run(load(shipped("m-spec")), tmp_path, FakeBackend(scale_metric={threshold.metric: 0.0}))
    failing = {r["draft"] for r in summary["draft_evaluations"] if r["rule"] == threshold.name and r["status"] == "FAIL"}
    assert failing == set(load(shipped("m-spec")).sweep[DRAFT_AXIS][1:])
    assert summary["decision_draft"] is None and runner.exit_code(summary) == runner.EXIT_FAIL


def _stub_app(shift: int = 0):
    from superinfer.engine.stub import StubEngine
    from superinfer.models.registry import ModelFamily, spec_for
    from superinfer.models.tokenizer import ByteTokenizer
    from superinfer.server.app import create_app

    class Shifted(StubEngine):
        """Returns different tokens: a server whose speculation is not lossless."""

        async def generate(self, request):
            async for delta in super().generate(request):
                yield dataclasses.replace(delta, token_ids=tuple(t + shift for t in delta.token_ids))

    return create_app(Shifted(model_id="stub-model", max_model_len=64), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))


def _small_spec(tmp_path):
    sweep = SPEC["sweep"] | {"input_lengths": [16], "output_lengths": [8]}
    return _spec(tmp_path, sweep=sweep, repetitions=2, warmups=1, engine="stub")  # the server is a StubEngine


def test_serve_backend_runs_one_server_per_draft_length(tmp_path):
    """The stub honours any draft length losslessly, so every candidate matches the baseline's tokens."""
    from fastapi.testclient import TestClient

    experiment = _small_spec(tmp_path)
    drafts = experiment.sweep[DRAFT_AXIS]
    with TestClient(_stub_app()) as client:
        backend = ServeBackend({d: f"http://testserver/{d}" for d in drafts}, client={d: client for d in drafts})
        run_dir, summary = _run(experiment, tmp_path, backend)
    assert summary["status"] == "complete", summary["abort_reason"]
    assert set(summary["device"]["servers"]) == set(drafts)
    records = [json.loads(line) for line in (run_dir / runner.RECORDS).read_text().splitlines()]
    assert len(records) == summary["measurements_planned"]
    for r in records:
        draft, speculation = r["point"]["draft"], r["detail"]["speculation"]
        assert speculation["drafted_tokens"] > 0 if draft else speculation["acceptance_rate"] is None
        assert r["metrics"]["tokens_identical"] == (None if draft == experiment.baseline_draft else 1.0)
        assert (r["metrics"]["acceptance_rate"] is None) == (draft == 0)
    rows = {(r["draft"], r["rule"]): r for r in summary["draft_evaluations"]}
    assert all(rows[(d, "tokens_identical")]["status"] == "PASS" for d in drafts[1:])


def test_serve_backend_flags_tokens_that_differ_from_the_baseline(tmp_path):
    from fastapi.testclient import TestClient

    experiment = _small_spec(tmp_path)
    baseline, *candidates = experiment.sweep[DRAFT_AXIS]
    with TestClient(_stub_app()) as same, TestClient(_stub_app(shift=1)) as shifted:
        clients = {baseline: same} | {d: shifted for d in candidates}
        _, summary = _run(experiment, tmp_path, ServeBackend({d: "http://testserver" for d in clients}, client=clients))
    identical = [r for r in summary["draft_evaluations"] if r["metric"] == "tokens_identical"]
    assert identical and all(r["status"] == "FAIL" and r["value"] == 0.0 for r in identical)
    assert summary["decision_draft"] is None


def test_serve_backend_needs_one_url_per_draft_length():
    experiment = load(shipped("m-spec"))
    drafts = experiment.sweep[DRAFT_AXIS]
    with pytest.raises(Refused, match="one --url K=URL per draft length"):
        ServeBackend("http://x").open(experiment)
    with pytest.raises(Refused, match="one --url K=URL per draft length"):
        ServeBackend({d: "http://x" for d in drafts[1:]}).open(experiment)
    with pytest.raises(Refused, match="give one --url"):
        ServeBackend({0: "http://x"}).open(load(shipped("s3_serve")))


def test_cli_parses_draft_urls():
    experiment = load(shipped("m-spec"))
    drafts = experiment.sweep[DRAFT_AXIS]
    assert runner._urls(experiment, [f"{d}=http://h:{30000 + d}" for d in drafts]) == {d: f"http://h:{30000 + d}" for d in drafts}
    with pytest.raises(ConfigError, match="expected K=URL"):
        runner._urls(experiment, ["http://h:30000"])
    with pytest.raises(ConfigError, match="give one --url"):
        runner._urls(load(shipped("s3_serve")), ["http://a", "http://b"])

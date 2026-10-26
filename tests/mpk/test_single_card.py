"""G5/G6: the single-card W4A8 smoke and bench (superinfer/mpk/adapters/mirage/single_card.py, scripts/smoke-w4a8.sh,
scripts/bench-w4a8.sh).

- the protocol is the G6 one, and the report carries every field G6 names;
- TTFT and ITL come out right from coalesced step observations, and the verdict names the first thing wrong;
- without an SM90 card the smoke fails in one line before writing or launching anything;
- the dry run passes: the fixture plan maps, fits, wires; the protocol path runs on the CPU runtime;
- a reduced or values-free fixture is refused for the smoke;
- (GPU) the step poller observes a running launch from a side stream.
"""

from __future__ import annotations

import json

import pytest

from superinfer.mpk.adapters.mirage import single_card as sc


def test_the_protocol_is_g6() -> None:
    assert sc.PROTOCOL == sc.Protocol(batch=1, prompt=2048, out=256, sampling="greedy", warmup=100, reps=3,
                                      first_ids=32)
    from superinfer.mpk.builders import fixture

    assert (fixture.SEQ_LEN, fixture.MAX_NEW) == (sc.PROTOCOL.prompt, sc.PROTOCOL.out)


def test_ttft_and_itl_from_coalesced_step_observations() -> None:
    # launch at 10.0; prompt 4, out 4: new tokens at steps 4..7. The poll at 10.5 saw steps 5 and 6 land together.
    timeline = [(10.0, -1), (10.1, 2), (10.2, 4), (10.3, 5), (10.5, 7)]
    got = sc.stats(timeline, prompt=4, out=4)
    assert got["ttft_s"] == pytest.approx(0.2) and got["end_s"] == pytest.approx(0.5) and got["complete"]
    assert got["itl_s"] == pytest.approx([0.1, 0.1, 0.1]) and got["single_steps"] == 1
    assert sc.stats([(0.0, -1), (1.0, 3)], prompt=4, out=4)["ttft_s"] is None  # never reached the prompt's end


@pytest.mark.parametrize("mode", ["spec_fixed", "spec_confidence"])
def test_spec_report_arithmetic_and_mode_timings(mode: str) -> None:
    protocol = sc.Protocol(prompt=4, out=11, reps=1)
    # First output at 10.1; then four iterations commit 3, 4, 2, 1 tokens (accepted drafts + one each).
    timeline = [(10.0, -1), (10.1, 4), (10.4, 7), (11.2, 11), (11.8, 13), (12.2, 14)]
    steps = [sc.VerificationStep((0.0, 0.2, 0.4), accepted_tokens=2),
             sc.VerificationStep((0.6, 0.8, 1.0), accepted_tokens=3),
             sc.VerificationStep((0.1, 0.3, 0.5, 0.7, 0.9), accepted_tokens=1),
             sc.VerificationStep((), accepted_tokens=0)]
    # Exercise the shared bench REPORT fields and their JSON representation, without an engine or device.
    report = json.loads(json.dumps(sc.report_metrics([sc.stats(timeline, protocol.prompt, protocol.out)], protocol,
                                                    mode=mode, verification_steps=steps), allow_nan=False))
    assert report["mode"] == mode and report["verification_steps"] == 4
    assert report["verified_tokens"] == 11 and report["rejected_tokens"] == 5
    assert report["accepted_tokens_per_step"] == 1.5
    buckets = report["acceptance_rate_by_confidence_bucket"]
    assert [(b["lower"], b["upper"]) for b in buckets] == [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1)]
    assert [b["verified_tokens"] for b in buckets] == [2, 2, 2, 2, 3]
    assert [b["accepted_tokens"] for b in buckets] == [2, 1, 0, 1, 2]
    assert [b["rejected_tokens"] for b in buckets] == [0, 1, 2, 1, 1]
    assert [b["acceptance_rate"] for b in buckets] == pytest.approx([1, 0.5, 0, 0.5, 2 / 3])
    accepted = sum(b["accepted_tokens"] for b in buckets)
    assert accepted == report["verified_tokens"] - report["rejected_tokens"] == 6
    assert report["accepted_tokens_per_step"] == sum(b["accepted_tokens"] for b in buckets) / len(steps)
    assert report["accepted_tokens_per_step"] == pytest.approx(
        sum(b["acceptance_rate"] * b["verified_tokens"] for b in buckets) / report["verification_steps"])
    assert sum(b["verified_tokens"] for b in buckets) == report["verified_tokens"]
    assert sum(b["rejected_tokens"] for b in buckets) == report["rejected_tokens"]
    # ITL samples: 100 ms x 3, 200 ms x 4, 300 ms x 2, 400 ms x 1; ten decode tokens in 2.1 s.
    assert report["itl_p50_ms"] == 200 and report["itl_p95_ms"] == 355
    assert report["decode_tok_s"] == 4.76 and report["ttft_ms"] == 100


def test_spec_report_empty_buckets_and_unobserved_acceptance() -> None:
    report = sc.report_metrics([], sc.PROTOCOL, mode="spec_confidence", verification_steps=[])
    assert report["accepted_tokens_per_step"] is None
    assert report["verified_tokens"] == report["rejected_tokens"] == 0
    assert all(b["acceptance_rate"] is None for b in report["acceptance_rate_by_confidence_bucket"])
    assert all(report[field] is None for field in ("itl_p50_ms", "itl_p95_ms", "decode_tok_s"))
    with pytest.raises(ValueError, match="require verification records"):
        sc.report_metrics([], sc.PROTOCOL, mode="spec_fixed")


@pytest.mark.parametrize("step", [sc.VerificationStep((0.5,), -1), sc.VerificationStep((0.5,), 2),
                                 sc.VerificationStep((float("nan"),), 0), sc.VerificationStep((1.1,), 0)])
def test_spec_report_refuses_invalid_verification_records(step: sc.VerificationStep) -> None:
    with pytest.raises(ValueError):
        sc.report_metrics([], sc.PROTOCOL, mode="spec_fixed", verification_steps=[step])


def _report(**over: object) -> dict:
    p = sc.DRY_PROTOCOL
    base = {"runtime": "cpu", "out_lengths": [p.out] * p.reps, "out_of_vocab": [], "deterministic": True,
            "drift": [], "ttft_ms": 1.0, "itl_p50_ms": 1.0, "itl_p95_ms": 1.0, "decode_tok_s": 1.0, "e2e_tok_s": 1.0,
            "peak_hbm_bytes": None, "itl_resolution": 1.0, "collectives_per_token": 0, "first_ids": list(range(p.first_ids))}
    return {**base, **over}


@pytest.mark.parametrize("over, runtime, reason", [
    ({}, "cpu", None),
    ({"runtime": "cpu"}, "mirage", "runtime cpu, expected mirage"),
    ({"out_lengths": [8, 7, 8]}, "cpu", "output lengths [8, 7, 8]"),
    ({"deterministic": False, "drift": ["rep 2"]}, "cpu", "differs between requests (rep 2"),
    ({"itl_p95_ms": None, "itl_resolution": 0.0}, "cpu", "not measured: itl_p95_ms"),
    ({"runtime": "mirage"}, "mirage", "not measured: peak_hbm_bytes"),
])
def test_the_verdict_names_the_first_thing_wrong(over, runtime, reason) -> None:
    got = sc.judge(_report(**over), sc.DRY_PROTOCOL, runtime=runtime)
    assert got == reason if reason is None else reason in got


def test_a_reduced_or_values_free_fixture_is_refused_for_the_smoke(tmp_path) -> None:
    from superinfer.mpk.builders import fixture

    fixture.write_fixture(tmp_path / "fx", experts=2, values=False)
    with pytest.raises(sc.Refused, match="not the full fixture with values"):
        sc.ensure_fixture(tmp_path / "fx")


def test_without_an_sm90_card_the_smoke_fails_in_one_line_and_writes_nothing(tmp_path, capsys) -> None:
    problem = sc.device_problem(sc.fixture_device_bytes())
    if problem is None:
        pytest.skip("an SM90 card with room for the fixture is visible")
    assert sc.main(["smoke", "--fixture", str(tmp_path / "fx")]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("SMOKE-W4A8: FAIL ") and "nothing written or launched" in last
    assert not (tmp_path / "fx").exists()


def test_the_dry_run_passes_with_every_g6_field(tmp_path, capsys, monkeypatch) -> None:
    # every check but Engram's: the fixture holds release layer 1, an Engram layer, which main's wiring refuses
    # (tests/mpk/test_bench_layouts.py holds the refusal itself)
    from superinfer.mpk.adapters.mirage import wire

    monkeypatch.setattr(wire, "require_engram_support", lambda plan: None)
    assert sc.main(["smoke", "--dry-run", "--report", str(tmp_path / "r.jsonl")]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1].startswith("SMOKE-W4A8: DRY-RUN PASS mpk/cpu bf16 activations, w4a8 weights, in 16 out 8")
    assert any(line.startswith("DRY map: 0 unmapped ops") and "packed refusal none" in line for line in lines)
    assert any(line.startswith("DRY wiring: 196 ops resolve, unwired kinds none") for line in lines)
    report = json.loads((tmp_path / "r.jsonl").read_text())
    for field in ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "e2e_tok_s", "peak_hbm_bytes", "first_ids",
                  "engine", "runtime", "dtype", "weights", "protocol", "mode", "accepted_tokens_per_step",
                  "acceptance_rate_by_confidence_bucket", "verified_tokens", "rejected_tokens"):
        assert field in report, field
    assert report["mode"] == "base" and report["accepted_tokens_per_step"] == 0
    assert report["verified_tokens"] == report["rejected_tokens"] == 0
    assert all(b["verified_tokens"] == 0 and b["acceptance_rate"] is None
               for b in report["acceptance_rate_by_confidence_bucket"])
    assert (report["engine"], report["runtime"], report["dtype"], report["weights"]) == ("mpk", "cpu", "bf16", "w4a8")
    assert len(report["first_ids"]) == 8 and report["deterministic"] and report["itl_resolution"] == 1.0


@pytest.mark.gpu
def test_the_step_poller_observes_a_running_launch_from_a_side_stream() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from superinfer.mpk.adapters.mirage.wire import _StepPoller

    step = torch.zeros(1, dtype=torch.int32, device="cuda")
    timeline: list[tuple[float, int]] = []
    poller = _StepPoller(torch, step, timeline)
    torch.cuda.synchronize()
    poller.start()
    for s in range(1, 41):  # a stand-in launch: the default stream advances step, one value per ~2 ms
        torch.cuda._sleep(2_000_000)
        step.fill_(s)
    torch.cuda.synchronize()
    poller.stop()
    steps = [s for _, s in timeline]
    assert steps[0] == -1 and steps[-1] == 40 and steps[1:] == sorted(steps[1:])
    assert len(steps) > 30, steps  # nearly every step seen while the stream was still running
    got = sc.stats(timeline, prompt=1, out=40)
    assert got["complete"] and got["single_steps"] > 25

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only black-box validation; run with .venv/bin/python -I on this file."""

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_cli(command, expected, *, fails=False):
    result = subprocess.run(command, capture_output=True, text=True, timeout=35)
    assert (result.returncode != 0) == fails, result.stdout + result.stderr
    assert expected in result.stdout + result.stderr, result.stdout + result.stderr


def check_reporting(out, engine):
    """Reject missing evidence, counter resets, and mismatched effective settings."""
    out.mkdir()
    settings = (
        {
            "speculative_algorithm": "DSPARK",
            "speculative_num_draft_tokens": 6,
            "moe_runner_backend": "humming",
            "speculative_moe_runner_backend": "humming",
            "enable_decoder_swa_bounded_replay": False,
            "context_length": 1048576,
            "tp_size": 4,
            "ep_size": 1,
            "avg_spec_accept_length": 4,
        }
        if engine == "sglang"
        else {
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "standard",
            "enable_adaptive_verification": False,
            "tensor_parallel_size": 4,
        }
    )

    def write_settings():
        if engine == "sglang":
            for phase in ("before", "after"):
                (out / f"server-info-{phase}.json").write_text(json.dumps(settings))
        else:
            (out / "serve.log").write_text(f"non-default args: {settings!r}\n")

    names = [
        "generation_tokens_total",
        "spec_verify_calls_total"
        if engine == "sglang"
        else "spec_decode_num_drafts_total",
        "num_requests_total" if engine == "sglang" else "request_success_total",
    ]
    if engine == "vllm":
        names.append("spec_decode_num_accepted_tokens_total")

    def metrics(values):
        return "".join(
            f'{engine}:{name}{{model="fixture"}} {value}\n'
            for name, value in zip(names, values)
        )

    before = out / "metrics-before.txt"
    after = out / "metrics-after.txt"
    before.write_text(metrics([10] * len(names)))
    after.write_text(metrics([30, 15, 12, 25]))
    (out / "profile_export_aiperf.json").write_text(
        json.dumps(
            {"output_token_throughput_per_user": {"count": 2, "p50": 100, "avg": 110}}
        )
    )
    write_settings()
    command = [sys.executable, "-I", str(HERE / "report_acceptance.py"), str(out)]
    command += ["--engine", engine]
    run_cli(command + ["--preflight"], "EFFECTIVE-CONFIG AND SMOKE-COUNTERS PASS")
    run_cli(command, "EXTERNAL-ACCEPTANCE PASS")
    summary_path = out / "acceptance-summary.json"
    summary = json.loads(summary_path.read_text())
    assert summary["engine"] == engine
    assert summary["counter_deltas"]["spec_verify_calls_total"] == 5
    assert summary["emitted_tokens_per_verify_call"] == 4
    assert summary["p50_tokens_per_second_per_user"] == 100
    if engine == "vllm":
        assert summary["accepted_draft_plus_bonus_length_from_counter_deltas"] == 4
    else:
        assert summary["server_pooled_accept_length_by_reported_scheduler"] == [4]
    summary_path.unlink()

    before.write_text(metrics([10]))
    run_cli(
        command + ["--preflight"], f"missing counter {engine}:{names[1]}", fails=True
    )
    before.write_text(metrics([10] * len(names)))
    after.write_text(metrics([30, 9, 12, 25]))
    run_cli(command, "('spec_verify_calls_total', 10.0, 9.0)", fails=True)
    assert not summary_path.exists()
    after.write_text(metrics([30, 15, 12, 25]))
    key = "tp_size" if engine == "sglang" else "tensor_parallel_size"
    for value in (None, 2):
        if value is None:
            del settings[key]
        else:
            settings[key] = value
        write_settings()
        run_cli(command + ["--preflight"], key, fails=True)


def check_cleanup(out):
    """Terminate only a freshly owned setsid group; cleaning it again is harmless."""
    process = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        assert os.getpgid(process.pid) == os.getsid(process.pid) == process.pid
        assert process.pid != os.getpgrp()
        command = ["bash", str(HERE / "cleanup_owned_group.sh"), str(process.pid)]
        run_cli(command + [str(out / "cleanup.log")], "CLEANUP PASS")
        assert process.wait(timeout=5) == -signal.SIGTERM
        run_cli(command + [str(out / "cleanup-dead.log")], "CLEANUP PASS")
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)


def main():
    with tempfile.TemporaryDirectory(prefix="real-load-helpers-") as directory:
        out = Path(directory)
        for engine in ("vllm", "sglang"):
            check_reporting(out / engine, engine)
        check_cleanup(out)
    print("PASS: both reporting CLIs, rejected mutants, owned-group cleanup and retry")


if __name__ == "__main__":
    main()

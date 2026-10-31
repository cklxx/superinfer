# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU CLI checks: complete fixed replay passes; corrupt populations fail closed."""

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

kit = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("real_load", kit / "real_load.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root = Path(tempfile.mkdtemp(prefix="real-load-validation-"))
requests = [
    {"key": "trace-a-2", "isl": 65536, "max_tokens": 64},
    {"key": "trace-b-8", "isl": 140000, "max_tokens": 128},
]
records = []
for i, request in enumerate(requests):
    records.append(
        {
            "metadata": {
                "benchmark_phase": "profiling",
                "request_start_ns": i,
                "conversation_id": request["key"],
                "turn_index": 0,
            },
            "metrics": {
                "input_sequence_length": {"value": request["isl"]},
                "output_sequence_length": {"value": request["max_tokens"]},
                "output_token_throughput_per_user": {"value": 300 + 100 * i},
            },
        }
    )
delta = dict(
    drafts=40,
    accepted=100,
    generation=192,
    requests=2,
    decode_seconds=0.4,
    decode_requests=2,
    preemptions=0,
)


def run(name, mutate=None, ok=False):
    out = root / name
    out.mkdir()
    (out / "aiperf_artifacts").mkdir()
    rows, changes, summary = copy.deepcopy(records), dict(delta), {}
    if mutate:
        mutate(rows, changes, summary)
    (out / "real-manifest.json").write_text(json.dumps({"requests": requests}))
    for phase in ["before", "after"]:
        text = "\n".join(
            f"{v} {100 if phase == 'before' else 100 + changes[k]}"
            for k, v in module.COUNTERS.items()
        )
        (out / f"real-metrics-{phase}.txt").write_text(text)
    (out / "aiperf_artifacts/profile_export.jsonl").write_text(
        "\n".join(map(json.dumps, rows))
    )
    (out / "aiperf_artifacts/profile_export_aiperf.json").write_text(
        json.dumps(summary)
    )
    result = subprocess.run(
        [sys.executable, "-I", str(kit / "real_load.py"), "report", str(out)],
        text=True,
        capture_output=True,
    )
    (out / "cli.txt").write_text(result.stdout + result.stderr)
    assert (result.returncode == 0) == ok, (name, result.stdout, result.stderr)
    if ok:
        report = json.loads((out / "real-load-summary.json").read_text())
        assert report["accepted_draft_plus_bonus_length_from_counter_deltas"] == 3.5
        assert abs(report["pooled_decode_wall_ms_per_verify_call"] - 10) < 1e-10
        assert report["p50_tokens_per_second_per_user"] == 350
        assert len(report["per_isl_band"]) == 2
        assert (
            subprocess.run(
                [sys.executable, "-I", str(kit / "real_load.py"), "report", str(out)],
                capture_output=True,
            ).returncode
            != 0
        )
    print(name, "PASS")


run("complete", ok=True)
run("order", lambda r, c, s: r[0]["metadata"].update(request_start_ns=2))
run("partial", lambda r, c, s: r.pop())
run("isl", lambda r, c, s: r[0]["metrics"]["input_sequence_length"].update(value=60000))
run("osl", lambda r, c, s: r[0]["metrics"]["output_sequence_length"].update(value=63))
run(
    "nan",
    lambda r, c, s: r[0]["metrics"]["output_token_throughput_per_user"].update(
        value=float("nan")
    ),
)
run("reset", lambda r, c, s: c.update(drafts=-1))
run("wrong-population", lambda r, c, s: c.update(requests=3))
run("preempted", lambda r, c, s: c.update(preemptions=1))
run("invalid-al", lambda r, c, s: c.update(accepted=300))
run("client-error", lambda r, c, s: s.update(error_summary=[{"error": "failed"}]))
run("cancelled", lambda r, c, s: r[0]["metadata"].update(was_cancelled=True))
print(root)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize external real acceptance without treating it as synthetic AL parity."""

import argparse
import json
import math
from pathlib import Path

import regex as re


def metric_sum(path, name):
    values = []
    pattern = re.compile(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([^\s]+)")
    for line in path.read_text().splitlines():
        match = pattern.match(line)
        if match:
            values.append(float(match[1]))
    if not values:
        raise ValueError(f"missing counter {name} in {path}")
    assert all(math.isfinite(x) and x >= 0 for x in values), (name, values)
    return sum(values)


def find_key(value, key):
    if isinstance(value, dict):
        if key in value:
            yield value[key]
        for child in value.values():
            yield from find_key(child, key)
    elif isinstance(value, list):
        for child in value:
            yield from find_key(child, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--engine", choices=("sglang", "vllm"), default="sglang")
    args = parser.parse_args()
    out = args.out
    phase = "before" if args.preflight else "after"
    if args.engine == "sglang":
        info = json.loads((out / f"server-info-{phase}.json").read_text())
        settings = (
            ("speculative_algorithm", "DSPARK"),
            ("speculative_num_draft_tokens", 6),
            ("moe_runner_backend", "humming"),
            ("speculative_moe_runner_backend", "humming"),
            ("enable_decoder_swa_bounded_replay", False),
            ("context_length", 1048576),
            ("tp_size", 4),
            ("ep_size", 1),
        )
        for key, expected in settings:
            values = list(find_key(info, key))
            assert values and all(x == expected for x in values), (key, values)
        metrics = {
            name: "sglang:" + name
            for name in (
                "generation_tokens_total",
                "spec_verify_calls_total",
                "num_requests_total",
            )
        }
    else:
        # Rust server_info exposes frontend config, not the full engine config.
        lines = (out / "serve.log").read_text(errors="replace").splitlines()
        launch = next(line for line in lines if "non-default args:" in line)
        for marker in (
            "'method': 'dspark'",
            "'num_speculative_tokens': 5",
            "'draft_sample_method': 'probabilistic'",
            "'rejection_sample_method': 'standard'",
            "'enable_adaptive_verification': False",
            "'tensor_parallel_size': 4",
        ):
            assert marker in launch, marker
        metrics = {
            "generation_tokens_total": "vllm:generation_tokens_total",
            "spec_verify_calls_total": "vllm:spec_decode_num_drafts_total",
            "num_requests_total": "vllm:request_success_total",
            "accepted_draft_tokens_total": "vllm:spec_decode_num_accepted_tokens_total",
        }
    if args.preflight:
        for name, metric in metrics.items():
            value = metric_sum(out / "metrics-before.txt", metric)
            assert value > 0 or name == "accepted_draft_tokens_total", (name, value)
        print("EFFECTIVE-CONFIG AND SMOKE-COUNTERS PASS")
        return
    profile = json.loads((out / "profile_export_aiperf.json").read_text())
    lengths = (
        list(find_key(info, "avg_spec_accept_length"))
        if args.engine == "sglang"
        else []
    )
    if args.engine == "sglang":
        assert lengths and all(math.isfinite(x) and 1 <= x <= 6 for x in lengths), (
            lengths
        )
    deltas = {}
    for name, metric in metrics.items():
        before = metric_sum(out / "metrics-before.txt", metric)
        after = metric_sum(out / "metrics-after.txt", metric)
        assert after >= before, (name, before, after)
        deltas[name] = after - before
    assert deltas["spec_verify_calls_total"] > 0, deltas
    accepted_al = None
    if args.engine == "vllm":
        accepted_al = (
            1
            + deltas["accepted_draft_tokens_total"] / deltas["spec_verify_calls_total"]
        )
        assert 1 <= accepted_al <= 6, accepted_al
    assert not profile.get("error_summary"), profile.get("error_summary")
    tput = profile["output_token_throughput_per_user"]
    assert tput["count"] > 0 and all(
        math.isfinite(tput[k]) and tput[k] > 0 for k in ("p50", "avg")
    ), tput
    result = {
        "engine": args.engine,
        "p50_tokens_per_second_per_user": tput["p50"],
        "mean_tokens_per_second_per_user": tput["avg"],
        "throughput_sample_count": tput["count"],
        "server_pooled_accept_length_by_reported_scheduler": lengths,
        "accepted_draft_plus_bonus_length_from_counter_deltas": accepted_al,
        "acceptance_scope": (
            "server lifetime through latest scheduler reporting interval; "
            "includes smoke and agentx warmup, not just profiling"
            if args.engine == "sglang"
            else "counter delta: whole agentx invocation including warmup, excluding "
            "smoke, through latest stats publication; 1 + accepted/drafts"
        ),
        "counter_deltas": deltas,
        "emitted_tokens_per_verify_call": deltas["generation_tokens_total"]
        / deltas["spec_verify_calls_total"],
        "counter_scope": (
            "whole agentx invocation including warmup, excluding smoke; "
            "emitted-token ratio includes first-token and truncation effects, "
            "not pure accepted-draft AL. SGLang counters update on completed "
            "requests; vLLM token/spec counters update with engine statistics."
        ),
        "synthetic_acceptance": False,
        "gpu_step_time_measured": False,
        "note": (
            "Do not infer GPU step time by dividing per-request p50 throughput "
            "by pooled acceptance. A slower external run does not prove "
            "700 tok/s impossible."
        ),
    }
    path = out / "acceptance-summary.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("EXTERNAL-ACCEPTANCE PASS")


if __name__ == "__main__":
    main()

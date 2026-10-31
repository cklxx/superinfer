# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare and validate frozen recorded trajectory-prefix serving replay."""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

import regex as re

LABEL = (
    "recorded SWE-smith agent trajectory prefixes (generated tasks), not live traffic"
)
COUNTERS = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    "generation": "vllm:generation_tokens_total",
    "requests": "vllm:request_success_total",
    "decode_seconds": "vllm:request_decode_time_seconds_sum",
    "decode_requests": "vllm:request_decode_time_seconds_count",
    "preemptions": "vllm:num_preemptions_total",
}
BANDS = [16384, 32768, 65536, 100000, 131072, 200000, 262145]


def dump(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, ensure_ascii=False)
        stream.write("\n")


def api(url, route, data=None):
    req = urllib.request.Request(
        url.rstrip("/") + route,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def counters(text):
    result = {}
    for key, name in COUNTERS.items():
        matches = re.findall(
            r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+(\S+)", text, re.M
        )
        if not matches:
            raise ValueError(f"missing counter {name}")
        values = list(map(float, matches))
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError(f"invalid counter {name}: {values}")
        result[key] = sum(values)
    return result


def snapshot(url):
    with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=15) as r:
        return r.read().decode()


def check_launch(out):
    launch = next(
        line
        for line in (out / "serve.log").read_text(errors="replace").splitlines()
        if "non-default args:" in line
    )
    for marker in (
        "'method': 'dspark'",
        "'num_speculative_tokens': 5",
        "'draft_sample_method': 'probabilistic'",
        "'rejection_sample_method': 'standard'",
        "'enable_adaptive_verification': False",
        "'tensor_parallel_size': 4",
    ):
        if marker not in launch:
            raise ValueError(f"wrong serving configuration: missing {marker}")


def prepare(kit, out, url, smoke=False):
    check_launch(out)

    def normalize(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    actual = {
        normalize(d.metadata["Name"]): d.version
        for d in importlib.metadata.distributions()
    }
    expected = dict(
        (normalize(name), version)
        for name, version in (
            line.split("==", 1)
            for line in (kit / "client-freeze.txt").read_text().splitlines()
        )
    )
    dump(out / "real-client-packages.json", actual)
    assert actual == expected, "client dependency set differs from pinned freeze"
    manifest = json.loads((kit / "manifest.json").read_text())
    manifest["smoke_first_two"] = smoke
    if smoke:
        manifest["requests"] = manifest["requests"][:2]
        manifest["source_full_profile"] = manifest.pop("profile", None)
    archive = kit / "histories.json.gz"
    assert (
        hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["histories_sha256"]
    )
    with gzip.open(archive, "rt") as stream:
        histories = json.load(stream)
    model = api(url, "/v1/models")["data"][0]["id"]
    config_path = Path(model) / "generation_config.json"
    assert Path(model).is_dir(), f"served model must identify pinned snapshot: {model}"
    assert Path(model).name == "314113f8a7dadb388215396ba5fbee2c610a04d6", model
    generation = json.loads(config_path.read_text()) if config_path.exists() else {}
    assert generation.get("temperature", 1.0) == 1.0, generation
    assert generation.get("top_p", 1.0) == 1.0, generation
    assert (
        hashlib.sha256((Path(model) / "tokenizer.json").read_bytes()).hexdigest()
        == manifest["tokenizer_sha256"]
    )
    dump(
        out / "real-load-generation.json",
        {
            "label": LABEL,
            "model": model,
            "generation_config": generation,
            "temperature": "server default (1.0); omitted from request",
            "top_p": "server default (1.0); omitted from request",
        },
    )
    sessions = []
    for row in manifest["requests"]:
        history = histories[row["traj_id"]]
        messages = history[: row["message_index"]]
        assert messages[-1]["role"] == "user"
        payload = {
            "model": model,
            "messages": messages,
            "n": 1,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": row["max_tokens"],
            "ignore_eos": True,
        }
        sessions.append({"session_id": row["key"], "payloads": [payload]})
    # Check native framing against the real serving endpoint before GPU work.
    probes = {0, len(sessions) - 1}
    for lo, hi in zip(BANDS, BANDS[1:]):
        candidates = [
            i for i, r in enumerate(manifest["requests"]) if lo <= r["isl"] < hi
        ]
        if candidates:
            probes.add(max(candidates, key=lambda i: manifest["requests"][i]["isl"]))
    checked = []
    for i in sorted(probes):
        payload = sessions[i]["payloads"][0]
        count = api(
            url,
            "/tokenize",
            {
                "model": model,
                "messages": payload["messages"],
                "add_generation_prompt": True,
            },
        )["count"]
        expected = manifest["requests"][i]["isl"]
        assert count == expected, (i, count, expected)
        checked.append({"index": i, "tokens": count})
    dump(out / "real-load-tokenize-check.json", checked)
    dump(out / "real-inputs.json", {"data": sessions})
    dump(out / "real-manifest.json", manifest)
    config = {
        "schemaVersion": "2.0",
        "randomSeed": 42,
        "benchmark": {
            "model": model,
            "endpoint": {
                "url": url.rstrip("/") + "/v1/chat/completions",
                "type": "chat",
                "streaming": True,
                "timeout": 180,
                "useServerTokenCount": True,
            },
            "dataset": {
                "type": "file",
                "path": str(out / "real-inputs.json"),
                "format": "inputs_json",
                "sampling": "sequential",
            },
            "phases": {
                "type": "concurrency",
                "concurrency": 1,
                "requests": len(sessions),
            },
            "artifacts": {
                "dir": str(out / "aiperf_artifacts"),
                "summary": ["json"],
                "records": ["jsonl"],
            },
        },
    }
    # JSON is valid YAML, accepted by agentx --config without scenario defaults.
    dump(out / "real-config.yaml", config)
    api(
        url,
        "/v1/completions",
        {
            "model": model,
            "prompt": "Explain a hash table.",
            "max_tokens": 32,
            "ignore_eos": True,
        },
    )
    time.sleep(6)
    text = snapshot(url)
    counters(text)
    (out / "real-metrics-before.txt").write_text(text)
    print(LABEL, flush=True)
    print(f"REAL-LOAD prepared: {len(sessions)} fixed ordered requests", flush=True)


def finish(out, url):
    manifest = json.loads((out / "real-manifest.json").read_text())
    before = counters((out / "real-metrics-before.txt").read_text())
    # Wait for completed-request statistics, then one further publication period.
    for _ in range(12):
        text = snapshot(url)
        now = counters(text)
        if now["decode_requests"] - before["decode_requests"] == len(
            manifest["requests"]
        ):
            time.sleep(6)
            text = snapshot(url)
            break
        time.sleep(1)
    (out / "real-metrics-after.txt").write_text(text)
    report(out)


def report(out):
    manifest = json.loads((out / "real-manifest.json").read_text())
    before = counters((out / "real-metrics-before.txt").read_text())
    after = counters((out / "real-metrics-after.txt").read_text())
    delta = {k: after[k] - before[k] for k in before}
    assert all(v >= 0 for v in delta.values()), delta
    expected = manifest["requests"]
    summary = json.loads(
        (out / "aiperf_artifacts/profile_export_aiperf.json").read_text()
    )
    assert not summary.get("error_summary") and not summary.get("was_cancelled")
    assert delta["generation"] == sum(r["max_tokens"] for r in expected), delta
    assert delta["requests"] == delta["decode_requests"] == len(expected), delta
    assert delta["drafts"] > 0 and delta["preemptions"] == 0, delta
    rows = [
        json.loads(line)
        for line in (out / "aiperf_artifacts/profile_export.jsonl")
        .read_text()
        .splitlines()
    ]
    rows = sorted(
        (r for r in rows if r["metadata"]["benchmark_phase"] == "profiling"),
        key=lambda r: r["metadata"]["request_start_ns"],
    )
    assert len(rows) == len(expected), (len(rows), len(expected))
    measured = []
    for r, want in zip(rows, expected):
        meta, metrics = r["metadata"], r["metrics"]
        assert (meta["conversation_id"], meta["turn_index"]) == (want["key"], 0)
        assert (
            not r.get("error")
            and not meta.get("was_cancelled")
            and not meta.get("context_overflow_skip")
        )

        def value(name, metrics=metrics):
            v = metrics[name]["value"]
            assert math.isfinite(v) and v > 0, (name, v)
            return v

        assert value("input_sequence_length") == want["isl"]
        assert value("output_sequence_length") == want["max_tokens"]
        measured.append(
            {
                "key": want["key"],
                "isl": want["isl"],
                "osl": want["max_tokens"],
                "tok_s": value("output_token_throughput_per_user"),
            }
        )

    def stats(values):
        return {
            "count": len(values),
            "p50_tokens_per_second_per_user": statistics.median(values),
            "mean_tokens_per_second_per_user": statistics.mean(values),
        }

    bands = {}
    for lo, hi in zip(BANDS, BANDS[1:]):
        values = [r["tok_s"] for r in measured if lo <= r["isl"] < hi]
        if values:
            bands[f"[{lo},{hi})"] = stats(values)
    al = 1 + delta["accepted"] / delta["drafts"]
    assert 1 <= al <= 6, al
    result = {
        "label": LABEL,
        "measurement": "MEASURED",
        "result_scope": (
            "first-two-request smoke, not full-load performance"
            if manifest.get("smoke_first_two")
            else "full fixed request list"
        ),
        "smoke_first_two": manifest.get("smoke_first_two", False),
        **stats([r["tok_s"] for r in measured]),
        "per_isl_band": bands,
        "counter_deltas": delta,
        "accepted_draft_plus_bonus_length_from_counter_deltas": al,
        "pooled_decode_wall_ms_per_verify_call": 1000
        * delta["decode_seconds"]
        / delta["drafts"],
        "step_proxy_scope": (
            "Sum of completed-request last-token minus first-token wall times / "
            "verify counter delta; b1 proxy, not GPU kernel time. Excludes "
            "first-token interval; publication and boundary effects remain."
        ),
        "acceptance_scope": (
            "Whole fixed request list; smoke excluded; no client warmup; "
            "normal metric publication boundaries."
        ),
        "accuracy_certification": False,
        "manifest_sha256": hashlib.sha256(
            (out / "real-manifest.json").read_bytes()
        ).hexdigest(),
        "request_keys": [[r["key"], 0] for r in measured],
    }
    dump(out / "real-load-summary.json", result)
    print(LABEL)
    print(
        "REAL-LOAD PASS: output token throughput per user "
        f"p50={result['p50_tokens_per_second_per_user']:.4f} "
        f"mean={result['mean_tokens_per_second_per_user']:.4f} "
        f"tokens/sec/user; AL={al:.6f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "finish", "report"])
    parser.add_argument("out", type=Path)
    parser.add_argument("url", nargs="?", default="http://localhost:8000")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "reports/data/real-load",
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "prepare":
        prepare(args.data_dir, out, args.url, args.smoke)
    elif args.mode == "finish":
        finish(out, args.url)
    else:
        report(out)


if __name__ == "__main__":
    main()

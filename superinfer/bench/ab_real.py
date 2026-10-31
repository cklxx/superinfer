# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative-decoding e2e A/B from per-arm output dirs, base first.

Per arm: wall time per draft call (sum of aiperf decode_duration over all rows / draft
calls, draft calls = serve.log SpecDecoding Drafted / k), pooled acceptance length for
that counter window, and the median per-request tok/s ratio vs the base arm. The
wall-per-draft figure is a proxy, not GPU step latency (verification-protocol.md §2):
it includes host gaps and the counter window is not reconciled with the requests.
Profiling rows pair by request order and are checked on (conversation_id, turn_index)
and ISL within 1% (multi-turn ISL carries earlier outputs, so it drifts by a few tokens
across arms); mismatches print.

Each dir needs profile_export.jsonl (collect_aiperf.py) and serve.log.
"""

import argparse
import json
import statistics
from pathlib import Path

import regex as re

DRAFT = re.compile(
    r"SpecDecoding metrics:.*?Accepted: (\d+) tokens, Drafted: (\d+) tokens"
)
NAN = float("nan")


def load_arm(path: Path, k: int) -> dict:
    with (path / "profile_export.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    rows = [r for r in rows if "decode_duration" in r["metrics"]]
    decode_ms = sum(r["metrics"]["decode_duration"]["value"] for r in rows)
    accepted = drafted = 0
    with (path / "serve.log").open(errors="replace") as stream:
        for line in stream:
            if m := DRAFT.search(line):
                accepted += int(m[1])
                drafted += int(m[2])
    calls = drafted / k
    profiling = sorted(
        (r for r in rows if r["metadata"]["benchmark_phase"] == "profiling"),
        key=lambda r: r["metadata"]["request_start_ns"],
    )
    requests = []
    for r in profiling:
        meta, metrics = r["metadata"], r["metrics"]
        decode_s = metrics["decode_duration"]["value"] / 1e3
        osl = metrics["output_sequence_length"]["value"]
        requests.append(
            (
                (meta.get("conversation_id"), meta.get("turn_index")),
                metrics["input_sequence_length"]["value"],
                (osl - 1) / decode_s if decode_s > 0 else NAN,
            )
        )
    return {
        "name": path.name,
        "wall_per_draft_us": 1e3 * decode_ms / calls if calls else NAN,
        "al": (accepted + calls) / calls if calls else NAN,
        "calls": int(calls),
        "requests": requests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", type=Path, nargs="+", help="output dirs, base first")
    parser.add_argument("--k", type=int, default=5, help="num_speculative_tokens")
    args = parser.parse_args()
    arms = [load_arm(path, args.k) for path in args.arms]
    base = arms[0]
    print(
        f"{'arm':>10} {'wall/draft us':>13} {'pooled AL':>9} {'drafts':>7} {'n':>4} "
        f"{'tok/s p50':>9} {'ratio med':>9} {'wall/draft vs base %':>20}"
    )
    for arm in arms:
        tps = [t for *_, t in arm["requests"] if t == t]
        pairs = list(zip(base["requests"], arm["requests"]))
        bad = sum(x[0] != y[0] or abs(x[1] - y[1]) > 0.01 * x[1] for x, y in pairs)
        ratios = [y[2] / x[2] for x, y in pairs if x[2] == x[2] and y[2] == y[2]]
        ratio = statistics.median(ratios) if ratios else NAN
        p50 = statistics.median(tps) if tps else NAN
        proxy = 100 * (arm["wall_per_draft_us"] / base["wall_per_draft_us"] - 1)
        print(
            f"{arm['name']:>10} {arm['wall_per_draft_us']:13.1f} {arm['al']:9.3f} "
            f"{arm['calls']:7d} {len(tps):4d} {p50:9.1f} {ratio:9.4f} {proxy:20.2f}"
            + (f"  ISL MISMATCH {bad}/{len(pairs)}" if bad else "")
            + (
                f"  COUNT {len(arm['requests'])} vs base {len(base['requests'])}"
                if len(arm["requests"]) != len(base["requests"])
                else ""
            )
        )


if __name__ == "__main__":
    main()

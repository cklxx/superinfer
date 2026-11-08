# SPDX-License-Identifier: Apache-2.0
"""Closed-loop throughput and SLO-goodput measurement for an OpenAI endpoint.

For each concurrency level this submits a fixed number of streaming requests with that
many workers and reports aggregate output tokens/s (server-reported `usage`), request/s,
and goodput at an SLO: a request counts only if TTFT <= `--slo-ttft-ms` and its median
inter-token interval <= `--slo-itl-ms`. Goodput is reported in requests/s and output
tokens/s, and cost per million output tokens is computed from both raw and goodput
tokens when `--dollars-per-hour` is set.

This is the throughput axis: it says what the endpoint can process, not how fast one
user is. Serving performance (TTFT, ITL, time per task) is `run_perf.py`; speculative
acceptance is `superinfer/bench/drafter_replay` (CPU replay on real traces) and the
accept-repeat job (device, three interleaved repeats).

Example:
    python superinfer/eval/aa/perf/load_throughput.py --base-url http://127.0.0.1:8000 \
        --model deepseek-ai/DeepSeek-V4.1-Flash --input-len 1024 --output-len 256 \
        --concurrency 1,4,8 --num-requests 16 --slo-ttft-ms 1000 --slo-itl-ms 50 \
        --dollars-per-hour 29.39 --json-out throughput.json

"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from superinfer.eval.aa.perf import run_perf as perf


def meets_slo(
    result: perf.RequestResult, ttft_slo_ms: float, itl_slo_ms: float
) -> bool:
    """A request is good only if it succeeded and both latency limits hold."""
    if result.error is not None or result.ttft_s is None:
        return False
    if result.ttft_s * 1000.0 > ttft_slo_ms:
        return False
    if result.itls_s:
        return statistics.median(result.itls_s) * 1000.0 <= itl_slo_ms
    return True


def run_level(
    base_url: str,
    model: str,
    input_len: int,
    output_len: int,
    concurrency: int,
    num_requests: int,
    slo_ttft_ms: float,
    slo_itl_ms: float,
    dollars_per_hour: float = 0.0,
    temperature: float = 0.0,
    ignore_eos: bool = False,
    timeout: float = 3600.0,
    metrics_url: str | None = None,
) -> dict:
    """Run one concurrency level and return its aggregate and goodput numbers."""
    prompt = perf.build_prompt(input_len)

    def one(_: int) -> perf.RequestResult:
        return perf.stream_request(
            base_url=base_url,
            model=model,
            prompt=prompt,
            max_tokens=output_len,
            input_len_target=input_len,
            temperature=temperature,
            ignore_eos=ignore_eos,
            timeout=timeout,
        )

    hits_before, queries_before = (
        perf.scrape_prefix_cache(metrics_url) if metrics_url else (None, None)
    )
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, range(num_requests)))
    duration = time.perf_counter() - started
    hits_after, queries_after = (
        perf.scrape_prefix_cache(metrics_url) if metrics_url else (None, None)
    )
    cache_rate = None
    if (
        None not in (hits_before, queries_before, hits_after, queries_after)
        and queries_after > queries_before
    ):
        cache_rate = (hits_after - hits_before) / (queries_after - queries_before)

    ok = [row for row in results if row.error is None]
    good = [row for row in ok if meets_slo(row, slo_ttft_ms, slo_itl_ms)]
    tokens = sum(row.output_tokens or 0 for row in ok)
    good_tokens = sum(row.output_tokens or 0 for row in good)
    summary = perf.summarize(results)

    level = {
        "concurrency": concurrency,
        "num_requests": num_requests,
        "duration_s": duration,
        "ok": len(ok),
        "errors": len(results) - len(ok),
        "output_tokens": tokens,
        "agg_tps": tokens / duration if duration else 0.0,
        "req_per_s": len(ok) / duration if duration else 0.0,
        "good_requests": len(good),
        "goodput_tps": good_tokens / duration if duration else 0.0,
        "goodput_req_per_s": len(good) / duration if duration else 0.0,
        "ttft_ms_p50": summary["ttft_ms_p50"],
        "ttft_ms_p95": summary["ttft_ms_p95"],
        "itl_ms_p50": summary["itl_ms_p50"],
        "itl_ms_p95": summary["itl_ms_p95"],
        "cost_per_million": None,
        "cost_per_goodput_million": None,
        "cache_hit_rate": cache_rate,
    }
    if dollars_per_hour > 0:
        if level["agg_tps"] > 0:
            level["cost_per_million"] = (
                dollars_per_hour * 1_000_000.0 / (level["agg_tps"] * 3600.0)
            )
        if level["goodput_tps"] > 0:
            level["cost_per_goodput_million"] = (
                dollars_per_hour * 1_000_000.0 / (level["goodput_tps"] * 3600.0)
            )
    return level


def verdict_line(level: dict, label: str, input_len: int, slo: str) -> str:
    def fmt(value, places):
        return "n/a" if value is None else f"{value:.{places}f}"

    return (
        "AA-THROUGHPUT: label={label} c={c} in={inp} n={n} ok={ok} "
        "agg_tps={tps:.1f} req_s={req:.2f} goodput_tps={gtps:.1f} "
        "goodput_req_s={greq:.2f} good={good}/{ok} slo={slo} "
        "ttft_p50={ttft}ms ttft_p95={ttft95}ms itl_p50={itl}ms itl_p95={itl95}ms "
        "cost_per_m={cost} cost_per_goodput_m={gcost} cache_hit={cache}".format(
            label=label,
            c=level["concurrency"],
            inp=input_len,
            n=level["num_requests"],
            ok=level["ok"],
            tps=level["agg_tps"],
            req=level["req_per_s"],
            gtps=level["goodput_tps"],
            greq=level["goodput_req_per_s"],
            good=level["good_requests"],
            slo=slo,
            ttft=fmt(level["ttft_ms_p50"], 1),
            ttft95=fmt(level["ttft_ms_p95"], 1),
            itl=fmt(level["itl_ms_p50"], 2),
            itl95=fmt(level["itl_ms_p95"], 2),
            cost=fmt(level["cost_per_million"], 2),
            gcost=fmt(level["cost_per_goodput_million"], 2),
            cache=fmt(level["cache_hit_rate"], 3),
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--metrics-url",
        default=None,
        help="Prometheus endpoint; defaults to <base-url>/metrics",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--concurrency", default="1,4,8")
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--slo-ttft-ms", type=float, default=1000.0)
    parser.add_argument("--slo-itl-ms", type=float, default=50.0)
    parser.add_argument("--dollars-per-hour", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--label", default="unnamed")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    levels = [int(value) for value in args.concurrency.split(",") if value]
    metrics_url = args.metrics_url or (args.base_url.rstrip("/") + "/metrics")
    slo = f"ttft<={args.slo_ttft_ms:g}ms,itl<={args.slo_itl_ms:g}ms"
    rows = []
    for concurrency in levels:
        if args.warmup > 0:
            run_level(
                args.base_url,
                args.model,
                args.input_len,
                args.output_len,
                concurrency=1,
                num_requests=args.warmup,
                slo_ttft_ms=args.slo_ttft_ms,
                slo_itl_ms=args.slo_itl_ms,
                temperature=args.temperature,
                ignore_eos=args.ignore_eos,
                timeout=args.timeout,
                metrics_url=metrics_url,
            )
        level = run_level(
            args.base_url,
            args.model,
            args.input_len,
            args.output_len,
            concurrency=concurrency,
            num_requests=args.num_requests,
            slo_ttft_ms=args.slo_ttft_ms,
            slo_itl_ms=args.slo_itl_ms,
            dollars_per_hour=args.dollars_per_hour,
            temperature=args.temperature,
            ignore_eos=args.ignore_eos,
            timeout=args.timeout,
            metrics_url=metrics_url,
        )
        rows.append(level)
        print(verdict_line(level, args.label, args.input_len, slo), flush=True)

    if args.json_out:
        report = {
            "schema": "aa-throughput/v1",
            "config": {
                "base_url": args.base_url,
                "model": args.model,
                "input_len": args.input_len,
                "output_len": args.output_len,
                "concurrency": levels,
                "num_requests": args.num_requests,
                "slo_ttft_ms": args.slo_ttft_ms,
                "slo_itl_ms": args.slo_itl_ms,
                "dollars_per_hour": args.dollars_per_hour,
                "label": args.label,
                "metrics_url": metrics_url,
            },
            "levels": rows,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=1, sort_keys=True))
        digest = hashlib.sha256(args.json_out.read_bytes()).hexdigest()
        print(f"AA-THROUGHPUT-JSON: {args.json_out} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

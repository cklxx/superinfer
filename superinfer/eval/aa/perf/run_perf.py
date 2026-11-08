# SPDX-License-Identifier: Apache-2.0
"""AA-aligned performance measurement against an OpenAI-compatible endpoint.

Per request it measures TTFT, inter-token latency, output speed (tokens/s after
the first token), end-to-end speed, time per task, and cache-hit rate. Token counts
are the server's reported `usage`, the convention Artificial Analysis adopted in its
2026-11 revision; `--recount-o200k` adds a tiktoken `o200k_base` cross-check when
tiktoken is installed.

Input lengths default to 1K / 10K / 100K, matching AA's workload points. AA reports
medians over a trailing window (72 h, 14 days at 100K); a rented node cannot
reproduce that, so this tool reports medians over repeats inside one session and
records the deviation in the JSON.

Example:
    python superinfer/eval/aa/perf/run_perf.py --base-url http://127.0.0.1:8000 \
        --model deepseek-ai/DeepSeek-V4.1-Flash --input-lens 1024,10240,102400 \
        --output-len 256 --num-requests 8 --repeats 3 --json-out perf.json

"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_INPUT_LENS = "1024,10240,102400"
FILLER = "The quick brown fox jumps over the lazy dog. "


@dataclass
class RequestResult:
    """One measured request. Times are seconds; speeds are tokens/s."""

    input_len_target: int
    prompt_tokens: int | None
    output_tokens: int | None
    stream_chunks: int
    ttft_s: float | None
    itls_s: list[float] = field(default_factory=list)
    output_speed: float | None = None
    e2e_speed: float | None = None
    time_per_task_s: float | None = None
    cache_hit_rate: float | None = None
    token_chunk_mismatch: bool = False
    error: str | None = None
    o200k_prompt_tokens: int | None = None
    o200k_output_tokens: int | None = None


def scrape_metric(text: str, name: str) -> float | None:
    """Sum a Prometheus counter by name across label sets; None when absent."""
    total = 0.0
    found = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(name + "{"):
            total += float(line.rsplit(" ", 1)[1])
            found = True
        elif line.startswith(name + " "):
            total += float(line.split()[-1])
            found = True
    return total if found else None


def scrape_prefix_cache(
    metrics_url: str, timeout: float = 10.0
) -> tuple[float | None, float | None]:
    """Return (hits, queries) for vLLM's prefix cache; (None, None) if unavailable."""
    try:
        with urllib.request.urlopen(metrics_url, timeout=timeout) as response:
            text = response.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - metrics are optional
        return None, None
    return (
        scrape_metric(text, "vllm:prefix_cache_hits_total"),
        scrape_metric(text, "vllm:prefix_cache_queries_total"),
    )


def build_prompt(target_tokens: int, tokenizer: Any | None = None) -> str:
    """Repeat a filler sentence until it reaches roughly `target_tokens` tokens.

    With a tokenizer the target is met exactly; without one, 4 bytes per token is the
    estimate and the server-reported `prompt_tokens` is the authoritative count.
    """
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    if tokenizer is not None:
        text = ""
        while len(tokenizer.encode(text)) < target_tokens:
            text += FILLER
        return text
    return FILLER * max(1, target_tokens // 9)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def stream_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    input_len_target: int = 0,
    temperature: float = 0.0,
    ignore_eos: bool = False,
    timeout: float = 3600.0,
    tokenizer: Any | None = None,
) -> RequestResult:
    """Run one streaming chat completion and return its timings."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    start = time.perf_counter()
    first: float | None = None
    chunks: list[float] = []
    text: list[str] = []
    usage: dict[str, Any] | None = None
    result = RequestResult(
        input_len_target=input_len_target,
        prompt_tokens=None,
        output_tokens=None,
        stream_chunks=0,
        ttft_s=None,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if event.get("usage"):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                content = (choices[0].get("delta") or {}).get("content")
                if not content:
                    continue
                now = time.perf_counter()
                if first is None:
                    first = now
                chunks.append(now)
                text.append(content)
    except Exception as error:  # noqa: BLE001 - reported to the caller as a field
        result.error = f"{type(error).__name__}: {error}"
        return result
    end = time.perf_counter()

    output_tokens = (usage or {}).get("completion_tokens") or len(chunks)
    prompt_tokens = (usage or {}).get("prompt_tokens")
    result.prompt_tokens = prompt_tokens
    result.output_tokens = output_tokens
    result.stream_chunks = len(chunks)
    result.token_chunk_mismatch = bool(chunks) and abs(
        output_tokens - len(chunks)
    ) > max(1, len(chunks) // 20)
    result.ttft_s = (first - start) if first is not None else None
    if len(chunks) > 1:
        result.itls_s = [b - a for a, b in zip(chunks, chunks[1:])]
        span = chunks[-1] - chunks[0]
        if span > 0 and output_tokens > 1:
            result.output_speed = (output_tokens - 1) / span
    if end > start and output_tokens:
        result.e2e_speed = output_tokens / (end - start)
        result.time_per_task_s = output_tokens / result.e2e_speed
    details = (usage or {}).get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is not None and prompt_tokens:
        result.cache_hit_rate = cached / prompt_tokens
    if tokenizer is not None:
        result.o200k_prompt_tokens = len(tokenizer.encode(prompt))
        result.o200k_output_tokens = len(tokenizer.encode("".join(text)))
    return result


def summarize(rows: list[RequestResult]) -> dict[str, Any]:
    """Percentiles over successful requests in one cell."""
    ok = [row for row in rows if row.error is None]
    itls = [statistics.median(row.itls_s) for row in ok if row.itls_s]

    def col(name: str) -> list[float]:
        return [getattr(row, name) for row in ok if getattr(row, name) is not None]

    ttft = col("ttft_s")
    speed = col("output_speed")
    e2e = col("e2e_speed")
    task = col("time_per_task_s")
    cache = col("cache_hit_rate")
    return {
        "requests": len(rows),
        "ok": len(ok),
        "errors": len(rows) - len(ok),
        "input_tokens_p50": _percentile(col("prompt_tokens"), 50),
        "output_tokens_p50": _percentile(col("output_tokens"), 50),
        "ttft_ms_p50": _percentile([v * 1000 for v in ttft], 50),
        "ttft_ms_p95": _percentile([v * 1000 for v in ttft], 95),
        "itl_ms_p50": _percentile([v * 1000 for v in itls], 50),
        "itl_ms_p95": _percentile([v * 1000 for v in itls], 95),
        "output_tps_p50": _percentile(speed, 50),
        "output_tps_p95": _percentile(speed, 95),
        "e2e_tps_p50": _percentile(e2e, 50),
        "time_per_task_ms_p50": _percentile([v * 1000 for v in task], 50),
        "cache_hit_rate_mean": statistics.mean(cache) if cache else None,
        "token_chunk_mismatches": sum(row.token_chunk_mismatch for row in ok),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Measure every input length, `args.repeats` times, and return the report."""
    tokenizer = None
    if args.recount_o200k:
        try:
            import tiktoken
        except ImportError as error:
            raise SystemExit("--recount-o200k needs tiktoken") from error
        tokenizer = tiktoken.get_encoding("o200k_base")

    input_lens = [int(value) for value in args.input_lens.split(",") if value]
    rows: list[RequestResult] = []
    lock = threading.Lock()

    def one(input_len: int, record: bool = True) -> None:
        prompt = build_prompt(input_len, tokenizer)
        result = stream_request(
            base_url=args.base_url,
            model=args.model,
            prompt=prompt,
            max_tokens=args.output_len,
            input_len_target=input_len,
            temperature=args.temperature,
            ignore_eos=args.ignore_eos,
            timeout=args.timeout,
            tokenizer=tokenizer,
        )
        if record:
            with lock:
                rows.append(result)

    metrics_url = getattr(args, "metrics_url", None) or (
        args.base_url.rstrip("/") + "/metrics"
    )
    hits_before, queries_before = scrape_prefix_cache(metrics_url)

    started = time.time()
    for input_len in input_lens:
        for _ in range(args.warmup):
            one(input_len, record=False)
    for repeat in range(args.repeats):
        for input_len in input_lens:
            prompts = [input_len] * args.num_requests
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                list(pool.map(one, prompts))
        print(
            f"AA-PERF: repeat {repeat + 1}/{args.repeats} done, {len(rows)} requests",
            flush=True,
        )

    hits_after, queries_after = scrape_prefix_cache(metrics_url)
    cache_rate = None
    if (
        None not in (hits_before, queries_before, hits_after, queries_after)
        and queries_after > queries_before
    ):
        cache_rate = (hits_after - hits_before) / (queries_after - queries_before)

    cells = []
    for input_len in input_lens:
        cell = [row for row in rows if row.input_len_target == input_len]
        summary = summarize(cell)
        summary["input_len_target"] = input_len
        cells.append(summary)
    return {
        "schema": "aa-perf/v1",
        "config": {
            "base_url": args.base_url,
            "model": args.model,
            "input_lens": input_lens,
            "output_len": args.output_len,
            "num_requests": args.num_requests,
            "concurrency": args.concurrency,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "temperature": args.temperature,
            "ignore_eos": args.ignore_eos,
            "label": args.label,
            "metrics_url": metrics_url,
            "wall_s": time.time() - started,
            "deviation": (
                "AA uses trailing-window medians (72 h; 14 days at 100K); these are "
                "medians over repeats in one session."
            ),
        },
        "cells": cells,
        "cache_hit_rate_metrics": cache_rate,
        "requests": [asdict(row) for row in rows],
    }


def verdict_lines(report: dict[str, Any]) -> list[str]:
    lines = []
    for cell in report["cells"]:
        lines.append(
            "AA-PERF: label={label} in_target={inp} in_p50={ip} out={out} n={ok}/{n} "
            "ttft_p50={ttft:.1f}ms ttft_p95={ttft95:.1f}ms itl_p50={itl:.2f}ms "
            "out_tps_p50={tps:.1f} tpt_p50={tpt:.1f}ms cache_hit={cache} "
            "errors={errors}".format(
                label=report["config"]["label"],
                inp=cell["input_len_target"],
                ip=cell["input_tokens_p50"],
                out=cell["output_tokens_p50"],
                ok=cell["ok"],
                n=cell["requests"],
                ttft=cell["ttft_ms_p50"] or 0.0,
                ttft95=cell["ttft_ms_p95"] or 0.0,
                itl=cell["itl_ms_p50"] or 0.0,
                tps=cell["output_tps_p50"] or 0.0,
                tpt=cell["time_per_task_ms_p50"] or 0.0,
                cache=(
                    "n/a"
                    if cell["cache_hit_rate_mean"] is None
                    else f"{cell['cache_hit_rate_mean']:.3f}"
                ),
                errors=cell["errors"],
            )
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--metrics-url",
        default=None,
        help="Prometheus endpoint; defaults to <base-url>/metrics",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-lens", default=DEFAULT_INPUT_LENS)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--recount-o200k", action="store_true")
    parser.add_argument("--label", default="unnamed")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    report = run(args)
    for line in verdict_lines(report):
        print(line)
    if report.get("cache_hit_rate_metrics") is not None:
        print(f"AA-PERF-CACHE: rate={report['cache_hit_rate_metrics']:.3f}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=1, sort_keys=True))
        digest = hashlib.sha256(args.json_out.read_bytes()).hexdigest()
        print(f"AA-PERF-JSON: {args.json_out} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

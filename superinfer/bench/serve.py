"""`bench serve`: the O7 fixed load against a running server, and the four numbers it reports.

Load (docs/okr.md O7): one request at a time, batch 1, greedy, exact output length, no prefix reuse,
no speculation flags. `/generate` sends deterministic token ids with `ignore_eos`; `/v1/completions`
has no `ignore_eos` field, so a run that stops early on EOS is reported as an error, not shortened.

Each run's prompt uses its own seed, so no two requests share a prefix; a nonzero `cached_tokens` in the
usage is still treated as an error because it means the load was not the fixed one.

Timing: every SSE data event that carries output tokens is one arrival. TTFT is request send to the first
arrival; intervals are between consecutive arrivals; decode tok/s is (tokens - 1) / (last - first arrival).
"""

from __future__ import annotations

import json
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import httpx

REQUEST_ID_HEADER = "X-Request-Id"
DEFAULT_TOKEN_RANGE = (1000, 30000)


class BenchError(RuntimeError):
    """A run violated the fixed load or the server failed it."""


@dataclass(frozen=True, slots=True)
class RunMetrics:
    ttft_ms: float
    p50_ms: float
    p95_ms: float
    tok_s: float
    output_tokens: int
    intervals_ms: tuple[float, ...]


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default method); q in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def run_metrics(sent: float, arrivals: Sequence[tuple[float, int]], output_tokens: int | None = None) -> RunMetrics:
    """Metrics from the send time and `(arrival_time_s, tokens_in_event)` pairs, in arrival order.

    `output_tokens` overrides the per-event sum when the wire does not carry per-event token counts.
    """
    arrivals = [(t, n) for t, n in arrivals if n > 0]
    if not arrivals:
        raise BenchError("no output tokens arrived")
    times = [t for t, _ in arrivals]
    if any(b < a for a, b in zip(times, times[1:])) or times[0] < sent:
        raise ValueError("arrival times must be non-decreasing and not before the send time")
    tokens = sum(n for _, n in arrivals) if output_tokens is None else output_tokens
    intervals = tuple((b - a) * 1e3 for a, b in zip(times, times[1:]))
    span = times[-1] - times[0]
    return RunMetrics(
        ttft_ms=(times[0] - sent) * 1e3,
        p50_ms=percentile(intervals, 50) if intervals else 0.0,
        p95_ms=percentile(intervals, 95) if intervals else 0.0,
        tok_s=(tokens - 1) / span if span > 0 else 0.0,
        output_tokens=tokens,
        intervals_ms=intervals,
    )


def summary_line(runs: Sequence[RunMetrics], output_len: int) -> str:
    def med(attr: str) -> float:
        return statistics.median(getattr(r, attr) for r in runs)

    return (f"BENCH: ttft_ms={med('ttft_ms'):.3f} p50_ms={med('p50_ms'):.3f} p95_ms={med('p95_ms'):.3f} "
            f"tok_s={med('tok_s'):.3f} runs={len(runs)} output_tokens={output_len}")


def prompt_ids(length: int, seed: int, token_range: tuple[int, int] = DEFAULT_TOKEN_RANGE) -> list[int]:
    lo, hi = token_range
    if not 0 <= lo < hi:
        raise ValueError(f"bad token range {token_range}")
    rng = random.Random(seed)
    return [rng.randrange(lo, hi) for _ in range(length)]


def request_body(route: str, ids: list[int], output_len: int, model: str,
                 extra: Mapping[str, Mapping[str, Any]] | None = None) -> tuple[str, dict[str, Any]]:
    """`extra` (generate only) adds body sections; a `sampling` section is merged over the fixed load's."""
    extra = dict(extra or {})
    if route == "generate":
        sampling = {"max_new_tokens": output_len, "temperature": 0.0, "ignore_eos": True} | dict(extra.pop("sampling", {}))
        return "/generate", {"input_ids": ids, "sampling": sampling, "stream": True, **extra}
    if extra:
        raise ValueError(f"extra body sections are only sent on the generate route, not {route!r}")
    if route == "completions":
        return "/v1/completions", {
            "model": model, "prompt": ids, "max_tokens": output_len, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True},
        }
    raise ValueError(f"unknown route {route!r}")


def _sse_data(lines: Iterator[str]) -> Iterator[str]:
    for line in lines:
        if line.startswith("data:"):
            yield line[5:].strip()


@dataclass(slots=True)
class _Stream:
    arrivals: list[tuple[float, int]] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)  # generate route only
    speculation: dict[str, Any] | None = None  # the terminal chunk's draft-and-verify counts
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    finish_reason: str | None = None
    done: bool = False


def _read_stream(route: str, lines: Iterator[str], clock: Callable[[], float]) -> _Stream:
    out = _Stream()
    for data in _sse_data(lines):
        now = clock()
        if data == "[DONE]":
            out.done = True
            break
        event = json.loads(data)
        if "error" in event:
            raise BenchError(f"server error in stream: {event['error']}")
        if route == "generate":
            out.arrivals.append((now, len(event.get("token_ids") or ())))
            out.token_ids.extend(event.get("token_ids") or ())
            if event.get("finish_reason") is not None:
                out.finish_reason = event["finish_reason"]
            usage = event.get("usage")
        else:
            choices = event.get("choices") or []
            # Token count per event is not on the wire; usage.completion_tokens is authoritative.
            if any(c.get("text") for c in choices):
                out.arrivals.append((now, 1))
            for c in choices:
                if c.get("finish_reason") is not None:
                    out.finish_reason = c["finish_reason"]
            usage = event.get("usage")
        if event.get("speculation") is not None:
            out.speculation = event["speculation"]
        if usage:
            out.completion_tokens = usage["completion_tokens"]
            out.cached_tokens = usage.get("cached_tokens", (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    return out


def one_run(client: httpx.Client, route: str, ids: list[int], output_len: int, model: str,
            clock: Callable[[], float] = time.perf_counter,
            extra: Mapping[str, Mapping[str, Any]] | None = None) -> tuple[RunMetrics, dict[str, Any]]:
    """Metrics and facts of one request; the facts carry `output_ids` (generate) and `speculation`."""
    path, body = request_body(route, ids, output_len, model, extra)
    sent = clock()
    with client.stream("POST", path, json=body) as response:
        if response.status_code != 200:
            raise BenchError(f"{path} returned HTTP {response.status_code}: {response.read().decode(errors='replace')[:500]}")
        rid = response.headers.get(REQUEST_ID_HEADER)
        try:
            stream = _read_stream(route, response.iter_lines(), clock)
        except httpx.HTTPError as exc:
            raise BenchError(f"stream broke: {exc!r}") from exc
    if not stream.done:
        raise BenchError("stream ended without [DONE]")
    if route == "completions" and stream.completion_tokens is None:
        raise BenchError("completions stream carried no usage; cannot count output tokens")
    if route == "completions" and not stream.arrivals and stream.completion_tokens:
        raise BenchError(f"{stream.completion_tokens} tokens decoded to no text, so no arrival times exist; "
                         "pick --token-range ids the tokenizer renders as text, or use --route generate")
    metrics = run_metrics(sent, stream.arrivals, stream.completion_tokens if route == "completions" else None)
    tokens = metrics.output_tokens
    facts = {"request_id": rid, "finish_reason": stream.finish_reason, "cached_tokens": stream.cached_tokens,
             "output_ids": stream.token_ids, "speculation": stream.speculation}
    if tokens < output_len:
        raise BenchError(f"run returned {tokens} tokens, expected {output_len} (finish_reason={stream.finish_reason})")
    if stream.cached_tokens:
        raise BenchError(f"server reused {stream.cached_tokens} prompt tokens; the fixed load forbids prefix reuse")
    return metrics, facts


def server_facts(client: httpx.Client) -> dict[str, Any]:
    response = client.get("/server_info")
    response.raise_for_status()
    info = response.json()
    keep = ("engine", "role", "model_id", "model_family", "parallel", "version", "disagg", "disagg_reason")
    return {k: info[k] for k in keep if k in info}


def git_head() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


@dataclass(frozen=True, slots=True)
class ServeArgs:
    url: str
    route: str = "generate"
    input_len: int = 2048
    output_len: int = 256
    runs: int = 5
    warmup: int = 1
    seed: int = 0
    token_range: tuple[int, int] = DEFAULT_TOKEN_RANGE
    timeout_s: float = 600.0
    out: Path | None = None


def bench(args: ServeArgs, client: httpx.Client | None = None, stdout: TextIO = sys.stdout) -> int:
    """Run warmup + timed runs; print one JSON line per timed run and the BENCH summary. Returns an exit code."""
    if args.runs < 1 or args.input_len < 1 or args.output_len < 1 or args.warmup < 0:
        raise ValueError("--runs, --input-len and --output-len must be >= 1 and --warmup >= 0")
    owned = client is None
    client = client or httpx.Client(base_url=args.url, timeout=args.timeout_s)
    sink = args.out.open("a") if args.out else None
    try:
        facts = server_facts(client)
        head, started = git_head(), datetime.now(UTC).isoformat(timespec="seconds")
        model = facts.get("model_id", "")
        runs: list[RunMetrics] = []
        failed = False
        for i in range(args.warmup + args.runs):
            warm = i < args.warmup
            ids = prompt_ids(args.input_len, args.seed + i, args.token_range)
            record: dict[str, Any] = {
                "kind": "bench_serve", "run": i - args.warmup, "warmup": warm, "route": args.route, "url": args.url,
                "input_len": args.input_len, "output_len": args.output_len, "seed": args.seed + i,
                "temperature": 0.0, "ignore_eos": args.route == "generate", "server_info": facts,
                "git_head": head, "utc": datetime.now(UTC).isoformat(timespec="seconds"), "started_utc": started,
            }
            try:
                metrics, extra = one_run(client, args.route, ids, args.output_len, model)
            except (BenchError, httpx.HTTPError) as exc:
                failed = True
                record["error"] = str(exc)
            else:
                record |= extra | {
                    "ttft_ms": metrics.ttft_ms, "p50_ms": metrics.p50_ms, "p95_ms": metrics.p95_ms,
                    "tok_s": metrics.tok_s, "output_tokens": metrics.output_tokens,
                    "intervals_ms": list(metrics.intervals_ms),
                }
                if not warm:
                    runs.append(metrics)
            if warm and "error" not in record:
                continue
            line = json.dumps(record)
            print(line, file=stdout)
            if sink:
                sink.write(line + "\n")
        if failed or not runs:
            print(f"BENCH: FAILED runs_ok={len(runs)} runs={args.runs} output_tokens={args.output_len}", file=stdout)
            return 1
        print(summary_line(runs, args.output_len), file=stdout)
        return 0
    finally:
        if sink:
            sink.close()
        if owned:
            client.close()

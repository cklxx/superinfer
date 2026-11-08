# AA-aligned evaluation

Two tracks, aligned with Artificial Analysis's published methodology. This directory holds
the performance track; the capability track is not built yet.

## Performance (`perf/`)

`run_perf.py` measures an OpenAI-compatible endpoint:

| Field | Definition |
| --- | --- |
| TTFT | request start to first streamed content token |
| ITL | inter-token interval; per-request median, then p50/p95 across requests |
| output speed | tokens/s after the first token, using `usage.completion_tokens` |
| end-to-end speed | output tokens / full request duration |
| time per task | output tokens / end-to-end output speed (= request duration) |
| cache-hit rate | `usage.prompt_tokens_details.cached_tokens / prompt_tokens` when present, else the `vllm:prefix_cache_hits/queries_total` counter delta (`--metrics-url`, default `<base-url>/metrics`) |

Token counts come from the server's `usage`, AA's convention since its 2026-11 revision.
`--recount-o200k` adds a `tiktoken` `o200k_base` column when it is installed; it is not the
primary count. Workloads default to 1K / 10K / 100K input tokens, matching AA's points. Each
input length gets `--warmup` requests (default 1) before measurement; they are not recorded.

**Known deviation.** AA reports medians over a trailing window (72 h; 14 days at 100K). A
rented node cannot reproduce that window, so this tool reports medians over repeats inside one
session and records the deviation in the JSON (`config.deviation`).

## Throughput (`perf/load_throughput.py`)

A closed-loop run at each concurrency level. A request is **good** only if it succeeded,
TTFT ≤ `--slo-ttft-ms`, and its median ITL ≤ `--slo-itl-ms`. The tool reports aggregate
tokens/s, request/s, goodput in tokens/s and requests/s, and cost per million tokens from both
raw and goodput throughput. Measured example (1×4090, Qwen2.5-0.5B, 16 requests/level,
SLO 1000 ms / 50 ms): 504 / 1583 / 2832 tok/s at c1 / c4 / c8, goodput equal to throughput,
$0.22 → $0.04 per million.

## Three axes, kept separate

| Axis | Tool | Answers |
| --- | --- | --- |
| Throughput | `perf/load_throughput.py` | how much traffic the endpoint can process |
| Speculative acceptance | `superinfer/bench/drafter_replay` (CPU, real traces) and the accept-repeat job (device, 3 interleaved repeats) | how many draft tokens are accepted on real agent traces |
| Serving performance | `perf/run_perf.py` | TTFT, ITL, time per task, cost per million |

Acceptance is not reimplemented here: the replay tools already score it on real traces, and the
accept-repeat protocol already handles the device A/B.

## Experiment protocol

Every GPU experiment answers these before it is funded:

1. **Hypothesis** — what we expect and why.
2. **Baseline and control** — the arm it is compared with, on the same node.
3. **Correctness and accuracy gate** — bitwise tokens, gsm8k/logprob, or real AL.
4. **Minimum measurable improvement** — the bar, stated before the run.
5. **Decision** — the action a result in either direction will trigger.

If there is no clear answer to 5, the experiment is not run (or it is piggybacked on one that
already has a decision).

## Report (`report.py`)

`report.py --perf perf.json --throughput throughput.json` renders the two AA-style tables
(serving performance per input length, throughput per concurrency) and the trailing-window
deviation note. Each runner already prints a sha256 for its JSON, so a report can name the
artifacts it came from.

## Cost (`cost.py`)

- `blended_price(cache, input, output)` — AA's 7:2:1 cache-hit:input:output blend.
- `self_hosted_per_million($/h, tok/s)` — dollars per million output tokens for a rented node.
- `cost_per_task(...)` — one request priced from its token counts.

## Tests

CPU only; the mock endpoint sleeps known TTFT/ITL values. The 14 tests cover both runners,
the SLO/goodput arithmetic, and cost.

```bash
.venv/bin/python -m pytest superinfer/eval/aa -q
```

## Not built yet

- Capability track (GPQA Diamond, HLE, SciCode, Terminal-Bench Hard, τ³-Bench, AA-LCR). It
  needs a per-benchmark decision bar before it spends GPU time, and AA's private benchmarks
  (GDPval-AA, AA-Omniscience, CritPt, FrontierCode, Terminal-Bench-Science) cannot be
  reproduced.
- Calibration against a provider API that AA has measured; without it the numbers are only
  internally comparable.

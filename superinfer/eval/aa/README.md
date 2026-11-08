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
| cache-hit rate | `usage.prompt_tokens_details.cached_tokens / prompt_tokens` |

Token counts come from the server's `usage`, AA's convention since its 2026-11 revision.
`--recount-o200k` adds a `tiktoken` `o200k_base` column when it is installed; it is not the
primary count. Workloads default to 1K / 10K / 100K input tokens, matching AA's points. Each
input length gets `--warmup` requests (default 1) before measurement; they are not recorded.

**Known deviation.** AA reports medians over a trailing window (72 h; 14 days at 100K). A
rented node cannot reproduce that window, so this tool reports medians over repeats inside one
session and records the deviation in the JSON (`config.deviation`).

## Cost (`cost.py`)

- `blended_price(cache, input, output)` — AA's 7:2:1 cache-hit:input:output blend.
- `self_hosted_per_million($/h, tok/s)` — dollars per million output tokens for a rented node.
- `cost_per_task(...)` — one request priced from its token counts.

## Tests

CPU only; the mock endpoint sleeps known TTFT/ITL values.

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

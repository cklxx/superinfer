# Artificial Analysis methodology: verified definitions and our mapping

Status: verified 2026-11-09 from the pages linked below. This page records what AA
actually publishes, maps our metrics to it, and lists what we do **not** know. It is the
reference for the `AA-shaped`, `DERIVED(AA-v3)` and `NOT-AA` labels in the benchmark
reports. Where our definition differs, the difference is stated; no number is called AA
unless it matches the definition below.

Sources (all accessed 2026-11-09):

- <https://artificialanalysis.ai/methodology/intelligence-benchmarking>
- <https://artificialanalysis.ai/methodology/performance-benchmarking>
- <https://artificialanalysis.ai/methodology/agentperf>
- <https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017>

The definitions below summarise those pages; they are close paraphrases, not verbatim
quotations.

## What AA defines

- **Sampling.** Evaluations use temperature 0 for non-reasoning models and 0.6 for
  reasoning models, "unless another temperature is recommended by the model lab"
  (intelligence benchmarking). The performance API uses the same split: 0.6 for reasoning
  and 0 for non-reasoning, with `top_p=1` for single-request workloads, and `max_tokens`
  up to the endpoint limit, capped at 65,536 (128,000 for long reasoners) (performance
  benchmarking).
- **Evaluation output cap.** Non-reasoning outputs are capped at 16,384 tokens; reasoning
  models get the maximum the model creator allows, which is set per model and not
  published. Retries on API failures: up to 30 attempts (intelligence benchmarking).
- **Reasoning effort.** AA benchmarks "max" (the highest effort level) for DeepSeek V4.1
  Flash, but "(max)" is not formally defined (agentperf).
- **Perf workloads.** 1K, 10K and 100K input single requests plus a multi-turn agentic
  workload, measured under concurrent sustained load. The concurrency level is not
  published. Each run has a median; the endpoint value is the mean of run medians over
  5 days, with runs every 6 hours (performance benchmarking).
- **Output speed.** Output tokens, including reasoning tokens, divided by the request's
  full duration, which **includes TTFT**. For multi-turn, tool time is excluded. The
  headline is an equal-weight average over the workloads (performance benchmarking).
- **Failures.** A request that fails on the endpoint's side, such as a server error, a
  rate limit (429) or a timeout, counts as an output speed of 0. Client-side failures are
  excluded (performance benchmarking).
- **Endpoint Error Rate.** The share of requests failing on the endpoint's side. A
  multi-turn session counts as one request and fails if any of its requests fails. It
  excludes max_tokens truncation, invalid or too-long requests, and safety blocks
  (performance benchmarking).
- **Time per Task.** A derived quantity: `sum_i w_i × (answer + reasoning tokens per
  task) / output speed`, where `w_i` are the Index weights. It is not timed
  (performance benchmarking).
- **Cost per Task.** Input, cached-input, cache-write and output token prices multiplied
  by the token counts, weighted by the Index weights, divided by the task count. The price
  is the first-party rate or the median across providers. The blended price uses a 7:2:1
  cache-hit : input : output ratio (performance benchmarking).
- **Token counts.** Taken from the provider API usage and include reasoning tokens
  (performance benchmarking).
- **AgentPerf (hardware benchmark).** A different speed definition: measured after the
  first token, with `max_tokens=16K`, fixed concurrency phases, at least 30 trajectories
  and at least 10 minutes of steady state. DeepSeek V4.1 Flash is charted on H200 x8
  (vLLM 0.33.0, TP8/EP8) (agentperf). These details are from the AA page; the H200
  chart values are a secondary source and are not independently verified here.

## Our metrics mapped to AA

| Our metric | Our definition | AA definition | Label |
| --- | --- | --- | --- |
| `output_tokens` | Streamed `usage.completion_tokens` | Provider usage, includes reasoning | AA-shaped (content/window differ) |
| `decode_tok_s` | `(completion_tokens − first_chunk_tokens) / (last − first)`; **excludes TTFT** | Output tokens over the full request duration, **includes TTFT** | **NOT-AA** for the speed comparison; decode-only diagnostic |
| `inclusive_speed_tok_s` | `completion_tokens / (last − send)` | Same shape: includes TTFT | AA-shaped; multi-turn tool time cannot arise in our replay because tools are not executed |
| `ttft_ms` | Send → first output token | TTFT | AA-shaped (one boot, not 5 days) |
| `total_response_100_ms` | `TTFT + 100 / inclusive_speed` | Same definition | AA-shaped |
| `e2e_ms` | `TTFT + Σ ITL` | Same definition | AA-shaped |
| `time_per_task_s` | Measured send → final token; for multi-step workloads it includes client-side tool execution | Derived: mean(answer+reasoning tokens) ÷ external output speed; tool time is excluded from the multi-turn speed | **NOT-AA** for the derived comparison; our measured wall includes tool time and is AA-shaped only in units |
| `cost_per_task` | Token-priced from the suite price profile (`deepseek-v4.1-flash-1017`, input/cached/output per Mtok); a separate `SUITE-COMPUTE` line is node_$/h × elapsed / tasks | Input, cached-input, cache-write and output token prices × tokens, Index-weighted | Token-priced cost is AA-shaped but **not AA** (our prompts/weights; pricing assumes the pinned revision is 1017, unverified; cache-write price unknown). `SUITE-COMPUTE` is **NOT-AA** |
| `endpoint_error_rate` | Endpoint-invalid attempts / attempts; the replay excludes client-invalid failures after the fix and counts a session as one unit; the suite counts requests | Endpoint-side failures; an agentic session is one request; excludes truncation/invalid/safety | AA-shaped with the stated counting-unit deviation; we report truncation separately |
| Accuracy | Task checks and the token-level numerics guard | Intelligence Index, a multi-benchmark leaderboard | **NOT-AA**; different purpose and scale |

The performance runner reports a derived time as `DERIVED(AA-v3)` only when
`--aa-output-speed` is supplied; without it the line is `NOT-AA`. The sweep driver prints
`AA-CELL:` only for cells whose measured input P50 is within `max(50 tokens, 10%)` of
the AA shape and whose output length is exact; everything else prints `NOT-AA` with the
reason. There is no answer-minimum gate.

## Deviations from AA

| Axis | Ours | AA |
| --- | --- | --- |
| Network and location | One rented 4×H200 SXM node; client on the same host (loopback) | Provider endpoints over the network; location and network path are part of the measurement |
| Prompts | The integration task suite's real prompts, the real-text `aa-prompts-*` sweep sets, and the SWE-smith agentic traces | Published workload shapes (1K/10K/100K + multi-turn agentic); prompt content is not published |
| Window | One boot per session; one median per run | 5-day median of 6-hourly runs |
| Concurrency | Sweep cells at c=1, 4, 8, 10, 16 (one run each); replay sessions at c=8 (one arm; the c=1 comparison is not run); suite at c=1 and c=10 | Concurrent sustained load at an unpublished level |
| Cache hit rate | We report the server's cached prompt tokens when available; the replay runs closed-loop by default so later turns reuse the prefixes the server actually saw (the open-loop mode is the lower bound) | AA prices a 7:2:1 cache-hit blend and does not publish a run's cache hit rate |
| Token caps | Suite `aa` profile caps at 65,536 (default profile 32,768); replay uses the recorded output length; sweep cells use fixed output lengths | Perf caps at 65,536 (128,000 for long reasoners); evals at 16,384 for non-reasoning |
| Reasoning effort and temperature | Suite `aa` profile sends temperature 0.6, top_p 1, `reasoning_effort=max`; the sweep sends 0.6 / top_p 1; the traces pin `high`; the replay sends 0. AA's reasoning rule is matched in form, but the lab-recommended temperature and the server's `max` mapping are unverified | "max" effort (undefined); temperature 0 or 0.6 by model type |
| Token accounting | OpenAI API usage; reasoning is included in `completion_tokens`; the answer/reasoning split is unavailable | Provider usage including reasoning |
| Model identity | `superinfer/pins.yaml`: `deepseek-ai/DeepSeek-V4.1-Flash` revision `314113f8a7…`, 475 GiB | The current model is "DeepSeek V4.1 Flash 1017" (October 2026); plain "V4.1 Flash" (September 2026) is deprecated |

A suite pass that the session's hard cap truncates is **truncated**: the runner exits
with `TRUNCATED-BY-DEADLINE`, the workloads that did not finish have no `SUITE:` line,
and the session is a measurement failure. A truncated pass is evidence of the completed
rows, not an AA-shaped sample of the whole suite.

### Model identity: cannot tell from the repository

The pin names the repository and a revision, not a release label. AA's current model is
**DeepSeek V4.1 Flash 1017**, while the plain "V4.1 Flash" (September 2026) release is
deprecated. Nothing in this repository maps revision `314113f8a7…` to a release name, and
the Hugging Face API was not reachable from the planning environment on 2026-11-09. We
therefore **cannot tell** whether our weights are the 1017 release. A report must say
"revision 314113f8" and must not claim "1017" until the mapping is verified against the
Hub (file list, `lastModified`, or a maintainer statement).

## UNKNOWN: do not guess

- The AA perf v3 concurrency level.
- Answer-token minimums. The old "≥1000/1500/2000 answer tokens" rule is **not** in the
  current methodology.
- Per-model reasoning `max_tokens` in evaluations, and the formal definition of "(max)".
- The lab-recommended temperature for DeepSeek V4.1 Flash 1017 (so 0.6 is AA's default
  rule, not a verified model-specific value).
- How cache writes are priced for DeepSeek.
- Whether our pinned weights are the 1017 release (see above).

Any report or issue that needs one of these must say it is unknown rather than fill it in.

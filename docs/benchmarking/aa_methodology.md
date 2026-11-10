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
  is the first-party rate or the median across providers. AA's 7:2:1
  cache-hit : input : output ratio is a **separate blended price**, not an input to Cost
  per Task (performance benchmarking).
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
| `time_per_task_s` | Measured send → final token; for multi-step workloads it includes client-side tool execution | Derived: mean(answer+reasoning tokens) ÷ external output speed; tool time is excluded from the multi-turn speed | **Diagnostic, NOT-AA.** This is **not** the AA time per task; the primary time per Index task is computed by `aa_scorecard.py` from the AA token profile and `S_ours(c)` |
| `cost_per_task` | Token-priced from the suite price profile (`deepseek-v4.1-flash-1017`, input/cached/output per Mtok); a separate `SUITE-COMPUTE` line is node_$/h × elapsed / tasks | Input, cached-input, cache-write and output token prices × tokens, Index-weighted | **Diagnostic.** The primary cost per Index task is the scorecard's `api_price` (AA formula) and `self_hosted` (ours: actual node $/h ÷ aggregate throughput); the suite's token-priced cost is not that number and `SUITE-COMPUTE` is **NOT-AA** |
| `endpoint_error_rate` | Endpoint-invalid attempts / attempts; the replay excludes client-invalid failures after the fix and counts a session as one unit; the suite counts requests | Endpoint-side failures; an agentic session is one request; excludes truncation/invalid/safety | AA-shaped with the stated counting-unit deviation; we report truncation separately |
| Accuracy | Task checks and the token-level numerics guard | Intelligence Index, a multi-benchmark leaderboard | **NOT-AA**; different purpose and scale |

The performance runner reports a derived time as `DERIVED(AA-v3)` only when
`--aa-output-speed` is supplied; without it the line is `NOT-AA`. That line is a
**diagnostic**: it is not the AA time per Index task, which only the scorecard below
computes. The sweep driver prints `AA-CELL:` only for cells whose measured input P50 is
within `max(50 tokens, 10%)` of the AA shape and whose output length is exact;
everything else prints `NOT-AA` with the reason. There is no answer-minimum gate.

## Primary metrics: Time and Cost per Index task

`tools/benchsuite/aa_scorecard.py` computes the two AA primary metrics per
concurrency for a run directory. The run directory contains `sweep/`, `replay/<c>/`
(`sessions.jsonl` and `summary.json`), `suite/tasks.jsonl` and `manifest.json`
(node $/h, model revision, reference profile, plan and suite hashes). The sweep
is either a directory of per-cell JSON or the sweep driver's
`cells/aa-<workload>-c<c>.json` layout listed by `sweep-manifest.json`; a cell
carries per-request `output_tokens`, `duration_s` including TTFT, `ok`,
`error_kind`, `endpoint_failure` and `request_id`, plus the cell wall clock. The
scorecard reads only the cells listed by the sweep manifest (diagnostic
`c=4/8/16` cells are listed but not reported), takes `node_usd_per_hour` from
the run metadata or the sweep manifest, and treats a cell that is absent or
listed but unreadable as missing, never as a default. A failed request with no
`duration_s` still counts as speed 0 and stays in the denominator. Inputs are
only these machine-readable files; no human-readable line is parsed.
Sweep cells do not carry cache fields, so the measured cache hit rate comes from
the replay's provider usage, not from the sweep.
`tools/benchsuite/test_aa_scorecard_integration.py` runs the real suite runner,
replay client and sweep cell writer against fake endpoints and scores their
actual output files, so producer/consumer format drift fails on CPU.

The AA-side inputs are committed in
`tools/benchsuite/data/aa-reference/deepseek-v4.1-flash-1017.json`: Index v5.0.1
per-eval weights and unique task counts, output tokens per task, input/cached
tokens where published, first-party prices, the live cache-hit rate, the
reference speed `S = 144.564 tok/s`, the published 961.244 s and $0.602105 per
task, and the 5.769% endpoint error rate. Every value carries a `VERIFIED` or
`COMPUTED` tag, a source URL and the 2026-11-09 fetch date; a missing value is
`null` with a reason, never a default.

```bash
.venv/bin/python tools/benchsuite/aa_scorecard.py score \
    --run-dir <run> --out <out-dir>
.venv/bin/python tools/benchsuite/aa_scorecard.py compare \
    --candidate <candidate-run> --baseline <baseline-run> --out <out-dir>
.venv/bin/python tools/benchsuite/aa_scorecard.py aa \
    --run-a <run> --run-b <run> --out <out-dir>
```

`score` writes `scorecard.json` and `scorecard.md`; `compare` writes
`compare.json` and `compare.md`; `aa` writes `aa-calibration.json`. Exit codes
are stable for launchers:

- `0`: score has every primary metric MEASURED at both concurrency levels, or
  compare has `BETTER` at both; `aa` is MEASURED at both.
- `2`: usage error.
- `3`: score or A/A has a missing or invalid primary input (for example no
  `S_ours`, no API-price data, no self-hosted cost at either concurrency, or a
  sweep/replay workload with client-side failures).
- `4`: compare has `WORSE(...)` or `NOT-COMPARABLE` at either concurrency,
  including a failed client-failures gate.

A value with no measured input is `NO-DATA`, never `MEASURED`; the JSON leaves
its `value` null and gives the reason. `NOT-COMPARABLE` is reserved for a
comparison that the inputs cannot support.

The token ratio `r` is **class-weighted to AA's token profile**, weighted
toward long multi-turn sessions and long answers. Each AA eval's share of
weighted output tokens (`tools/benchsuite/DATASETS.md`) goes to the closest
workload we have; the grouping is ours. `r = Σ_class W_class · r_class` over
the classes that have paired data, renormalised over those classes:

- **A (84.7%)**: Briefcase, Terminal-Bench 4.0, Terminal-Bench-Science and
  FrontierCode, measured by closed-loop replay sessions (real repo agent loops)
  in `--natural-length` mode, paired by `session_id`. A turn with
  `finish_reason=length` is a cap hit; that turn **and every later turn of the
  session** are dropped from both arms, because the capped reply enters the
  closed-loop history and contaminates every later prompt. The cut is the
  union over both arms.
- **L (12.3%)**: CritPt and HLE-Diamond, measured by `math` and `science`
  (pooled by tokens, so long answers dominate).
- **T (2.3%)**: AutomationBench, measured by `tool-use`.
- **B (0.6%)**: GDP.pdf, measured by `code-edit` and `repo-qa-1k/10k/100k`.
- **C (0.16%)**: Omniscience, measured by `repo-qa-closed`.

Class A has no fallback: without natural-length replay pairs the ratio is
`NOT-COMPARABLE(token-ratio: no agentic data)` and the comparison is never
silently scored on single-turn tasks. Suite tasks enter `r_class` only when
`VALID` and uncapped in both arms. The JSON reports each class's `r`, bootstrap
95% CI, pair count and renormalised weight, plus the excluded session/turn/pair
counts; `compare.md` prints the per-class table.

The ratio does not depend on concurrency. If the suite or the natural-length
replay ran at only one level (the session plan runs the natural-length arm at
c=10), that level's measured class-weighted `r` is used at the other level for
the time and API-price formulas, and is labelled `(r measured at c=N)` with
`source_concurrency` in the JSON. A run with no token data at any level still
leaves the API price `NO-DATA`.

Accuracy is a property of the serving numerics, not the load level, so the
paired accuracy gate is carried the same way. If the suite has rows at only one
concurrency, the paired delta, lower bound and pair count measured there are
used at the other concurrency and labelled `(accuracy measured at c=N)` with
`source_concurrency`. Accuracy remains `NOT-COMPARABLE` only when no suite rows
exist at any concurrency (or no tasks pair).

The table below is the audit trail for that code: the AA rule as verified, what
we implement, and how the result deviates. Every number in the scorecard carries
one of the labels below, so a reader can tell an AA formula from an AA
measurement from our own efficiency metric.

| Axis | AA rule (VERIFIED, URL) | Our implementation | Deviation and label |
| --- | --- | --- | --- |
| Time per task formula | Derived, not timed: `sum_i w_i * (answer + reasoning tokens per task)_i / S` ([methodology](https://artificialanalysis.ai/methodology), formula from the page's JS bundle). No separate TTFT or request-count term. | `time_per_index_task_s(c) = sum_i w_i * OutTok_i^AA * r / S_ours(c)`. `OutTok_i^AA` and `w_i` come from the reference JSON; `r` is the paired token ratio; `S_ours(c)` is our four-workload speed. | **AA formula, AA token profile, our speed; not AA-measured.** `r` scales the per-eval output-token work (and, in the cost number, input and cached tokens too). `r = 1` with no baseline; a single run, not AA's five-day window. |
| Cost per task formula | `sum_i w_i * (In_i*p_in + Cached_i*p_cache + Out_i*p_out) / Tasks_i`, at the provider's first-party rate or the median across providers ([methodology](https://artificialanalysis.ai/methodology)). Cache-write pricing is listed on the model page but is `null` for DeepSeek 1017. | Two numbers. `api_price`: the token formula with AA tokens times `r` and the 1017 prices when the reference publishes per-eval input/cached tokens; otherwise the published per-eval cost times `r`. `self_hosted`: `sum_i w_i * OutTok_i^AA * r * node_usd_per_s / X_ours(c)`, where `X_ours(c)` is the harmonic-consistent mean of the four workloads' aggregate output throughput. | **`api_price` is AA formula, AA prices; not an AA measurement.** **`self_hosted` is ours, not AA.** `r` scales **input, cached and output** cost in the API-price number; the fallback multiplies AA's published per-eval cost, which already includes AA's cache-write share (about $0.256 of the $0.602 total), and is AA's figure, not our cache cost. Cache writes are not charged separately; `api_price` does not use our serving speed. |
| Token source | Provider-reported usage, including reasoning tokens, per unique task, repeats excluded; canonical-tokenizer fallback only when usage is unavailable ([intelligence benchmarking](https://artificialanalysis.ai/methodology/intelligence-benchmarking), [model page](https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017)). | AA per-eval tokens from the reference JSON. Our tokens from provider usage (`completion_tokens` includes reasoning), class-weighted to AA's token shares: `r_class` is the pooled candidate/baseline ratio over pairs `VALID` and uncapped in both arms; class A pairs replay sessions by `session_id` and drops a capped turn plus every later turn. The per-arm suite cap-hit rate and the excluded session/turn/pair counts are reported next to `r`. | **`r` transfers our token profile onto AA's per-eval tokens; it is not an AA eval run.** Label: "class-weighted to AA's token profile (A agentic replay 84.7% / L long answers 12.3% / T tool-use 2.3% / B 0.6% / C 0.16%; grouping ours)". Without class-A pairs the ratio is `NOT-COMPARABLE(token-ratio: no agentic data)`. Suite cap hits above 10% in either arm make the comparison `NOT-COMPARABLE(token-ratio)`. Per-eval input/cached tokens are unpublished, so the cost fallback is labelled. |
| Speed definition | Output tokens over the request's full duration, including TTFT; for multi-turn, output tokens over the time answering the session's requests, excluding tool time; a failed session counts only answered requests, or 0 ([performance benchmarking](https://artificialanalysis.ai/methodology/performance-benchmarking)). | Sweep: per-request `output_tokens / duration_s`; workload value is the median over requests. Replay: `answered_output_tokens / answering_time_s` for the session, tool time excluded. `S_ours(c)` is the equal-weight mean of the four workload medians. | **Our measured speed; not AA's.** One run per cell; our concurrency; replay is `AA-SHAPED` (default temperature 0.6 to match AA's reasoning profile, `--temperature` overrides; fixed output length; reasoning effort `high`). |
| Workloads | 1k, 10k and 100k input single requests plus a multi-turn agentic workload, all under concurrent load; every workload counts equally ([performance benchmarking](https://artificialanalysis.ai/methodology/performance-benchmarking)). | 1k/10k/100k sweep cells and the closed-loop agentic replay, at `c` in {1, 10}; each of the four contributes one quarter of `S_ours(c)`. | **AA workload shapes; our prompts and replay.** The agentic trace is not a faithful AA agentic session (see the replay design note). |
| Failures | Endpoint-side failures (server error, 429, timeout) count as output speed 0; client-side failures are excluded from speed and from the endpoint error rate. A multi-turn session is one request and fails if any request fails ([performance benchmarking](https://artificialanalysis.ai/methodology/performance-benchmarking)). | Sweep: endpoint failures count as speed 0; a client-side failure marks that workload's speed `INVALID(client-failures)` and makes `S_ours` `NO-DATA`. Replay: `endpoint_failure` covers 5xx/408/429, timeout, reset and broken stream; any `client_invalid` session marks the agentic speed invalid. Endpoint error rate = failed endpoint requests / all requests over the four workloads, a session counting once. Compare adds a client-failures gate (candidate count ≤ baseline count). | **Stricter than AA.** AA excludes client-side failures from its speed; our client is fixed and a 4xx means the server rejected a valid request, so we treat it as invalidating rather than dropping the request and overstating speed. Failed sessions contribute only their answered requests to the speed. |
| Concurrency | Concurrent sustained load at a level that is **not published** ([performance benchmarking](https://artificialanalysis.ai/methodology/performance-benchmarking)). | The scorecard reports `c = 1` and `c = 10` side by side and never collapses them. | **No single number is called AA's concurrency.** AA's level is UNKNOWN; both cells are ours. |
| Window | Each run has a median; an endpoint's workload value is the mean of its run medians over the past five days, with runs every six hours ([performance benchmarking](https://artificialanalysis.ai/methodology/performance-benchmarking)). | One run per cell. | **Single-run sample, not a five-day mean.** The scorecard prints this caveat. |
| Prices | The provider's first-party API rate or the median across providers; DeepSeek 1017 is $0.30 input, $0.006 cached input and $1.20 output per Mtok, cache-write price `null` ([methodology](https://artificialanalysis.ai/methodology), [model page](https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017)). | The reference JSON stores the same first-party prices with source and fetch date. `api_price` uses them; `self_hosted` uses the rented node's `node_usd_per_hour` from the manifest. | **`api_price` is AA's price; `self_hosted` is our rental price, not AA.** Cache writes are not priced. |
| Cache | Input tokens are re-split using a live cache-hit rate; DeepSeek's is 0.97942. How cache-write tokens are priced is UNKNOWN ([intelligence benchmarking](https://artificialanalysis.ai/methodology/intelligence-benchmarking), [model page](https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017)). | `api_price` applies the reference cache-hit rate when per-eval input/cached tokens are published. The replay's measured `cached_tokens / prompt_tokens` is shown alongside as a diagnostic. `self_hosted` prices output tokens only. | **AA's rate is not replaced by ours in `api_price`; our measured rate is diagnostic.** Cache-write cost is not charged. |
| Weights and task counts | Index v5.0.1 weights: AA-Briefcase 15%, AutomationBench 5%, GDP.pdf 5%, FrontierCode 15%, Terminal-Bench 4.0 10%, Terminal-Bench-Science 15%, CritPt v2 Hard 10%, Omniscience 15%, HLE-Diamond 10%; unique task counts 91, 657, 100, 132, 66, 70, 40, 3000, 1000 ([intelligence benchmarking](https://artificialanalysis.ai/methodology/intelligence-benchmarking)). | The reference JSON stores the weights and counts; a test checks that the weights sum to 1 and the counts total 5,156. | **AA's weights, applied to our token ratio.** No deviation in the weights themselves. |
| Comparison gates | AA publishes no A/B comparison rule. | `BETTER` only when all gates pass: paired one-sided 95% accuracy lower bound >= minus the margin, candidate endpoint error rate <= baseline + 0.005 and <= 0.01, candidate suite failure rate (INVALID + TRUNCATED + endpoint-failure) <= baseline + 1 pt, no `TOKEN-PROFILE-CHANGED` flag (the class-weighted `r` CI excludes 1), class A has paired agentic data, no suite cap-hit rate above 10% in either arm, and identical reference profile, model revision, sampling profile and `c`. Suite rows are paired by `(workload, task_id, repeat)`, not by dataset index; replay sessions are paired by `session_id`. The Δtime and Δself-hosted CIs must both exclude 0; the bootstrap resamples `r` jointly with per-request speeds and wall-clock throughput. When either run records `dataset_hashes` or `task_subset_hash`, both must record the same value; a mismatch is `NOT-COMPARABLE(task-set)`. Otherwise `NOT-COMPARABLE`, `NOT-COMPARABLE(token-ratio)` or `WORSE(gate:...)`. | **Our rule, not AA's.** It exists so a faster-but-worse configuration cannot receive a `BETTER` verdict. |
| Accuracy margin calibration | AA publishes no such calibration. | `aa` mode takes two runs of the same configuration and reports the paired per-task flip rate and the implied null distribution of `delta accuracy` (symmetric sign simulation at that flip rate). `compare --aa-calibration <json>` or `--aa-flip-rate <f>` sets the non-inferiority margin to `max(2 pts, (z_gate + z_0.95) * SE)` with `SE = sqrt(flip_rate / n)`, about 3.29 SE; this makes a same-config A/A pair pass with 95% probability. The gate prints `A/A-calibrated margin N pts` and the minimum detectable drop at 80% power. With no A/A input it keeps the 2 pt default and prints `margin uncalibrated (no A/A); expected A/A false-fail X% at assumed d=10%, n=N`; it is not `NOT-COMPARABLE`. | **Our rule, not AA's.** The margin is a serving-regression decision threshold, not an AA metric. |
| Suite-derived labels | AA's Index score is a weighted aggregate over its nine evals. | Every suite-derived number carries `NOT-AA-INDEX`; accuracy is an equal-weight suite macro mean, never an Index-style weighted aggregate. | **Our suite, not the AA Index.** No coverage of 45% of Index weight; see `tools/benchsuite/DATASETS.md`. |

## Deviations from AA

| Axis | Ours | AA |
| --- | --- | --- |
| Network and location | One rented 4×H200 SXM node; client on the same host (loopback) | Provider endpoints over the network; location and network path are part of the measurement |
| Prompts | The integration task suite's real prompts, the real-text `aa-prompts-*` sweep sets, and the SWE-smith agentic traces | Published workload shapes (1K/10K/100K + multi-turn agentic); prompt content is not published |
| Window | One boot per session; one median per run | 5-day mean of the run medians, with runs every six hours |
| Concurrency | Headline sweep cells at c=1,10 (one run each; c=4/8/16 are optional diagnostics kept only when the session budget allows); replay at c=1 and c=10; suite at c=10 only | Concurrent sustained load at an unpublished level |
| Cache hit rate | We report the server's cached prompt tokens when available; the replay runs closed-loop by default so later turns reuse the prefixes the server actually saw (the open-loop mode is the lower bound) | Cost per Task uses the live cache-hit rate; AA also publishes a separate 7:2:1 blended price and does not publish a run's cache hit rate |
| Retries | None: one attempt per task; a failed attempt is a failure | Up to 30 attempts on API failures in evaluations (intelligence benchmarking) |
| Repeat aggregation | One repeat per suite task; no mean over repeats | pass@1 aggregates repeats; per-task tokens exclude repeats, but the exact repeat aggregation is only stated as "excluding repeats" |
| Token caps | Suite `aa` profile caps at 65,536 (default profile 32,768); replay uses the recorded output length; sweep cells use fixed output lengths | Perf caps at 65,536 (128,000 for long reasoners); evals at 16,384 for non-reasoning |
| Reasoning effort and temperature | Suite `aa` profile sends temperature 0.6, top_p 1, `reasoning_effort=max`; the sweep sends 0.6 / top_p 1; the traces pin `high`; the replay defaults to temperature 0.6 (`--temperature` overrides) so speculative decoding is not flattered by greedy decoding. AA's reasoning rule is matched in form, but the lab-recommended temperature and the server's `max` mapping are unverified | "max" effort (undefined); temperature 0 or 0.6 by model type |
| Token accounting | OpenAI API usage; reasoning is included in `completion_tokens`; the answer/reasoning split is unavailable | Provider usage including reasoning |
| Model identity | `superinfer/pins.yaml`: `deepseek-ai/DeepSeek-V4.1-Flash` revision `314113f8a7…`, 475 GiB | The current model is "DeepSeek V4.1 Flash 1017" (October 2026); plain "V4.1 Flash" (September 2026) is deprecated |

A suite pass that the session's hard cap truncates is **truncated**: the runner exits
with `TRUNCATED-BY-DEADLINE`, the workloads that did not finish have no `SUITE:` line,
and the session is a measurement failure. A truncated pass is evidence of the completed
rows, not an AA-shaped sample of the whole suite. If the budget cannot hold the single
c=10 pass, the replacement is a **stratified, seeded, committed task subset** that is
identical across sessions (so paired comparison stays valid), not a deadline that cuts
whichever tasks are last.

### Accuracy guard and A/A noise

The suite's role is the accuracy guard plus the token ratio `r`; its wall time is
diagnostic and is never reported as the AA time per task. It runs **one c=10 pass**;
the scorecard's c=1 block therefore has no suite accuracy at that concurrency and says
so rather than reusing the c=10 rows. Every session runs the committed, seeded,
stratified `--task-subset` by default (`--full-suite` opts out), so the task set is
identical across sessions and a deadline trim cannot break paired comparison.

With temperature 0.6 and one repeat, the paired accuracy gate (one-sided 95% bound on
Δaccuracy ≥ −2.0 points) is sensitive to same-config flips: `SE ≈ sqrt(d/n)`, so at Δ=0
it passes only if the discordance `d` is at most about 7.4% of tasks at n=499. A first
paid session is a baseline, not a comparison; a candidate-vs-baseline verdict needs
either a second same-config session (A/A) or a gate calibrated to the measured flip
rate. Until one of those exists, the scorecard reports NOT-COMPARABLE rather than a
silent pass.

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
- Why AA's headline 144.56 tok/s differs from the 146.33 tok/s mean of its four published
  DeepSeek workload speeds (144.01, 142.50, 157.76, 141.04). AA does not explain it.
- Whether failed or retried evaluation attempts' tokens enter the per-task means, and
  whether the per-task mean is over repeats or the first repeat only (only "excluding
  repeats" is stated).
- Whether our pinned weights are the 1017 release (see above).

Any report or issue that needs one of these must say it is unknown rather than fill it in.

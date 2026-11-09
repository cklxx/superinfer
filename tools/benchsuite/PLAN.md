# Benchmark plan: the task suite, the AA cells, and the agentic replay

Status: revision 2 for review, 2026-11-09, after the independent methodology review.
CPU-only plan; no GPU has been rented for it. The rule this plan follows: **no GPU
spend without a named decision.** Every experiment below names the decision it changes,
its gate, its cost, and what is dropped first if credit is short.

Labels used throughout:

- **MEASURED** — a number copied from a run in this repository, with the source file.
- **MODEL** — arithmetic on MEASURED rates plus an explicit assumption.
- **CPU-COUNTED** — a corpus fact computed on the CPU (tokens, tasks, hashes), not a
  serving measurement.
- **ASSUMPTION** — a planning input with no measurement behind it.

Inputs read for this plan: `benchsuite/data-numeric` at `bfcdbe3a7`
(`tools/benchsuite/DATASETS.md`), `benchsuite/data-code` (`docs/benchmarking/coding_task_dataset.md`,
`data/code-edit.manifest.json`), the tool-use branch at `308ed8aed`
(`data/tool-use.manifest.json`, `suite.json` v0.4.0), `benchsuite/runner-fixes` at
`5dba3506e` (`run_suite.py`), this plan's agentic traces
(`data/agentic-traces.md`, `data/agentic-traces-replay.md`), `tools/sweep/README.md`
and `plan.json`, `docs/reports/sweep-1k-10k-100k.md`, `docs/reports/scorecard.md`,
`superinfer/kernels/draft_markov/CLAIMS.md` plus `time_markov_shard.py`, and the
reviewer's power scripts (`power.py`, `n.py`, 2026-11-09).

## 0. The decisions, the total, and the funding

| # | Experiment | Decision it changes | Node-min | $ at $29.39/h | $ at $17–21/h (if available) |
| --- | --- | --- | ---: | ---: | ---: |
| p | 1×H200 Markov re-time (pre-gate) | include the sharded-Markov flag in the SXM session at all | ~60 (1×H200) | ~3–4 | ~3–4 |
| a | Baseline + A/A numerics churn | is this stack a valid reference; what is the churn floor | 175.1 | 85.8 | 49.6–61.3 |
| b | Sharded-Markov serving A/B | keep `SUPERINFER_DSPARK_SHARDED_MARKOV=1` on by default, or close it | 165.4 | 81.0 | 46.8–57.9 |
| c | Agentic replay, c=1 and c=8 (inside A) | c=1 or c=8 in the SXM session budget; is prefix reuse real | 27.0 | 13.2 | 7.7–9.5 |
| d | AA sweep cells | which AA-shaped cells we can publish, and cost at c>1 | 68.6 (boot included) | 33.6 | 19.4–24.0 |

**$29.39/h is the rate the only offer that met our filters actually billed**
(`docs/reports/sweep-1k-10k-100k.md` §1). The $17–21/h column is the rate from earlier
runs (run 58 $17.40/h, run 56 $21/h) and is shown only as an "if available" alternative.
All node-min and $ are MODEL from the rates in §1 and the 30-min boot ASSUMPTION; the AA
sweep block is MEASURED.

Base SXM schedule (A+B+C, agentic and the A/A numerics sharing A's boot):
**436.1 min = 7.27 node-hours = 29.1 GPU-hours, $213.6 at $29.39/h** (or $123.6–152.6
if a $17–21/h offer exists). Add the 1×H200 pre-gate (~$3–4). The minimum viable SXM
session (A+B, no Markov) is **270.7 min = 4.51 node-hours, $132.6 at $29.39/h**
($76.7–94.7 at $17–21/h).

**Funding.** The last recorded Vast credit was **~$15 (2026-11-07)**. The 1×H200 pre-gate
(~$3–4) is fundable now. Neither the minimum viable SXM session ($132.6 at $29.39/h) nor
the full SXM session ($213.6, or $216.6–217.6 including the pre-gate) is fundable
without a top-up: at least **$117.6** for the minimum viable session and **$198.6** for
the full SXM session at $29.39/h (**$201.6–202.6** including the pre-gate). If a
$17–21/h offer is available, the top-ups are **$61.7–79.7** for the minimum and
**$108.6–137.6** for the full SXM session (**$111.6–141.6** including the pre-gate). If
the pre-gate closes the Markov lever, the SXM total falls to the minimum viable and the
top-up is unchanged at the primary rate (the minimum already excludes the Markov A/B).

The served stack is the pinned DSpark config in `tools/sweep/plan.json`: TP4,
`max_model_len 1048576`, `max_num_seqs 16`, DSpark k5, standard rejection. The 1M
context covers the agentic corpus's 157,115-token maximum turn.

## 1. Metric table: AA v3/v5 and AA-AgentPerf → ours

The public AA methodology was reviewed on 2026-11-09. The performance page is
<https://artificialanalysis.ai/methodology/performance-benchmarking>; the hardware
comparator is <https://artificialanalysis.ai/hardware-inference-stack/datacenter>
(AA-AgentPerf). Where we deviate, the row is marked **NOT-AA**.

| Metric | AA v3/v5 | Ours | Label |
| --- | --- | --- | --- |
| **Time per task** | Derived: tokens per task ÷ output speed. AA v3 covers 1K/10K/100K plus a multi-turn agentic session under sustained load, uses 5-day medians, and fails a session if any request fails | Measured: `time_per_task_s` from request send to final token (completion wall only), MEASURED(wall-clock), plus `derived_time_per_task_s` = median(tokens) ÷ median(tokens/wall), DERIVED(AA-v3) | **AA-shaped, not AA** — same metric and units; our tasks are one boot, not 5 days, and a failed request does not fail the cell (we report the error rate) |
| **Cost per task** | Provider price × tokens | `cost_per_task = node_$/h × suite_elapsed / tasks` (the runner is being switched to this), where `suite_elapsed` includes the client-side checks; `GPU-h/task = time_per_task_s / 3600 × 4`. The `price_*_per_mtok` fields are the alternative $/token view and print `UNPRICED` when unset | **NOT-AA** — rented-node compute, not a provider price; c=1 unless the AA sweep supplies a c>1 point |
| **Accuracy** | AA Intelligence Index: a multi-benchmark leaderboard score | Primary: token-level numerics guard (greedy output identity + teacher-forced logprobs), §3a. Secondary: task accuracy, Cochran–Mantel–Haenszel stratified by category, interpreted against an A/A churn floor | **NOT-AA** — different purpose and scale; task accuracy is deliberately not the decision |
| **Endpoint error rate** | AA publishes an Endpoint Error Rate | `endpoint_error_rate = endpoint-invalid attempts / attempts`, plus `usage_missing` and `truncated`, per workload | **AA-shaped** — same definition over one boot; our window is not AA's 5 days |

Supporting AA metrics, for the sweep cells only:

| Metric | Mapping | Label |
| --- | --- | --- |
| TTFT | request send → first output token; same definition and units as AA | AA-shaped (content and window differ) |
| Output speed | `(tokens − first_chunk_tokens) / (last − first)`; AA's first-chunk assumption is one token | AA-shaped |
| Total response time for 100 output tokens | `TTFT + 100 / output_speed` | AA-shaped |
| End-to-end response time | `TTFT + Σ ITL` | AA-shaped |
| ITL | `median_itl_ms` | diagnostic, not an AA headline |
| Time to first answer token | no reasoning/answer boundary in our client | **NOT-AA** |
| Answer tokens | usage `completion_tokens` includes reasoning; no split | **NOT-AA** |
| Vision workload | the pinned serve is `language_model_only=true`; no image path | **NOT-AA** |
| v3 sustained load / 5-day median / fail-on-any-request | one boot, random-token prompts, no sustained-load scenario | **NOT-AA** for a headline; shape match only |

**AA-AgentPerf, the more natural outside comparator.** AA-AgentPerf
(<https://artificialanalysis.ai/hardware-inference-stack/datacenter>, accessed
2026-11-09) replays real multi-turn coding-agent trajectories: inputs 1K–131K tokens
(mean ~27K), outputs median ~150 and P95 ~2K tokens, prior turns served from KV cache
with about 97% of each request's input repeating the previous one. It reports total
system throughput (input+output tok/s) per MW of runtime accelerator power against p25
per-request output speed (decode after the first token), at fixed SLO-style operating
points (often 100 tok/s/user, 260 tok/s/agent, and batch=1). DeepSeek V4.1 Flash is already
charted there; H100/H200 batch-1 is ~372–392 tok/s as reported. Our local analog is the
agentic replay (§3c): same workload shape (multi-turn, KV-cache reuse), but we report
time per session and per-turn TTFT/output speed, not throughput per MW (we have no power
telemetry → **NOT-AA** for the headline) and not p25 at a chosen operating point (we can
add p25 from the replay's per-turn records; the sweep's concurrency cells are our
operating-point axis). The external numbers are "as reported by AA, accessed
2026-11-09."

**Agentic output volume.** The 59k figure is the AA **Intelligence Index v5 median output
tokens per task across the whole index**, not an agentic-task number (the earlier draft
wrongly attributed it). Our recorded sessions have median 2,187 output tokens (CPU-COUNTED,
`agentic-traces.md`); the contextual comparison is index-wide only. The closer shape is
AA-AgentPerf's median ~150 / P95 ~2K output per request; our per-turn output p50 is 83
tokens and p90 924.

**Reasoning mode.** All measurements use DeepSeek V4.1 thinking mode at the served
default reasoning effort. The agentic trace pins `thinking_mode="thinking",
reasoning_effort="high"` in its `input_sha256`; the replay client verifies the rendered
prompt hash, so the server must serve that mode or every turn fails closed. The suite's
chat requests carry no reasoning field (the OpenAI chat API has no standard one), so the
server default is the mode; record it in the run manifest. The answer-vs-reasoning token
split is **NOT-AA**, and `completion_tokens` includes reasoning.

**Timing prompt content.** Random-token prompts understate DSpark: the 2026-11-08 sweep
measured acceptance length ~2.15 on random tokens, while real agent text measures
3.4–4.4. The timing cells therefore use **real text** (the SWE-smith prefixes and the
real160 corpus) at fixed 1K/10K shapes. The AA sweep's random-token cells are kept only
for the AA shape mapping and are labelled a **DSpark lower bound**.

**Cost examples at $29.39/h (MODEL).** A math/science task at ~900 ms is $0.0074; a
code-edit task at ~1.75 s is $0.0143; a five-turn tool-use task at ~1.96 s is $0.0160.
At $17–21/h the same tasks are $0.0043–0.0053, $0.0082–0.0102 and $0.0092–0.0114.

Rates shared with `agentic-traces-replay.md`:

- Prefill **17,820 computed tokens/s** — MEASURED, `superinfer/reports/h200-back-half-serving-2026-10-29.md`
  (36.12 s / 643,666 computed tokens, baseline server metrics, 4×H200).
- Decode **606.4 output tokens/s** — MEASURED, `superinfer/reports/b-base-ks1-2026-11-07.md`,
  rk5 decode 1.649 ms/token, TTFT excluded, 4×H200.
- Host overhead **0.05 s/turn** — ASSUMPTION.
- Node rent **$29.39/h** — MEASURED, the 2026-11-08 sweep invoice
  (`docs/reports/sweep-1k-10k-100k.md` §1); $17–21/h is the earlier-run alternative.

## 2. Per-workload tasks, repeats and tokens

Dataset facts are CPU-COUNTED. Input tokens are the native V4.1 framing of the user
prompt with the pinned tokenizer; tool-use adds the first-turn tool schemas and a MODEL
150 input tokens for each of the next four turns. Output tokens are **not measured**; the
table shows a MODEL guess and the hard cap. The table is the **full suite at
`repeats=3`**; the recommended accuracy run uses `repeats=1` and the sensitivity table
below sets the plan total.

| Workload | Dataset (branch) | Tasks | Repeats | Requests/task | Input tokens (p50 / total per pass) | Output guess (MODEL) | Total input ×3 | Total output ×3 | Output cap ×3 | Node-min (MODEL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math | `math.jsonl` (data-numeric `bfcdbe3a7`) | 100 | 3 | 1 | 138 / 14,954 | 512 | 44,862 | 153,600 | 9,830,400 | 4.51 |
| science | `science.jsonl` (wired by superinfer-45) | 100 | 3 | 1 | 153 / 16,394 | 512 | 49,182 | 153,600 | 9,830,400 | 4.52 |
| code-edit | `code-edit.jsonl` (data-code; **80 tasks on the merged branch**) | 80 | 3 | 1 | 148 / 12,641 | 1,024 | 37,923 | 245,760 | 7,864,320 | 6.99 |
| tool-use | `tool-use.jsonl` (tool-use branch `308ed8aed`) | 50 | 3 | ~5 (3–8 tool calls, median 4) | 1,018 / 51,388 (82 prompt + 336 schemas + 4×150 MODEL) | 1,000 | 154,164 | 150,000 | 24,576,000 | 4.89 |
| repo-qa | `repo-qa.jsonl` — **pending, superinfer-95** | — | — | — | — | — | — | — | — | **pending** |
| **Suite total** | | **330 tasks** | | **1,590** | | | **286,131** | **702,960** | **52,101,120** | **20.91** |

At $29.39/h the central suite is **$10.24** of node time; at $17–21/h, $5.93–7.32. The
cap bound is 23.9 node-hours, 95.6 GPU-hours, **$700 at $29.39/h** ($406–502 at
$17–21/h). The cap is a stop-loss, not a budget.

### Output-token sensitivity at c=1 sequential

The central 20.9 min assumes workload-specific output guesses (512/512/1,024/1,000).
That is optimistic for a reasoning model on AIME and tool use. **The plan total uses the
10,000-token row**, per the review; session A's measured output replaces it for the
remaining budget.

| Output tokens/task | `repeats=3` node-min | `repeats=3` $ at 29.39 | `repeats=1` node-min | `repeats=1` $ at 29.39 |
| ---: | ---: | ---: | ---: | ---: |
| central (512/512/1,024/1,000) | 20.91 | 10.24 | 6.97 | 3.41 |
| 2,000 | 56.01 | 27.44 | 18.67 | 9.14 |
| 5,000 | 137.64 | 67.42 | 45.88 | 22.47 |
| 10,000 | 273.68 | 134.10 | 91.23 | 44.69 |

**Recommendation:** `repeats=1` for the accuracy suite at temperature 0 (repeats there
measure only nondeterminism); `repeats=3` for the timing cells, which are the AA sweep's
fixed-shape cells, not the accuracy suite. The accuracy suite is secondary (§3a); the
primary numerics guard is token-level and does not depend on task repeats.

`run_suite.py` is sequential today (c=1). A `--concurrency N` option (to be added) would
let independent tasks share the server and cut this wall; the cost at c>1 would use the
AA sweep's measured concurrency point. These numbers are c=1 and conservative.

**`wall_s` and cost.** `wall_s` in `run_suite.py` is the streamed completion wall only
(send → final token); the client-side check (pytest for code-edit, the simulated
environment for tool-use) runs after it and is **not** included. The cost definition
being adopted is `cost_per_task = node_$/h × suite_elapsed / tasks`, where `suite_elapsed`
is the whole suite wall including those checks. The node-min table above is the GPU-token
work, a lower bound on the elapsed-based cost; the first run replaces it.

Notes on the shape:

- `science.jsonl` is wired by superinfer-45. If that slips, remove its 4.52 min.
- `code-edit` is **80 tasks on the merged branch**; the integration must raise the
  suite's `tasks: 40` cap to 80. Keeping 40 would save 3.5 min and halve the category's
  power, which the numerics guard no longer relies on.
- `repo-qa` is **pending** (superinfer-95), not absent. It is excluded until the dataset
  lands; when it does, add 100 tasks × repeats at its measured lengths.
- Tool-use's request count is `reference_calls + 1` (median 5); `max_turns` (median 6,
  max 10) is the hard stop. The cap column uses the median 5 requests.
- All four sets are paired-regression probes, not absolute-accuracy sets
  (`tools/benchsuite/DATASETS.md`).

**Agentic replay.** 93 sessions / 862 turns; 8,159,073 new input tokens after 88.2%
prefix reuse (69,036,456 processed), 283,500 output tokens (CPU-COUNTED,
`agentic-traces.md`). c=1 16.1 min, c=8 10.9 min (1.08/0.73 GPU-hours); no-reuse bounds
73.1/46.4 min. Real-text content, so the DSpark acceptance is the served one.

**AA sweep.** 15 runnable cells (1K/10K/100K × c=1,2,4,8,16), 3 runs each, 1,680
requests, **MEASURED 68.6 min end-to-end including its boot**, $33.6 at $29.39/h
(`docs/reports/sweep-1k-10k-100k.md`). The 45 cell runs occupied a 40.1-min window; the
rest was prep, the extras and cleanup. The random-token prompts are a DSpark lower bound
(§1).

## 3. Experiments

### (a) Baseline, the primary numerics guard, and the A/A churn floor

- **Decision:** is this stack a valid reference, and what is the run-to-run churn that
  the guards must beat? The primary evidence is token-level, because the task-accuracy
  guard is underpowered: exact McNemar power for a 2-point drop is 0.015 (0% churn),
  0.048 (3% churn) and 0.039 (10% churn) at N=100; at N=330 pooled it is 0.648, 0.187
  and 0.096. The required N for a 2-point drop is 390 / 1,567 / 4,315 tasks at 0 / 3 /
  10% churn (reviewer's `power.py`, `n.py`). A serving change cannot wait for that, so
  task accuracy is secondary.
- **Primary guard (a): greedy output identity.** A fixed set of 100 prompts (25 per
  suite category, fixed ids committed in `numerics/prompts.json`) is run at temperature
  0 with a fixed `max_tokens=2048`. For each prompt, hash the token ids of the output
  (re-tokenized with the pinned tokenizer) and compare baseline vs candidate. Any
  mismatch for a bitwise-expected change (the Markov shard) is a failure; for a general
  candidate the pre-registered threshold is the A/A 95% upper bound on the mismatch
  rate. ~200k output tokens per run; this is a token-level observation for every prompt.
- **Primary guard (b): teacher-forced logprobs.** A fixed set of 500 (context,
  continuation) pairs from real text — 250 at ~1K context and 250 at ~10K context, each
  with a 1K-token reference continuation from the SWE-smith/real160 corpora — is sent to
  `POST /v1/completions` with `prompt=context+continuation`, `echo=true`, `logprobs=1`,
  `temperature=0`, `max_tokens=1`. Extract the per-token logprob of every continuation
  token. Compare baseline vs candidate per token: mean delta, mean absolute delta,
  symmetric KL, and a 95% CI over ~500k token observations. The A/A pair sets the noise
  floor; the A/B passes if its statistics are inside the A/A 95% interval.
- **A/A pair first.** Two runs of the same config (one boot plus one restart on the same
  rental) produce the churn floor for both guards and for a 50-task stratified accuracy
  subset. The thresholds in `numerics/thresholds.json` are committed before the A/B; the
  A/A values fill the `aa_upper_95` fields.
- **Secondary accuracy guard.** Task accuracy is reported per category and pooled with a
  Cochran–Mantel–Haenszel test stratified by category, interpreted against the A/A
  churn; it never overrides the numerics guard. The full 330-task suite runs once as the
  reference; the A/A subset is 50 tasks (stratified 15 math, 15 science, 10 code-edit,
  10 tool-use) run twice.
- **Tool contract, to be built next.**
    - `tools/benchsuite/numerics_guard.py` (collector): inputs `--url`, `--model`,
    `--greedy-prompts FILE`, `--continuations FILE`, `--out DIR`; outputs
    `greedy.jsonl` (`prompt_id`, `token_ids_sha256`, `n_tokens`), `logprobs.jsonl.gz`
    (`prompt_id`, `token_index`, `token_id`, `logprob`); verdict
    `NUMERICS-COLLECT: greedy=N logprob_tokens=N out=DIR`.
    - `tools/benchsuite/compare_runs.py` (pre-registered analysis): inputs
    `--baseline DIR --candidate DIR --config thresholds.json --out DIR`; reads
    `tasks.json`, `numerics/greedy.jsonl`, `numerics/logprobs.jsonl.gz`,
    `raw/timing.jsonl`; outputs `compare.json`, `verdict.txt` with
    `COMPARE: greedy prompts=N mismatches=M rate=X CI95=[lo,hi] PASS|FAIL`,
    `COMPARE: logprob tokens=N mean_delta=X CI95=[lo,hi] mean_abs_delta=Y
    symmetric_kl=Z PASS|FAIL`,
    `COMPARE: accuracy_cmh strata=K OR=X CI95=[lo,hi] p=... PASS|FAIL`, and
    `COMPARE: timing_tpot requests=N relative_delta_pct=X CI95=[lo,hi] PASS|FAIL
    gate=ci_lower>=0.5`.
    - Raw arrays are committed under the run's `numerics/` and `raw/` directories with
    sha256 in the run manifest (a compressed logprob file is allowed).
- **Cost:** session A = 30-min boot + full suite at 10,000 output tokens/task (91.23) +
  numerics run 1 (greedy 5.63 + logprob 2.57 = 8.20) + 50-task churn subset (13.74) +
  restart (10) + numerics run 2 (8.20) + churn subset 2 (13.74) + agentic c=1 (16.1) +
  c=8 (10.9) = **202.1 min, $99.0 at $29.39/h** ($57.3–70.7 at $17–21/h). The full
  suite once is optional context if credit is short; the guard is the 100-prompt
  numerics set + 50-task churn subset. Without the full suite, session A is 110.9 min,
  $54.3 at $29.39/h.

### (b) Sharded-Markov flag A/B (`SUPERINFER_DSPARK_SHARDED_MARKOV=0/1`)

- **Decision:** keep the sharded Markov chain on by default, or close the lever.
- **Session pre-gate (the user's rule, not the kernel-PR bar):** re-time the fixed
  kernel on **1×H200** with
  `python superinfer/kernels/draft_markov/time_markov_shard.py --rows 1`. If the
  `shard-cublas` arm still saves **≥90 µs/step** after the exchange MODEL term, include
  the flag in the SXM A/B. If not, close the lever and skip the SXM A/B. The 170 µs
  CLAIMS record-2 bar was the kernel-PR bar; run 25 measured +98.64 µs/step against it
  and closed the PR, but it is **not** this session's gate. The harness still prints its
  own `MARKOV-HARNESS-GATE` line at 170; read the `SAVING` line against 90.
- **Denominators.** 90 µs/step is **1.10%** of the 8,196 µs step; 98.64 µs is 1.20%;
  164.1 µs is 2.00%. The end-to-end expectation after TTFT dilution is about
  **1.0–1.13%** (1K-c1 TTFT is 0.293 s of 5.25 s, dilution 0.944; 10K-c1 0.604 s of
  9.40 s, dilution 0.936).
- **Pre-gate cost:** ~1 GPU-hour on 1×H200, **~$3–4** (MODEL/ASSUMPTION), fundable from
  the current credit.
- **Design: one rental, alternating server restarts 0/1/0/1/0/1 (≥3 per arm).** Do not
  pair across separate rentals: boot-to-boot drift is ±5% on the 1K-c1 cell inside one
  boot, which swamps a ~1.1% effect. One node, weights downloaded once (hash-checked),
  restarts only. Each block is a fresh server start, so the prefix cache is reset; also
  send `/reset_prefix_cache` if the endpoint exposes it. Each block starts with 10
  warmup requests (same shape, not scored); discard them.
- **Weight hash.** After the one-time download, hash the model snapshot files against
  the pinned revision and fail closed; no re-download between arms. Record the hash in
  the run manifest.
- **Metric:** per-request **TPOT excluding TTFT** (`(wall − ttft) / (completion_tokens −
  1)`), paired by request between the two arms, block-adjusted by restart. The fixed
  shapes are real-text 1K and 10K cells, `ignore_eos=true`, fixed output length, same
  seeds. Server-side step time is the corroborating metric if exposed.
- **Gate:** the paired 95% CI **lower bound of the relative TPOT improvement is
  ≥ 0.5%** (not the point estimate). Accuracy is replaced by the greedy output identity
  computed from the timing blocks' outputs (same fixed real-text prompts and seeds,
  `temperature=0`; no extra requests) plus an unchanged acceptance length from the
  spec-decode counters (the shard's drafts are bitwise identical to stock); this saves
  the ~37 node-min of accuracy-suite arms. The 100-suite-prompt greedy set in §3a is
  the general-candidate guard, not repeated here.
- **N and pilot.** The right variance is the per-request paired TPOT difference. Run a
  **pilot block of 50 requests per arm** on both shapes, compute the paired difference
  CV (`CV_d`), then size the blocks: `n/arm = ((1.96+0.84) × CV_d / 0.006)^2` for a true
  1.1% effect and a 0.5% CI-lower-bound gate at 80% power. The table:

| `CV_d` | 1% | 2% | 3% | 5% | 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| requests/arm | 22 | 88 | 197 | 546 | 2,181 |

  The base schedule uses 3 blocks/arm × 50 = 150 requests/arm, which covers
  `CV_d ≤ 2.6%`; add block pairs (one restart per arm, ~44.4 min/pair) if the pilot is
  wider. The timing cost scales with the pilot, not a fixed guess.

- **Cost (base, 6 blocks):** first boot 30 + 5 restarts ×10 = 80; timing 6 × (1K 50×5.25
  s + 10K 50×9.40 s) = 73.2; logprob guard 2×2.6 = 5.2; warmup 7.0; total **165.4 min,
  $81.0 at $29.39/h** ($46.8–57.9 at $17–21/h). At `CV_d=3%` (4 blocks/arm, 8 blocks):
  ~212.1 min, $103.9. At `CV_d=5%` (11 blocks/arm, 22 blocks): ~539.3 min, $264.2.
- **If credit is short:** the pre-gate can close the lever before any SXM spend; if it
  passes, the 10K-c1 cell resolves 1% with far fewer requests than 1K-c1.

### (c) Agentic replay

- **Decision:** use c=1 or c=8 in the SXM session budget, and is the prefix reuse real?
- **Gate:** 0 shape misses, 0 endpoint errors, 0 missing usage. The c=8 wall must be
  ≤ 0.7 × the c=1 wall (MODEL 10.9/16.1 = 0.68); otherwise use c=1. The cache-hit
  fraction is a lower bound (open-loop replay cannot reuse the generated tail). Compare
  the realized hit with the trace's 88.2% when the server reports cached tokens.
- **Order:** run c=8 before c=1, or restart between arms; a c=1 pass warms the prefix
  cache for a later c=8 pass. Record the cache counters and the arm order.
- **Content:** real text (the recorded SWE-smith prefixes), so the DSpark acceptance is
  the served one, not the random-token lower bound.
- **Cost:** 27.0 min for both (MODEL, perfect reuse) = **$13.2 at $29.39/h**
  ($7.7–9.5 at $17–21/h), marginal on A's boot; add a 30-min boot if separate. The
  no-reuse bound is 119.5 min for both.
- **If credit is short:** c=8 only (10.9 min, $5.3 at $29.39/h) or a 20-session subset.

### (d) AA sweep cells

- **Decision:** which AA-shaped cells we can publish, and what the cost per task is at a
  real concurrency. This is the only c>1 measurement and the scorecard's biggest hole.
- **Gate:** the sweep's NOT-AA shape rules (input P50 outside ±10%, output P50 below the
  answer minimum). 15 cells × 3 runs, 0 failed requests. Vision NOT-AA.
- **Content caveat:** the sweep's random-token prompts understate DSpark (AL ~2.15 vs
  3.4–4.4 on real text); the cells are AA-shaped for the AA mapping and a **DSpark lower
  bound**. The real-text timing arms are the markov A/B cells and the agentic replay.
  If an AA-comparable speed is needed, add a real-text variant of the 1K/10K cells (50
  requests each, fixed output length); budget ~10 min per cell as a MODEL.
- **Cost:** **68.6 min MEASURED, boot included; $33.6 at $29.39/h** ($19.4–24.0 at
  $17–21/h).
- **If credit is short:** c=1 cells only (~15 min MODEL), or reuse the 2026-11-08 sweep
  and label the window.

## 4. SXM session schedule

Boot time is the least measured input. The 2026-11-08 sweep reached its first cell about
35 min after the instance start; a slow-download run spent about 90 min on weights. The
schedule uses **30 min per boot and 10 min per warm restart** (ASSUMPTION) and shows the
sensitivity. The 1×H200 pre-gate is a separate session.

| Order | Session | Node | Boot/restarts | Work | Minutes | $ at 29.39 | $ at 17–21 | GPU-h | Basis |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 0 | P | 1×H200 | included | `time_markov_shard.py --rows 1` fixed-kernel re-time | ~60 | 3–4 | 3–4 | 1.0 | MODEL |
| 1 | A | 4×H200 | 30 + 10 restart | full suite at 10k (91.2) + numerics 2×(8.2) + 50-task churn 2×(13.7) + agentic c1+c8 (27.0) | 202.1 | 99.0 | 57.3–70.7 | 13.5 | MODEL |
| 2 | B | 4×H200 | included | AA sweep, 15 cells × 3 runs | 68.6 | 33.6 | 19.4–24.0 | 4.6 | MEASURED |
| 3 | C | 4×H200 | 30 + 5 restarts | Markov A/B, 6 alternating blocks (3/arm) + logprob guard | 165.4 | 81.0 | 46.8–57.9 | 11.0 | MODEL |
| | **SXM total** | | | | **436.1** | **213.6** | **123.6–152.6** | **29.1** | MODEL |
| | **Including P** | | | | | **216.6–217.6** | **126.6–156.6** | | |

436.1 min = **7.27 node-hours**; at four GPUs that is **29.1 GPU-hours**. The dollar
figure is node rent at $29.39/h, not GPU-hour rent; the $17–21 column is the
if-available alternative.

Variants:

- **Pre-gate fails (<90 µs/step):** skip C. SXM drops to A+B = **270.7 min = 4.51
  node-hours, $132.6 at $29.39/h** ($76.7–94.7 at $17–21); add the ~$3–4 pre-gate.
- **Markov pilot needs `CV_d=3%` (4 blocks/arm):** C is ~212.1 min instead of 165.4;
  SXM total ~482.8 min, $236.5.
- **Markov pilot needs `CV_d=5%` (11 blocks/arm):** C ~539.3 min; SXM total ~810.0 min,
  $396.8. This is the stop point: above it, close the lever as unmeasurable in budget.
- **Full suite measures 2,000 output tokens/task instead of 10,000:** A drops by 72.6
  min (91.2 → 18.7), SXM 363.5 min, $178.1 at $29.39/h. This is why session A's measured
  output replaces the 10k planning row before B and C are bought.
- Agentic c=8 only: −16.1 min.
- Agentic no-reuse c=8: +35.5 min; both concurrencies no-reuse: +92.5 min.
- AA sweep cells on the already-up baseline server (same pinned config): use the 40.1-min
  cell window instead of 68.6, −28.5 min.
- **Minimum viable:** A+B = **270.7 min = 4.51 node-hours, $132.6 at $29.39/h**; no C.
- Boot sensitivity: every extra 30 min of boot across A and C adds 60 min and
  $29.4 at $29.39/h; if boot is 90 min, the SXM total is ~556.1 min, $272.4.

**Skip order if credit is short:** (0) the 1×H200 pre-gate decides whether the Markov A/B
exists; (1) the SXM Markov A/B (165.4 min, $81.0) — first cut; (2) the full suite (keep
the numerics guard + 50-task churn subset); (3) the agentic c=1 arm (keep c=8); (4) the
AA c>1 cells (keep the c=1 cells). The last things cut are the numerics guard, the
50-task churn subset, and the AA c=1 cells.

## 5. Pre-registered analysis and credibility

- `tools/benchsuite/compare_runs.py` is the pre-registered analysis: it computes the
  greedy mismatch rate with a CI, the per-token logprob delta/KL with a CI, the
  stratified CMH accuracy test, and the block-adjusted timing CI. Its thresholds
  (`numerics/thresholds.json`) are committed before the runs; the A/A pair fills the
  `aa_upper_95` values. The verdict lines are specified in §3a so the tool can be built
  next.
- Raw per-request arrays are committed under each run's `numerics/` and `raw/`
  directories (`greedy.jsonl`, `logprobs.jsonl.gz`, `timing.jsonl`, `tasks.json`) with
  sha256 in the run manifest. The analysis is reproducible from the committed arrays.
- AA methodology is quoted with date and URL: the performance page
  <https://artificialanalysis.ai/methodology/performance-benchmarking> and the
  AA-AgentPerf hardware page
  <https://artificialanalysis.ai/hardware-inference-stack/datacenter>, both accessed
  2026-11-09. The v3 workload/5-day/fail-on-any-request facts and the AgentPerf shape
  are from that review; external numbers are labelled "as reported by AA."
- The accuracy power numbers (0.015–0.048 at N=100; 0.648 at N=330 zero-churn; 0.187 at
  3% churn; required N 390/1,567/4,315) are from the reviewer's `power.py` and `n.py`,
  2026-11-09. They are why task accuracy is secondary.

## 6. What would change this plan

- Session A measures the actual output tokens. If the p50 is near 2,000 rather than
  10,000, the SXM total drops to ~$178 at $29.39/h; if it is above 10,000, re-budget
  before buying B and C.
- The Markov pilot's `CV_d` sets the block count: 2% → 88/arm (base), 3% → 197/arm
  (+47 min), 5% → 546/arm (+374 min, likely a close).
- The pre-gate's 1×H200 re-time decides whether C exists at all.
- `repo-qa` (superinfer-95) adds a category when it lands; the suite counts and the
  accuracy subset grow.
- A `--concurrency N` option in `run_suite.py` would cut the sequential suite wall.
- A cheaper $17–21/h offer would cut every dollar figure by ~30–40%; the plan keeps
  both columns rather than hiding the primary rate.

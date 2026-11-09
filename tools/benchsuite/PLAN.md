# Benchmark plan: the task suite, the AA cells, and the agentic replay

Status: draft for review, 2026-11-09. CPU-only plan; no GPU has been rented for it.
The rule this plan follows: **no GPU spend without a named decision.** Every experiment
below names the decision it changes, its gate, its cost, and what is dropped first if
credit is short.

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
and `plan.json`, `docs/reports/sweep-1k-10k-100k.md`, `docs/reports/scorecard.md`, and
`superinfer/kernels/draft_markov/CLAIMS.md` plus `time_markov_shard.py`.

## 0. The four decisions, the total, and the funding

| # | Experiment | Decision it changes | Node-min | $ at $17–21/h |
| --- | --- | --- | ---: | ---: |
| p | 1×H200 Markov re-time (pre-gate) | include the sharded-Markov flag in the SXM session at all | ~60 (1×H200) | ~3–4 |
| a | Baseline accuracy suite | is this stack a valid reference for paired comparisons | 48.7 (incl 30-min boot) | 13.8–17.0 |
| b | Sharded-Markov serving A/B | keep `SUPERINFER_DSPARK_SHARDED_MARKOV=1` on by default, or close it | 154.4 (incl 2 boots) | 43.7–54.0 |
| c | Agentic replay, c=1 and c=8 | c=1 or c=8 in the SXM session budget; is prefix reuse real | 27.0 (+boot if not shared) | 7.7–9.5 |
| d | AA sweep cells | which AA-shaped cells we can publish, and cost at c>1 | 68.6 (boot included) | 19.4–24.0 |

Node-min and $ are MODEL, built from the rates in §1 and the 30-min boot ASSUMPTION; the
AA sweep block is MEASURED. Base SXM schedule (A+B+C+D, agentic sharing A's boot):
**298.6 min = 4.98 node-hours = 19.9 GPU-hours, $84.6–104.5**. Add the 1×H200 pre-gate
(~$3–4) for **$87.6–108.5**. The minimum viable SXM session (A+B, no Markov) is
**144.3 min = 2.40 node-hours, $40.9–50.5.**

**Funding.** The last recorded Vast credit was **~$15 (2026-11-07)**. The 1×H200 pre-gate
(~$3–4) is fundable now. Neither the minimum viable SXM session ($41–51) nor the full
one ($88–109 including the pre-gate) is fundable without a top-up: at least **$26–36**
for the minimum viable session and **$73–94** for the full plan. If the pre-gate closes
the Markov lever, the SXM total falls to the minimum viable $41–51 and the top-up is
$26–36.

The served stack is the pinned DSpark config in `tools/sweep/plan.json`: TP4,
`max_model_len 1048576`, `max_num_seqs 16`, DSpark k5, standard rejection. The 1M
context covers the agentic corpus's 157,115-token maximum turn.

## 1. Metric table: AA v3/v5 → ours

The public AA methodology version is not pinned in this repo. The definitions below are
the ones mapped in `tools/sweep/README.md` (printed as `AA-MAP:` lines by the sweep
driver); the v3/v5 wording is from the benchmark-plan brief. Where we deviate, the row
is marked **NOT-AA**.

| Metric | AA v3/v5 | Ours | Label |
| --- | --- | --- | --- |
| **Time per task** | Derived: tokens per task ÷ output speed; v3 averages output speed over single requests and multi-turn agentic workloads | Measured: `time_per_task_s` from request send to final token, MEASURED(wall-clock), and `derived_time_per_task_s` = median(tokens) ÷ median(tokens/wall), DERIVED(AA-v3), reported next to it by `run_suite.py` | **AA-shaped, not AA** — same metric and units, different task content and a single-boot window; decisions use the measured number |
| **Cost per task** | Provider price × tokens (a $/token rate) | `GPU-h/task = time_per_task_s / 3600 × 4`; `$/GPU-h = node_$/h ÷ 4`; so `$/task = GPU-h/task × $/GPU-h = (time_per_task_s / 3600) × node_$/h` at the measured concurrency. The suite's `price_*_per_mtok` fields express a $/token price and print `UNPRICED` when unset | **NOT-AA** — a rented-node compute cost, not a provider price; c=1 unless the AA sweep supplies a c>1 point |
| **Accuracy** | AA Intelligence Index: a multi-benchmark leaderboard score | Paired regression guard per category (McNemar on the same tasks, baseline vs candidate); absolute accuracy is reported but never the decision | **NOT-AA** — different purpose, scale and task mix; not a leaderboard |
| **Endpoint error rate** | No directly comparable published line | `endpoint_error_rate = endpoint-invalid attempts / attempts`, plus `usage_missing` and `truncated` per workload | **NOT-AA (ours)** — kept because a speed number with failed requests is not a result |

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
| Prompt content / window | random-token prompts at the same length; one boot, not AA's 72h/14d window | **NOT-AA** for a headline; shape match only |

**Agentic output volume.** AA v5 reports a median of 59,000 output tokens per agentic
task (the number carried from the W3 task). Our recorded SWE-smith corpus has median
2,187 output tokens per session (CPU-COUNTED, `agentic-traces.md`), about 27× lower.
The agentic replay measures per-turn TTFT, output speed and time per session; a
time-per-session from it is **not** an AA time-per-task and is not published as one.

**Cost examples at c=1 (MODEL, using the rates below).** A math/science task at ~900 ms
is $0.0043–0.0053; a code-edit task at ~1.75 s is $0.0082–0.0102; a five-turn tool-use
task at ~1.96 s is $0.0092–0.0114. These are c=1 costs because the suite runner is
sequential; the AA sweep is the only experiment that measures a real c>1 cost.

Rates shared with `agentic-traces-replay.md`:

- Prefill **17,820 computed tokens/s** — MEASURED, `superinfer/reports/h200-back-half-serving-2026-10-29.md`
  (36.12 s / 643,666 computed tokens, baseline server metrics, 4×H200).
- Decode **606.4 output tokens/s** — MEASURED, `superinfer/reports/b-base-ks1-2026-11-07.md`,
  rk5 decode 1.649 ms/token, TTFT excluded, 4×H200.
- Host overhead **0.05 s/turn** — ASSUMPTION, the same value used by the real-load
  selection and the agentic replay MODEL.
- Node rent **$17–21/h** — MEASURED rates: $17.40/h (run 58), $21/h (run 56), quoted in
  `docs/reports/scorecard.md`; the 2026-11-08 sweep was billed $29.39/h including a
  700 GB disk, so its actual cost was higher than this plan's range.

## 2. Per-workload tasks, repeats and tokens

Dataset facts are CPU-COUNTED from the reviewed branches. Input tokens are the native
V4.1 framing of the user prompt with the pinned tokenizer; tool-use adds the first-turn
tool schemas and a MODEL 150 input tokens for each of the next four turns. Output tokens
are **not measured**; the table shows a MODEL guess and the hard cap. The table is the
**full suite at `repeats=3`**, which is the timing budget; the recommended accuracy run
uses `repeats=1` (see the sensitivity table and §3a).

| Workload | Dataset (branch) | Tasks | Repeats | Requests/task | Input tokens (p50 / total per pass) | Output guess (MODEL) | Total input ×3 | Total output ×3 | Output cap ×3 | Node-min (MODEL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math | `math.jsonl` (data-numeric `bfcdbe3a7`) | 100 | 3 | 1 | 138 / 14,954 | 512 | 44,862 | 153,600 | 9,830,400 | 4.51 |
| science | `science.jsonl` (wired by superinfer-45) | 100 | 3 | 1 | 153 / 16,394 | 512 | 49,182 | 153,600 | 9,830,400 | 4.52 |
| code-edit | `code-edit.jsonl` (data-code; **80 tasks on the merged branch**) | 80 | 3 | 1 | 148 / 12,641 | 1,024 | 37,923 | 245,760 | 7,864,320 | 6.99 |
| tool-use | `tool-use.jsonl` (tool-use branch `308ed8aed`) | 50 | 3 | ~5 (3–8 tool calls, median 4) | 1,018 / 51,388 (82 prompt + 336 schemas + 4×150 MODEL) | 1,000 | 154,164 | 150,000 | 24,576,000 | 4.89 |
| repo-qa | `repo-qa.jsonl` — **pending, superinfer-95** | — | — | — | — | — | — | — | — | **pending** |
| **Suite total** | | **330 tasks** | | **1,590** | | | **286,131** | **702,960** | **52,101,120** | **20.91** |

The suite total is **20.91 node-min = 1.39 GPU-hours** (node-min × 4 / 60). At $17–21/h
the central suite is **$5.93–7.32** of node time; the cap bound is **23.9 node-hours,
95.6 GPU-hours, $406–502**. The cap is a stop-loss, not a budget: the first run measures
actual output tokens, and if its p90 output exceeds the guess the remaining runs must be
re-budgeted before they are bought. `run_suite.py` reports `truncated` (finish_reason
`length`) and `usage_missing`; either is a signal to stop and re-read the cap.

### Output-token sensitivity at c=1 sequential

The central 20.9 min assumes workload-specific output guesses (512/512/1,024/1,000).
That is optimistic for a reasoning model on AIME and tool use. The table below varies a
uniform output length per task; the input and request counts are the same 330 tasks.

| Output tokens/task | `repeats=3` node-min | `repeats=3` $ | `repeats=1` node-min | `repeats=1` $ |
| ---: | ---: | ---: | ---: | ---: |
| central (512/512/1,024/1,000) | 20.91 | 5.93–7.32 | 6.97 | 1.97–2.44 |
| 2,000 | 56.01 | 15.87–19.60 | 18.67 | 5.29–6.53 |
| 5,000 | 137.64 | 39.00–48.17 | 45.88 | 13.00–16.06 |
| 10,000 | 273.68 | 77.54–95.79 | 91.23 | 25.85–31.93 |

**Recommendation:** use `repeats=1` for the accuracy suite at temperature 0; repeats
there only measure nondeterminism (the server is greedy). Use `repeats=3` for the timing
cells, which are the AA sweep's fixed-shape cells, not this accuracy suite. The planning
number for the baseline accuracy run is the `repeats=1` / 2,000-token row: **18.7
node-min**. If the first run's p50 output is near 5,000 or 10,000, re-budget before
buying the remaining sessions.

`run_suite.py` is sequential today (c=1). A `--concurrency N` option (to be added) would
let independent tasks share the server and cut this wall; the cost at c>1 would use the
AA sweep's measured concurrency point. The numbers above are therefore c=1 and
conservative.

The MODEL counts GPU token work, not the whole task wall. `run_suite.py` also runs the
client-side check while the node is rented (pytest for code-edit, the simulated
environment for tool-use). The measured `time_per_task` includes that check and is what
the $/task formula uses, so the MODEL node-min above is a lower bound for code-edit and
tool-use; the first run replaces it.

Notes on the shape:

- `science.jsonl` is built on `data-numeric` and is wired into `suite.json` by the
  integration (superinfer-45). If that slips, remove its 4.52 min.
- `code-edit` is **80 tasks on the merged branch**; the integration must raise the
  suite's `tasks: 40` cap to 80. Keeping the cap at 40 would save 3.5 min and halve the
  category's statistical power.
- `repo-qa` is **pending** (superinfer-95), not absent. It is excluded from the budget
  until the dataset lands; when it does, add 100 tasks × repeats at whatever input and
  output lengths its manifest records.
- Tool-use's request count is the observed `reference_calls + 1` (median 5); the task's
  `max_turns` (median 6, max 10) is the hard stop. The cap column uses the median 5
  requests, so the true cap bound is larger.
- All four sets are paired-regression probes, not absolute-accuracy sets
  (`tools/benchsuite/DATASETS.md`): math/science are 2022–2024 competition and 2023
  textbook problems; code-edit is a deterministic MBPP+ slice; tool-use is synthetic.

**Agentic replay.** 93 sessions / 862 turns; 8,159,073 new input tokens after 88.2%
prefix reuse (69,036,456 processed), 283,500 output tokens (CPU-COUNTED,
`agentic-traces.md`). At c=1 the MODEL wall is 16.1 min; at c=8 it is 10.9 min (1.08 and
0.73 GPU-hours); with no prefix reuse the bounds are 73.1 and 46.4 min. Source and
caveats: `agentic-traces-replay.md` MODEL section.

**AA sweep.** 15 runnable cells (1K/10K/100K × c=1,2,4,8,16), 3 runs each, 1,680
requests, **MEASURED 68.6 min end-to-end including its boot** on 2026-11-08
(`docs/reports/sweep-1k-10k-100k.md`). The 45 cell runs themselves occupied
02:03:35–02:43:41 UTC, a **40.1-min window**; the other 28.5 min was preparation, the
three extras (one passed, two failed on a missing client dependency) and cleanup. At
$17–21/h the full block is $19.4–24.0; the actual invoice rate was $29.39/h, so the
measured run cost about $33.6. Vision is NOT-AA.

## 3. Experiments: decision, gate, cost, and what is skipped

### (a) Baseline accuracy suite on the served stack

- **Decision:** does this stack become the reference for every paired comparison, and
  which category needs attention first?
- **Gate:** every runnable workload returns `VALID` tasks; endpoint error rate ≤ 1%;
  `usage_missing = 0` for the time/cost columns. Accuracy is recorded per category but
  has no absolute target. A workload with no dataset is `NOT-RUN`, not zero.
- **Run shape:** `repeats=1` at temperature 0. The accuracy suite is a regression
  reference, not a timing measurement; the timing cells are the AA sweep.
- **Cost:** 18.7 node-min (repeats=1, 2,000 output tokens/task) + 30-min boot = **48.7
  min, $13.8–17.0.** If the boot is shared with the agentic replay, the marginal suite
  is 18.7 min, $5.3–6.5.
- **If credit is short:** drop tool-use (the most expensive category per task: 3.0 min
  at repeats=1 and 2,000 output tokens) or lower the output cap. The baseline is never
  skipped.

### (b) Sharded-Markov flag A/B (`SUPERINFER_DSPARK_SHARDED_MARKOV=0/1`)

- **Decision:** keep the sharded Markov chain on by default, or close the lever. The
  flag exists so this needs no code edit (PR #522,
  `vllm/v1/worker/gpu/spec_decode/dspark/flags.py`).
- **Session pre-gate (the user's rule, not the kernel-PR bar):** re-time the fixed
  kernel on **1×H200** with
  `python superinfer/kernels/draft_markov/time_markov_shard.py --rows 1`. If the
  `shard-cublas` arm still saves **≥90 µs/step** after the exchange MODEL term, include
  the flag in the SXM A/B. If it does not, close the lever and skip the SXM A/B. The
  170 µs CLAIMS record-2 bar was the kernel-PR bar; run 25 measured +98.64 µs/step
  against it and closed the PR, but it is **not** this session's gate. The harness still
  prints its own `MARKOV-HARNESS-GATE` line at 170; read the `SAVING` line against 90.
- **Pre-gate cost:** ~1 GPU-hour on 1×H200, **~$3–4** (MODEL/ASSUMPTION). This is
  fundable from the current credit.
- **Serving A/B measurement:** fixed-shape cells, **`aa-1k-c1` and `aa-10k-c1`**,
  `ignore_eos=true`, same seeds. The metric is per-request decode latency (ITL/TPOT) or
  AA output speed, **paired by request**, with a 95% CI on the relative change. Do not
  use time per task on the accuracy suite for the 1.2% effect: its output lengths differ
  between arms, so the variance swamps the signal. Run the accuracy suite in both arms
  only as the **paired no-regression guard** (`repeats=1` at temperature 0).
- **Serving gate:** the paired 95% CI of the relative decode-latency change excludes 0
  **and** the point estimate is ≥ 1%; accuracy shows no significant regression (exact
  McNemar p < 0.05 against the candidate, no category losing more than 5 tasks
  one-way). If accuracy regresses, close. If the time point estimate is < 1%, close.
- **How many requests?** The sweep's per-request spread is reported as ITL p50/p95 per
  cell, not as a standard deviation; the raw per-request arrays are not in the repo.
  Treating `(p95 − p50) / 1.645` as a MODEL σ and using a paired two-sided 95% test at
  80% power (`z = 2.80`), the requests per arm to resolve 1% are:

| Cell | ITL p50 / p95 (MEASURED, sweep table) | MODEL σ | δ (1%) | N/arm, σ_d/σ = 1.0 | 0.5 | 0.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `aa-1k-c1` | 8.76 / 11.19 ms | 1.48 ms | 0.0876 ms | 2,232 | 558 | 89 |
| `aa-10k-c1` | 8.71 / 9.08 ms | 0.225 ms | 0.0871 ms | 52 | 13 | 2 |

  Plan the 0.5 pairing column as the base: **558 requests/arm on 1K-c1** and **13 on
  10K-c1**; start with 3 passes (1K 240/arm, 10K 48/arm), compute the paired CI, and add
  passes up to 7 (1K 560/arm) and 4 (10K 64/arm) if the CI is wider than 1%. The
  1K-c1 cell is expensive because its 1,000-token outputs at 190.57 tok/s take ~5.25
  s/request; 10K-c1 is ~9.40 s/request at 1,500 tokens. The base 3-pass timing is
  **28.5 min/arm**; the 7-pass maximum is 59.0 min/arm (MODEL).

- **Cost:** 2 × (30-min boot + 18.7-min accuracy suite + 28.5-min timing cells) =
  **154.4 min, $43.7–54.0.** If the CI needs the maximum N: 2 × (30 + 18.7 + 59.0) =
  215.3 min, $61.0–75.4.
- **If credit is short:** this is the **first** SXM experiment cut, and the pre-gate can
  close it before any SXM spend. If the pre-gate passes but credit is short, run the
  10K-c1 timing cell only (13–52 requests/arm, ~2–8 min/arm) and the accuracy guard;
  it resolves 1% with far fewer requests than 1K.

### (c) Agentic replay

- **Decision:** use c=1 or c=8 in the SXM session budget, and is the prefix reuse
  real? This is the only experiment on the recorded 157k-token tail.
- **Gate:** 0 shape misses, 0 endpoint errors, 0 missing usage. The c=8 wall must be
  ≤ 0.7 × the c=1 wall (the MODEL predicts 10.9 / 16.1 = 0.68); otherwise the budget
  uses c=1. The cache-hit fraction is reported as a lower bound (open-loop replay
  cannot reuse the generated tail). If the server reports cached tokens, compare the
  realized hit with the trace's 88.2%.
- **Order matters:** run c=8 before c=1, or restart the server between arms. The two
  arms replay the same prefixes, so a c=1 pass warms the prefix cache for a later c=8
  pass. Record the server's cache counters and the arm order with the result.
- **Cost:** 27.0 min for both concurrencies (MODEL, perfect reuse) = **$7.7–9.5**
  marginal on the baseline boot; add a 30-min boot if run separately (57 min,
  $16.2–20.0). The no-reuse bound is 119.5 min for both.
- **If credit is short:** run c=8 only (10.9 min, $3.1–3.8); or the first 20 sessions
  of the corpus as a smoke, and label it a subset.

### (d) AA sweep cells

- **Decision:** which AA-shaped cells we can publish (1K/10K/100K at c=1,2,4,8,16), and
  what the cost per task is at a real concurrency. This is the only c>1 measurement and
  the scorecard's biggest hole (`docs/reports/scorecard.md`).
- **Gate:** the sweep's own NOT-AA rules: a cell whose input P50 is outside ±10% of the
  workload length or whose output P50 is below the answer minimum prints `NOT-AA`, not
  a number. 15 cells × 3 runs, 0 failed requests (the 2026-11-08 run completed 1,680 of
  1,680). Vision stays NOT-AA on the language-only pin.
- **Cost:** **68.6 min MEASURED, boot included; $19.4–24.0** at $17–21/h (about $33.6 at
  the actual $29.39/h billed rate).
- **If credit is short:** run the c=1 cells only (1K/10K/100K, ~15 min MODEL) — these
  are the AA single-prompt scenario; drop the parallel/throughput cells and keep vision
  NOT-AA. If even that is short, reuse the 2026-11-08 sweep rather than re-buying it and
  label the window as that run.

## 4. SXM session schedule

Boot time is the least measured input. The 2026-11-08 sweep reached its first cell about
35 min after the instance start; a slow-download run (run 54) spent about 90 min on
weights. The schedule uses **30 min per boot** (ASSUMPTION) and shows the sensitivity.

The pre-gate is a separate 1×H200 session; it is not part of the 4×H200 SXM node time.

| Order | Session | Node | Boot | Work | Minutes | $ | GPU-h | Basis |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| 0 | P | 1×H200 | included | `time_markov_shard.py --rows 1` fixed-kernel re-time | ~60 | 3–4 | 1.0 | MODEL |
| 1 | A | 4×H200 | 30 | baseline accuracy suite repeats=1 (18.7) + agentic c=1 (16.1) + c=8 (10.9) | 75.7 | 21.4–26.5 | 5.0 | MODEL (boot ASSUMPTION) |
| 2 | B | 4×H200 | included | AA sweep, 15 cells × 3 runs, measured end-to-end | 68.6 | 19.4–24.0 | 4.6 | MEASURED (2026-11-08) |
| 3 | C | 4×H200 | 30 | Markov flag 0: accuracy suite (18.7) + timing cells, 3 passes (28.5) | 77.2 | 21.9–27.0 | 5.1 | MODEL |
| 4 | D | 4×H200 | 30 | Markov flag 1: accuracy suite (18.7) + timing cells, 3 passes (28.5) | 77.2 | 21.9–27.0 | 5.1 | MODEL |
| | **SXM total** | | | | **298.6** | **84.6–104.5** | **19.9** | MODEL |
| | **Including P** | | | | | **87.6–108.5** | | |

298.6 min = **4.98 node-hours**; at four GPUs that is **19.9 GPU-hours**. The dollar
figure is node rent, not GPU-hour rent; the two are related by ×4. The 1×H200 pre-gate
is a separate rental (~$3–4).

Variants:

- **Pre-gate fails (<90 µs/step):** skip C and D. SXM drops to sessions A+B =
  **144.3 min = 2.40 node-hours, $40.9–50.5**; add the ~$3–4 pre-gate.
- **Timing cells need the maximum N:** +60.9 min (215.3 vs 154.4 for C+D), $101.9–125.9
  SXM; $104.9–129.9 including the pre-gate.
- Agentic at c=8 only (drop the c=1 arm): −16.1 min, $80.0–98.9 SXM.
- Agentic at c=8 with no prefix reuse: +35.5 min (46.4 vs 10.9).
- Both agentic concurrencies with no prefix reuse: +92.5 min.
- If the AA sweep cells run against the already-up baseline server (same pinned serve
  config), use the measured 40.1-min cell window instead of the 68.6-min block: −28.5
  min, $76.5–94.5 SXM. The cells must be issued with `vllm bench serve` directly, not
  the sweep driver's own server launch.
- **Minimum viable:** sessions A + B only = **144.3 min = 2.40 node-hours, $40.9–50.5.**
- Boot sensitivity: every extra 30 min of boot time adds 90 min across the three SXM
  boots (A, C, D) and $25.5–31.5. If boot is 90 min (run 54's download), the SXM total is
  388.6 min = 6.48 node-hours, $110.1–136.0. The plan should not be bought without a
  boot-time measurement on the chosen offer.

**Skip order if credit is short:** (0) the 1×H200 pre-gate decides whether the Markov
A/B exists at all; (1) the SXM Markov A/B (154.4 min, $43.7–54.0) — first cut after a
failed or unaffordable pre-gate; (2) the agentic c=1 arm (keep c=8); (3) the AA c>1
cells (keep the three c=1 cells); (4) reduce the baseline suite. The last things cut are
the baseline accuracy suite and the AA c=1 cells, because they are the regression
reference and the only AA-shaped numbers.

## 5. What would change this plan

- The first baseline run measures output tokens. If p50 output is near 5,000 or 10,000
  rather than 2,000, the baseline suite is 45.9 or 91.2 min at repeats=1 and the SXM
  schedule must be re-budgeted before the remaining sessions are bought. A nonzero
  `truncated` count means the 32,768 cap is being hit and the output budget is not
  understood.
- `repo-qa` is pending (superinfer-95). When it lands, add 100 tasks × repeats to the
  suite; its input/output lengths are not in this budget.
- A `--concurrency N` option in `run_suite.py` would cut the sequential accuracy wall;
  the plan's suite numbers are c=1 until it exists.
- A boot-time measurement on the chosen offer replaces the 30-min assumption; it is the
  largest uncertainty in the schedule.
- The Markov lever is decided by two things only: the 1×H200 re-time (≥90 µs/step
  includes it) and the paired serving A/B (CI excluding 0, point ≥1%, no accuracy
  regression). The 170 µs CLAIMS bar is the kernel-PR bar and is not used here.
- Funding: the current ~$15 credit buys the 1×H200 pre-gate and little else. The
  minimum viable SXM session needs a $26–36 top-up; the full plan needs $73–94.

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
`superinfer/kernels/draft_markov/CLAIMS.md`.

## 0. The four decisions and the total

| # | Experiment | Decision it changes | Node-min | $ at $17–21/h |
| --- | --- | --- | ---: | ---: |
| a | Baseline suite on the served stack | is this stack a valid reference for paired comparisons | 47.4 | 13.4–16.6 |
| b | Sharded-Markov flag A/B | keep `SUPERINFER_DSPARK_SHARDED_MARKOV=1` on by default, or close it | 94.8 | 26.9–33.2 |
| c | Agentic replay, c=1 and c=8 | c=1 or c=8 in the SXM session budget; is prefix reuse real | 27.0 (+boot if not shared) | 7.7–9.5 |
| d | AA sweep cells | which AA-shaped cells we can publish, and cost at c>1 | 68.6 (boot included) | 19.4–24.0 |

Node-min and $ in this table are MODEL, built from the rates in §1 and the 30-min boot
ASSUMPTION; the AA sweep block is MEASURED. Base schedule, four separate rentals, with
the agentic replay sharing the baseline suite's boot: **237.9 min = 3.96 node-hours =
15.9 GPU-hours, $67.4–83.3.** The minimum
viable session (baseline + agentic + AA sweep) is **143.0 min = 2.38 node-hours,
$40.5–50.1.** The Markov A/B is the last item and the first one cut: run 25 already
measured it below its pre-registered step gate (§3b). Section 4 gives the boot-by-boot
schedule and the sensitivity to boot time. The four blocks in the table are additive;
the agentic replay shares the baseline boot in the schedule but its 27.0 min is counted
once.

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
are **not measured**; the table shows a MODEL guess and the hard cap. `repeats = 3` is
the suite default.

| Workload | Dataset (branch) | Tasks | Repeats | Requests/task | Input tokens (p50 / total per pass) | Output guess (MODEL) | Total input ×3 | Total output ×3 | Output cap ×3 | Node-min (MODEL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math | `math.jsonl` (data-numeric `bfcdbe3a7`) | 100 | 3 | 1 | 138 / 14,954 | 512 | 44,862 | 153,600 | 9,830,400 | 4.51 |
| science | `science.jsonl` (same branch; not yet in `suite.json`) | 100 | 3 | 1 | 153 / 16,394 | 512 | 49,182 | 153,600 | 9,830,400 | 4.52 |
| code-edit | `code-edit.jsonl` (data-code; 80 built, suite cap 40) | 40 | 3 | 1 | 150 / 6,048 | 1,024 | 18,144 | 122,880 | 3,932,160 | 3.49 |
| tool-use | `tool-use.jsonl` (tool-use branch `308ed8aed`) | 50 | 3 | ~5 (3–8 tool calls, median 4) | 1,018 / 51,388 (82 prompt + 336 schemas + 4×150 MODEL) | 1,000 | 154,164 | 150,000 | 24,576,000 | 4.89 |
| repo-qa | `repo-qa.jsonl` — **no dataset on any reviewed branch** | — | — | — | — | — | — | — | — | **NOT-RUN** |
| **Suite total** | | **290 tasks** | | | | | **266,352** | **580,080** | **48,168,960** | **17.42** |

The suite total is **17.42 node-min = 1.16 GPU-hours** (node-min × 4 / 60). At $17–21/h
the central suite is **$4.93–6.10** of node time; the cap bound is **22.1 node-hours,
88.4 GPU-hours, $376–464**. The cap is a stop-loss, not a budget: the first baseline run
measures actual output tokens, and if its p90 output exceeds twice the guess the
remaining repeats must be re-budgeted before they are bought. `run_suite.py` reports
`truncated` (finish_reason `length`) and `usage_missing`; either is a signal to stop and
re-read the cap.

The MODEL counts GPU token work, not the whole task wall. `run_suite.py` also runs the
client-side check while the node is rented (pytest for code-edit, the simulated
environment for tool-use). The measured `time_per_task` includes that check and is what
the $/task formula uses, so the MODEL node-min above is a lower bound for code-edit and
tool-use; the first run replaces it.

Notes on the shape:

- `science.jsonl` must be wired into `suite.json` (the numeric branch builds it but the
  shipped suite still names only math). If it is not wired, remove its 4.52 min.
- `code-edit` uses the suite's 40-task cap, not all 80 built tasks. Raising it to 80
  doubles code-edit to 7.0 min; that is the cheapest way to add statistical power.
- `repo-qa` is a suite entry with no data; the runner prints `NOT-RUN`, never zero
  accuracy. It is excluded from the total until a dataset exists.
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

### (a) Baseline suite on the served stack

- **Decision:** does this stack become the reference for every paired comparison, and
  which category needs attention first?
- **Gate:** every runnable workload returns `VALID` tasks; endpoint error rate ≤ 1%;
  `usage_missing = 0` for the time/cost columns. Accuracy is recorded per category but
  has no absolute target. A workload with no dataset is `NOT-RUN`, not zero.
- **Cost:** 17.4 node-min (MODEL) + 30-min boot = **47.4 min, $13.4–16.6.** If the boot
  is shared with the agentic replay, the marginal suite is 17.4 min, $4.9–6.1.
- **If credit is short:** run one repeat instead of three (5.8 min) and label
  `repeats=1`; if still short, drop tool-use (4.9 min, the most expensive per task) and
  keep math, science and code-edit. The baseline itself is never skipped.

### (b) Sharded-Markov flag A/B (`SUPERINFER_DSPARK_SHARDED_MARKOV=0/1`)

- **Decision:** keep the sharded Markov chain on by default, or close the lever. The
  flag exists so this needs no code edit (PR #522,
  `vllm/v1/worker/gpu/spec_decode/dspark/flags.py`).
- **Pre-registered gate from `superinfer/kernels/draft_markov/CLAIMS.md`:** record 2
  asks for a mean saving ≥ 170 µs/step, a 95% CI half-width ≤ 85, and a CI inside
  [85, 233] µs/step, with the H200 bitwise check PASS and the mutant failing. Run 25
  MEASURED **+98.64 µs/step** (CI [98.44, 98.83]), below 170. The lever is expected
  CLOSED; the A/B is a confirm-or-close, not a new capability.
- **Serving gate for the A/B:** paired per-category accuracy shows no significant
  regression (exact McNemar p < 0.05 against the candidate, no category losing more
  than 5 tasks one-way; with 3 repeats use the majority outcome per task), **and** the
  paired time-per-task improvement is ≥ 1.0% with a 95% CI excluding 0. The 1.0% is
  the served share of the measured step saving: 98.64 / 8196 = 1.20%. If accuracy
  regresses, close. If time < 1%, close.
- **Measurement:** two arms, flag 0 and 1, same suite and repeats, paired by
  task/repeat; report `time_per_task` (MEASURED), `derived_time_per_task` (DERIVED
  AA-v3) and per-category accuracy. The sharded-cublas arm is bitwise on H200, so an
  accuracy difference is a red flag, not an expected trade.
- **Cost:** 2 × (30-min boot + 17.4-min suite) = **94.8 min, $26.9–33.2.** A scoped arm
  (math + science, one repeat: 2 × (30 + 9.0) = 78 min, $22.1–27.3) if credit is short.
- **If credit is short:** this is the **first** experiment cut. Run 25 already measured
  it below the CLAIMS gate; the expected outcome is "leave the flag at its default".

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

| Order | Session | Boot | Work | Minutes | $ at $17–21/h | GPU-h | Basis |
| ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| 1 | A | 30 | baseline suite (17.4) + agentic replay c=1 (16.1) + c=8 (10.9) | 74.4 | 21.1–26.0 | 4.96 | MODEL (boot ASSUMPTION) |
| 2 | B | included | AA sweep, 15 cells × 3 runs, measured end-to-end | 68.6 | 19.4–24.0 | 4.57 | MEASURED (2026-11-08) |
| 3 | C | 30 | Markov flag 0: suite | 47.4 | 13.4–16.6 | 3.16 | MODEL (boot ASSUMPTION) |
| 4 | D | 30 | Markov flag 1: suite | 47.4 | 13.4–16.6 | 3.16 | MODEL (boot ASSUMPTION) |
| | **Total** | | | **237.9** | **67.4–83.3** | **15.9** | MODEL |

237.9 min = **3.96 node-hours**; at four GPUs that is **15.9 GPU-hours**. The dollar
figure is node rent, not GPU-hour rent; the two are related by ×4.

Variants:

- Agentic at c=8 only (drop the c=1 arm): −16.1 min, $62.8–77.6; the c=8-vs-c=1
  decision then rests on the MODEL prediction, not a measurement, and must be labelled
  MODEL.
- Agentic at c=8 with no prefix reuse: +35.5 min (46.4 vs 10.9), $77.5–95.7.
- Both agentic concurrencies with no prefix reuse: +92.5 min (73.1 + 46.4 vs 16.1 +
  10.9), $93.6–115.6.
- If the AA sweep cells run against the already-up baseline server (same pinned serve
  config), use the measured 40.1-min cell window instead of the 68.6-min block: −28.5
  min, $59.3–73.3 total. The cells must be issued with `vllm bench serve` directly,
  not the sweep driver's own server launch.
- If the AA sweep is run on an already-up node and its 68.6 min excludes the boot, add
  30 min: $75.9–93.8 total.
- **Minimum viable:** sessions A + B only = **143.0 min = 2.38 node-hours, $40.5–50.1.**
- **Maximum useful:** the four-session schedule plus both no-reuse agentic bounds:
  330.4 min = 5.51 node-hours, $93.6–115.6.
- Boot sensitivity: every extra 30 min of boot time adds 90 min across the three
  explicit boots (A, C, D) and $25.5–31.5. If boot is 90 min (run 54's download), the
  base schedule is 417.9 min = 6.96 node-hours, $118.4–146.3. The plan should not be
  bought without a boot-time measurement on the chosen offer.

**Skip order if credit is short:** (1) the Markov A/B (94.8 min, $26.9–33.2) — already
below its CLAIMS step gate; (2) the agentic c=1 arm (keep c=8); (3) the AA c>1 cells
(keep the three c=1 cells); (4) reduce the baseline to one repeat. The last things cut
are the baseline suite and the AA c=1 cells, because they are the regression reference
and the only AA-shaped numbers.

## 5. What would change this plan

- The first baseline run measures output tokens. If p50 output is above ~2× the MODEL
  guess, the suite cost and the cap stop-loss move; if `truncated` > 0, the 32,768 cap
  is being hit and the output budget is not understood.
- A repo-qa dataset would add a fifth workload. Until it exists, the suite has three
  runnable paired workloads (math, code-edit, tool-use), or four once `science.jsonl`
  is wired into `suite.json`.
- A boot-time measurement on the chosen offer replaces the 30-min assumption; it is the
  largest uncertainty in the schedule.
- If the Markov flag A/B is cut, the serving result is unchanged from run 25: the
  sharded-cublas arm saves 98.64 µs/step (MEASURED) but misses the 170 µs/step
  worthwhile-gain gate, so the default stays as shipped.

# Benchmark plan: the task suite, the AA cells, and the agentic replay

Status: revision 4 for review, 2026-11-09, after the independent methodology review, the
final integration (`benchsuite/integration` @ `f0fbde59b`), and the Markov serving-chain
finding (PR #525 plus today's 1×H200 re-time). CPU-only plan; no GPU has been rented for
it beyond the two 1×H200 kernel runs named in §3b. The rule this plan follows: **no GPU
spend without a named decision.** Every experiment below names the decision it changes,
its gate, its cost, and what is dropped first if credit is short.

Labels used throughout:

- **MEASURED** — a number copied from a run in this repository, with the source file.
- **MODEL** — arithmetic on MEASURED rates plus an explicit assumption.
- **CPU-COUNTED** — a corpus fact computed on the CPU (tokens, tasks, hashes), not a
  serving measurement.
- **ASSUMPTION** — a planning input with no measurement behind it.

Inputs read for this plan: the final integration `benchsuite/integration` @
`f0fbde59b` (`tools/benchsuite/DATASETS.md`, `suite.json` v0.5.0,
`data/code-edit.manifest.json`, `data/tool-use.manifest.json`,
`data/repo-qa.manifest.json`), `benchsuite/runner-fixes` at `5dba3506e`
(`run_suite.py`), this plan's agentic traces (`data/agentic-traces.md`,
`data/agentic-traces-replay.md`), `tools/sweep/README.md` and `plan.json`,
`docs/reports/sweep-1k-10k-100k.md`, `docs/reports/scorecard.md`,
`superinfer/kernels/draft_markov/CLAIMS.md` plus `time_markov_shard.py`, and the
reviewer's power calculation (2026-11-09).

## 0. The decisions, the total, and the funding

| # | Experiment | Decision it changes | Node-min | $ at $29.39/h | $ at $17–21/h (if available) |
| --- | --- | --- | ---: | ---: | ---: |
| p | 1×H200 Markov re-time (pre-gate) | is the sharded kernel fast enough to ship, and is the serving A/B runnable | ~60 (1×H200) | ~4 (paid 2026-11-09) | ~4 |
| a | Baseline + A/A numerics churn | is this stack a valid reference; what is the churn floor | 132.4 | 64.9 | 37.5–46.3 |
| b | Sharded-Markov serving A/B | **dropped**: the serving chain is Blackwell-only (§3b); kernel measured separately | 0 | 0 | 0 |
| c | Agentic replay, c=1 and c=10 (inside A) | the agentic speed input to the scorecard at both concurrencies; is prefix reuse real | 27.0 | 13.2 | 7.7–9.5 |
| d | AA sweep cells (on A's server), 1k/10k/100k × {1,10} | the 1k/10k/100k speed inputs to the scorecard | 26–29 | 12.7–14.2 | 7.4–10.2 |

**$29.39/h is the rate the only offer that met our filters actually billed**
(`docs/reports/sweep-1k-10k-100k.md` §1). The $17–21/h column is the rate from earlier
runs (run 58 $17.40/h, run 56 $21/h) and is shown only as an "if available" alternative.
All node-min and $ are MODEL from the rates in §1 and the 30-min boot ASSUMPTION; the AA
sweep block is MEASURED.

Base SXM schedule (A+B, agentic and the A/A numerics sharing A's boot, the AA sweep
sharing A's server):
**185–188 min = 3.08–3.14 node-hours = 12.3–12.6 GPU-hours, $90.8–92.3 at
$29.39/h** (or $52.5–65.9 if a $17–21/h offer exists). The sweep row is re-derived
from its 6 headline cells' token work (176,000 output + 3.58M input tokens, 26–29 min
with boot, §2/§3d), the replay row is both closed-loop arms (c=1 and c=10), and the
suite is one c=10 pass on the committed ~70% subset (48.4 min). Session C (the 4×H200
Markov A/B) is removed: the serving sharded chain is Blackwell-only, so on H200 both
flag arms run the fused sampler and the A/B would be a null experiment (§3b). The
1×H200 kernel pre-gate has been paid (2026-11-09); it is outside the SXM total.

**Update 2026-11-11, after the DeepSeek V4.1 Flash API run
(`superinfer/reports/aa-api-flash-2026-11-10.md`).** Two rows change:

- **Suite.** The suite row is now measured, not guessed: the session's
  340-task subset produced 1,026,084 output tokens (43% of them closed-book,
  mostly cap hits) and 2.35M input tokens. At the c=10 rates above, that is
  about **55 min** instead of 48.4.
- **Natural-length replay (new step).** The session adds a natural-length
  closed-loop replay at c=10 (`--natural-replay-concurrency`, default 10).
  The scorecard's token ratio puts 84.7% on class A and takes its pairs only
  from natural-length arms, so without this arm a later comparison against
  this baseline is `NOT-COMPARABLE(token-ratio)`. Its output was 686k tokens
  on the API (2.4x the traces' fixed lengths), which comes to **26–43 min**:
  26 if it scales like §3c's c=10 arm with perfect reuse, 43 at the c=10
  decode rate plus the uncached prefill.

The schedule becomes **about 218–238 min (3.6–4.0 node-hours), $107–117 at
$29.39/h** ($61–83 at $17–21/h). The hard cap (420 min) and the funding gate
($205.7) are unchanged. Pass `--natural-replay-concurrency 0` to skip the
arm, but the baseline is then speed-only.

**First SXM run: the AA minimum on Runcrate (2026-11-11).** Vast had no
4×H200 offers all day, so the first run is
`aa-session-sxm.sh --provider runcrate --minimal` on the Johannesburg 4×H200
SXM container ($21/h). `--provider runcrate` answers the launcher's
`vastai`/`ssh`/`scp` calls through `scripts/providers/runcrate/`. Runcrate
stops the node itself at `--max-min` (`--max-runtime`). Before the deadman,
an on-node preflight checks for 4× "NVIDIA H200", driver ≥580, NVLink and
≥600 GB free on `/data`, which is moved to `/root` because the container `/`
is too small for the 510 GB of weights. `--minimal` keeps:

- model 1017 with the AA sampling profile;
- the 1k/10k/100k sweep at c=1 and c=10, with 4,000 fixed output tokens and
  `max_error_rate 0`;
- the fixed-length replay at c=1 and c=10 (prefix caching on);
- the 82-task `task-subset-aa-sxm-small.json` (no closed-book).

It drops the diagnostic concurrencies, the natural-length arm (the token
ratio is then `NOT-COMPARABLE`) and the 340-task suite. The estimate is
~30–40 min of boot and download, ~40–45 min of sweep, ~27 min of replay and
~15 min of suite: **about 2–2.2 h, $42–47**. The hard cap is 180 min ($63).

**Split into short runs (2026-11-12, owner instruction).** Seven Runcrate
attempts failed before measuring anything, so no single long session is run.
Each piece is its own `--stage` run, with its own `--max-min` cap, deadman and
teardown. Evidence is pulled before the destroy, and a passed stage goes into
`~/superinfer-logs/aa-stages.tsv`, so it is not rented again. At Vast's 4×H200
SXM ($26.84/h, Japan):

| Stage | What runs | Estimate | Cap (credit gate) |
| --- | --- | --- | --- |
| `setup` | bring-up, `node_check` (names any file differing from RECORD); no weights | ~10–15 min | 30 min ($13.42) |
| `sweep` | + weights, serve, probes, 1K/10K/100K at c=1/c=10 | ~100–110 min | 120 min ($53.68) |
| `suite` | + weights, serve, probes, 82 quality tasks | ~70–80 min | 90 min ($40.26) |
| `replay` | + weights, serve, probes, agent sessions at c=1/c=10 | ~85–95 min | 105 min ($46.97) |

Every stage after `setup` downloads the 510 GB of weights again (~35 min,
~$16) because each node is destroyed. The scorecard needs every stage's
evidence and is assembled locally after the last one.

**Funding.** The last recorded Vast credit is **$5.53 (2026-11-09, after the 1×H200
re-times)**. The launcher refuses to rent unless credit covers its **hard cap**,
`dph × --max-min` = 29.39 × 420/60 = **$205.7** — not the expected spend. The top-up must
therefore be at least **$200.2** ($205.7 − $5.53), even though the expected session is
$90.8–92.3. At $17–21/h the gate is $119.0–147.0 and the top-up $113.5–141.5. There is
no larger "full" session to fund now: removing C is the 165.4-min cut.

The served stack is the pinned DSpark config in `tools/sweep/plan.json`: TP4,
`max_model_len 1048576`, `max_num_seqs 16`, DSpark k5, standard rejection. The 1M
context covers the agentic corpus's 157,115-token maximum turn.

## 1. Metric table: AA v3/v5 and AA-AgentPerf → ours

The public AA methodology was reviewed on 2026-11-09. The performance page is
<https://artificialanalysis.ai/methodology/performance-benchmarking>; the hardware
comparator is <https://artificialanalysis.ai/hardware-inference-stack/datacenter>
(AA-AgentPerf). The verified definitions, our mapping, the deviations (including model
identity) and the unknowns are in
[aa_methodology.md](../../docs/benchmarking/aa_methodology.md). Where we deviate, the
row is marked **NOT-AA**.

| Metric | AA v3/v5 | Ours | Label |
| --- | --- | --- | --- |
| **Time per Index task** (primary) | Derived, not timed: `Σ_i w_i · (answer+reasoning tokens per task)_i / S`; `w_i` are Index weights; `S` is the equal-weight mean of 1k/10k/100k/multi-turn output speeds, a 5-day mean of run medians, failures = 0 | `aa_scorecard.py` computes the same formula with the committed AA token profile: `Σ_i w_i · OutTok_i^AA · r / S_ours(c)`, `c ∈ {1,10}`. `S_ours(c)` is the equal-weight mean of 1k/10k/100k (sweep) and agentic (closed-loop replay, tool time excluded) median per-request speeds; `r` is our paired suite token ratio (1.0 for the baseline). The suite's measured `time_per_task_s` and `derived_time_per_task_s` are diagnostics only | **AA formula, AA token profile, our speed; not AA-measured** — one run, not 5 days; `r` reported with a CI (TOKEN-PROFILE-CHANGED when the CI excludes 1 and \|r−1\| > 0.05) |
| **Cost per Index task** (primary) | Provider token prices × tokens (input, cached input, cache write, output), Index-weighted, at first-party prices with AA's live cache-hit rate; the blended price uses 7:2:1 | `aa_scorecard.py` reports two numbers: **api_price** (AA formula with AA tokens × r and 1017 prices; must reproduce AA's $0.602 within 1% at r=1 — a self-check) and **self_hosted** (`Σ_i w_i · OutTok_i^AA · r × node_usd_per_s / X_ours(c)`, `X_ours(c)` the equal-weight harmonic-consistent mean of aggregate output throughput). The suite's token-priced `cost_per_task`/`SUITE-COMPUTE` are diagnostics. Pricing **assumes the pinned revision is the 1017 release**, unverified | api_price is AA-shaped; self_hosted is **ours, not AA** (actual rented $/h, our serving). Neither is an AA measurement |
| **Accuracy** | AA Intelligence Index: a multi-benchmark leaderboard score | The suite provides per-workload `accuracy_all`/`accuracy_valid`, a macro mean, and the paired token ratio `r`. Primary decision evidence remains the token-level numerics guard (§3a). Tasks never dispatched are reported separately, not as wrong | **NOT-AA** — different purpose and scale; the suite's accuracy is deliberately not the Index score |
| **Endpoint error rate** | AA publishes an Endpoint Error Rate; a multi-turn session counts as one request and fails if any request fails; truncation, invalid requests and safety blocks are excluded | `aa_scorecard.py` reports AA's definition over the four perf workloads at each c: endpoint-side failures / requests, a multi-turn session as one unit, client-invalid failures excluded but shown alongside; the suite/replay lines stay as diagnostics | **AA-shaped** — same idea over one boot; our window is not AA's 5 days |

Supporting AA metrics, for the sweep cells only:

| Metric | Mapping | Label |
| --- | --- | --- |
| TTFT | request send → first output token; same definition and units as AA | AA-shaped (content and window differ) |
| Output speed | AA counts output tokens (including reasoning) over the request's **full duration, including TTFT**. Our `inclusive_speed_tok_s = completion_tokens / (last − send)` matches; `decode_tok_s = (tokens − first_chunk)/(last − first)` excludes TTFT | inclusive speed AA-shaped; decode speed **NOT-AA** (diagnostic only) |
| Total response time for 100 output tokens | `TTFT + 100 / inclusive_speed_tok_s` | AA-shaped |
| End-to-end response time | `TTFT + Σ ITL` | AA-shaped |
| ITL | `median_itl_ms` | diagnostic, not an AA headline |
| Time to first answer token | no reasoning/answer boundary in our client | **NOT-AA** |
| Answer tokens | usage `completion_tokens` includes reasoning; no split | **NOT-AA** |
| Vision workload | the pinned serve is `language_model_only=true`; no image path | **NOT-AA** |
| v3 sustained load / 5-day median / fail-on-any-request | one boot, real-text prompt sets, no sustained-load scenario | **NOT-AA** for a headline; shape match only |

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
operating-point axis). The external numbers (97% KV reuse, ~150/P95 ~2K output, ~372–392
batch-1 tok/s) are a secondary source, **as reported by AA and not independently
verified**, accessed 2026-11-09.

**Agentic output volume.** The 59k figure is the AA **Intelligence Index v5 median output
tokens per task across the whole index**, not an agentic-task number (the earlier draft
wrongly attributed it). Our recorded sessions have median 2,187 output tokens (CPU-COUNTED,
`agentic-traces.md`); the contextual comparison is index-wide only. The closer shape is
AA-AgentPerf's median ~150 / P95 ~2K output per request; our per-turn output p50 is 83
tokens and p90 924.

**Reasoning mode and sampling.** The suite's `aa` profile always sends temperature 0.6,
top_p 1, `reasoning_effort="max"` and `max_tokens=65,536`; the default profile keeps
temperature 0. The sweep sends 0.6 / top_p 1 from its plan. The replay sends temperature
0. The agentic trace pins `thinking_mode="thinking", reasoning_effort="high"` in its
`input_sha256` and the replay verifies the rendered prompt, so the traces use **high**
while the suite uses **max**; that difference must be stated whenever the two are
compared. AA uses "max" effort, but the label is not formally defined and the server
mapping is unverified. The answer-vs-reasoning token split is **NOT-AA**, and
`completion_tokens` includes reasoning.

**Timing prompt content.** The 2026-11-08 sweep measured acceptance length ~2.15 on
random tokens versus 3.4–4.4 on real agent text, so the plan no longer uses
random-token prompts: the sweep consumes the real-text `aa-prompts-*.jsonl.gz` sets, the
replay uses the SWE-smith prefixes, and the fixed-shape timing arms are real text.

**Cost examples at $29.39/h (MODEL).** A math/science task at ~900 ms is $0.0074; a
code-edit task at ~1.75 s is $0.0143; a five-turn tool-use task at ~1.96 s is $0.0160; a
repo-qa-100k task at ~6.5 s (mostly prefill) is $0.0531. At $17–21/h the same tasks are
$0.0043–0.0053, $0.0082–0.0102, $0.0092–0.0114 and $0.0307–0.0380.

Rates shared with `agentic-traces-replay.md`:

- Prefill **17,820 computed tokens/s** — MEASURED, `superinfer/reports/h200-back-half-serving-2026-10-29.md`
  (36.12 s / 643,666 computed tokens, baseline server metrics, 4×H200).
- Decode **606.4 output tokens/s** — MEASURED, `superinfer/reports/b-base-ks1-2026-11-07.md`,
  rk5 decode 1.649 ms/token, TTFT excluded, 4×H200.
- Host overhead **0.05 s/turn** — ASSUMPTION.
- Node rent **$29.39/h** — MEASURED, the 2026-11-08 sweep invoice
  (`docs/reports/sweep-1k-10k-100k.md` §1); $17–21/h is the earlier-run alternative.

## 2. Per-workload tasks, repeats and tokens

Dataset facts are CPU-COUNTED against the final integration
`benchsuite/integration` @ `f0fbde59b` (code-edit 69, math 100, science 100, tool-use
50, repo-qa 1k/10k/100k 30 each plus the 90-task closed-book control; all repeats=1).
Input tokens are the native V4.1 framing of the user prompt with the pinned tokenizer:
the dataset token count plus exactly 30 framing tokens per single-turn chat request
(checked: math 11,954 direct + 3,000 = 14,954). The repo-qa files record `tokens` for
the complete context+question prompt, so their totals add the same 30 per request.
Tool-use adds the first-turn tool schemas and a MODEL 150 input tokens for each next
turn. Output tokens are **not measured**; the table shows a MODEL guess and the hard
cap. `repeats=1` is the integration's `suite.json` value; the sensitivity table below
sets the plan total.

| Workload | Dataset (integration `f0fbde59b`) | Tasks | Requests/task | Input tokens (p50 / total per pass) | Output guess (MODEL) | Total input | Total output | Output cap | Node-min (MODEL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math | `math.jsonl` | 100 | 1 | 140 / 14,954 | 512 | 14,954 | 51,200 | 3,276,800 | 1.51 |
| science | `science.jsonl` (final; wired by superinfer-45) | 100 | 1 | 143 / 15,621 | 512 | 15,621 | 51,200 | 3,276,800 | 1.51 |
| code-edit | `code-edit.jsonl` (69 kept of 80 candidates; 11 audit drops) | 69 | 1 | 184 / 13,692 | 1,024 | 13,692 | 70,656 | 2,260,992 | 2.01 |
| tool-use | `tool-use.jsonl` | 50 | ~5 (3–8 tool calls, median 4) | 1,018 / 51,388 (82 prompt + 336 schemas + 4×150 MODEL) | 1,000 | 51,388 | 50,000 | 8,192,000 | 1.63 |
| repo-qa-1k | `repo-qa-1k.jsonl.gz` | 30 | 1 | 1,030 / 30,903 | 512 | 30,903 | 15,360 | 983,040 | 0.48 |
| repo-qa-10k | `repo-qa-10k.jsonl.gz` | 30 | 1 | 10,030 / 300,898 | 512 | 300,898 | 15,360 | 983,040 | 0.73 |
| repo-qa-100k | `repo-qa-100k.jsonl.gz` (30 × 100k prefill) | 30 | 1 | 100,030 / 3,000,879 | 512 | 3,000,879 | 15,360 | 983,040 | 3.25 |
| repo-qa-closed | `repo-qa-closed.jsonl.gz` (control) | 90 | 1 | 93 / 8,387 | 512 | 8,387 | 46,080 | 2,949,120 | 1.35 |
| **Suite total** | | **499 tasks** | | **699 requests** | | **3,436,722** | **315,216** | **22,904,832** | **12.46** |

At $29.39/h the central suite is **$6.10** on the separate `SUITE-COMPUTE` node line; at $17–21/h, $3.53–4.36. The
cap bound depends on the profile. The table's 32,768-per-request cap is 10.6 node-hours
($310 at $29.39/h); the **aa profile caps at 65,536**, so one c=1 pass at the cap is
699 × 65,536 = 45,809,664 output tokens = 75,542 s ≈ **1,259 min**, far beyond the
420-min hard cap. The plan does not budget the cap: it budgets measured output (the 10k
row), and the launcher's 415-min on-box timeout plus the 420-min watchdog stop a
pathological run and still pull evidence. The cap is a stop-loss, not a budget.

### Output-token sensitivity at c=1 sequential

The central 12.5 min assumes workload-specific output guesses
(512/512/1,024/1,000/512/512/512/512). That is optimistic for a reasoning model on AIME
and tool use. **The plan total uses the 10,000-token row**, per the review; session A's
measured output replaces it for the remaining budget. Repeats are fixed at 1.

| Output tokens/task | node-min | $ at 29.39 |
| ---: | ---: | ---: |
| central (512/512/1,024/1,000/512/512/512/512) | 12.46 | 6.10 |
| 2,000 | 31.23 | 15.30 |
| 5,000 | 72.37 | 35.45 |
| 10,000 | 140.94 | 69.04 |

**Recommendation:** `repeats=1` for the suite. The launcher runs the `aa` profile, which
sends temperature 0.6 (AA's reasoning default), not temperature 0; a repeat would then
also measure sampling spread, and the suite is secondary anyway. `repeats=3` stays only
in the AA sweep's fixed-shape timing cells. The primary numerics guard is token-level
and does not depend on task repeats.

**One pass at c=10.** The suite's job is an accuracy guard plus the token-ratio check;
its wall time is diagnostic, so a c=1 pass would buy no primary metric. The c=10 pass is
MODEL from the 2026-11-08 sweep's measured 10K scaling (c=8/c=1 = 325.38/159.60 = 2.04×
aggregate decode; prefill 1.61× at 100K and 3.82× at 10K): 6.2 min central, 15.4 at 2k,
35.5 at 5k, **69.1 at 10k** for the full pass. The plan uses the 10k row and the
committed ~70% subset, so the suite step is **48.4 min** (69.1 × 0.70).

`run_suite.py` supports `--concurrency 10` (landed on the integration branch); the
c=10 pass shares the server across independent tasks and the minutes use the AA sweep's
measured aggregate scaling. The launcher passes exactly that level, so the c=10
estimate is the one that applies.

**`wall_s` and cost.** `wall_s` in `run_suite.py` is the streamed completion wall only
(send → final token); the client-side check (pytest for code-edit, the simulated
environment for tool-use) runs after it and is **not** included. The integrated cost is
`cost_per_task = price_node_per_hour × suite_elapsed / tasks`, where `suite_elapsed` is
the whole suite wall including those checks; it prints UNPRICED when the price is 0. The
node-min table above is the GPU-token work, a lower bound on the elapsed-based cost; the
first run replaces it.

Notes on the shape:

- `science.jsonl` is final on the integration branch (superinfer-45 landed); the dataset
  is now 15,621 framed input tokens over 100 tasks. If it is excluded, remove 1.51 min.
- `code-edit` is **69 tasks**: 11 of the 80 candidates were dropped by the semantic
  audit for unspecified-or-incorrect oracle behavior, with reasons in
  `code-edit.manifest.json`. The suite's `tasks` is 69; there is no cap to raise.
- `repo-qa` has landed (superinfer-95): 30 tasks each at ~1K/10K/100K, plus 90
  closed-book rows. The 100K bucket is 30 × 100K prompt tokens: 3.0M prefill tokens, or
  2.8 min at 17,820 computed tok/s, the largest single row in the table. All four
  repo-QA workloads are single-turn exact-match checks with one accuracy repeat.
- **Closed-book control.** The 90 closed rows repeat the same questions with no context;
  vLLM source is likely in training data, so the headline is **with-context accuracy
  minus closed-book accuracy**, per bucket and per kind, not raw with-context accuracy.
  The closed prompts are short (median 63 tokens), so this row is cheap to include.
- Tool-use's request count is `reference_calls + 1` (median 5); `max_turns` (median 6,
  max 10) is the hard stop. The cap column uses the median 5 requests.
- All sets are paired-regression probes, not absolute-accuracy sets
  (`tools/benchsuite/DATASETS.md`).
- The runner reports `accuracy_all` (endpoint failures in the denominator; AA-shaped)
  and `accuracy_valid` (excludes them); accuracy is read from those fields, never
  recomputed by hand.

**Agentic replay.** 93 sessions / 862 turns; 8,159,073 new input tokens after 88.2%
prefix reuse (69,036,456 processed), 283,500 output tokens (CPU-COUNTED,
`agentic-traces.md`). Closed-loop at c=1 16.1 min and c=10 10.9 min (1.08/0.73
GPU-hours); no-reuse bounds 73.1/46.4 min. Real-text content, so the DSpark acceptance
is the served one. Both arms are inputs to the scorecard's agentic speed, so the
launcher runs both rather than choosing one.

**AA sweep.** The plan is 6 runnable cells (1K/10K/100K × **c=1,10**), **one run each,
64 requests per concurrency level (128 total)**: 32 prompts at 1K, 16 at 10K and 16 at 100K, with
fixed output lengths 1,000 / 1,500 / 2,000 (`tools/sweep/plan.json`, runs=1; the launcher
passes the plan through). That is **176,000 output tokens and 3.58M input tokens** of
real-text work. Prompts are the real-text `aa-prompts-*.jsonl.gz` sets, so the DSpark
acceptance is the served one, not a random-token lower bound. Re-derived at the measured
rates (§1): prefill 3.58M / 17,820 tok/s = 3.35 min; decode 88,000 tokens per level at
159.6 tok/s for c=1 (9.2 min) and at the measured c-scaling (2.04× at c=10, 4.5 min);
~17 min of measurement + 7.6 boot + ~2 min cell overhead ≈ **26–29 min (MODEL)**,
$12.7–14.2 at $29.39/h; the driver's own stop is `budget_min=165`. The launcher runs an
AA-only plan copy: the optional extras (`real160-p95`, `gsm8k-c1`) are dropped because
the session is AA-only; `real-al` was removed from the plan. If the server is not reused,
add the 30-min boot back.

## 3. Experiments

### (a) Baseline, the primary numerics guard, and the A/A churn floor

- **Decision:** is this stack a valid reference, and what is the run-to-run churn that
  the guards must beat? The primary evidence is token-level, because the task-accuracy
  guard is underpowered: exact McNemar power for a 2-point drop is 0.015 (0% churn),
  0.048 (3% churn) and 0.039 (10% churn) at N=100; at N=499 pooled it is 0.934, 0.297
  and 0.135. The required N for a 2-point drop is 390 / 1,567 / 4,315 tasks at 0 / 3 /
  10% churn (reviewer's calculation). A serving change cannot wait for that, so task
  accuracy is secondary.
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
  churn; it never overrides the numerics guard. The full 499-task suite runs once as the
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
- **Cost:** session A = 30-min boot + one c=10 suite pass on the ~70% subset with
  10,000 output tokens/task (48.4) + numerics run 1 (greedy 5.63 + logprob 2.57 =
  8.20) + 50-task churn subset (13.74) + restart (10) + numerics run 2 (8.20) + churn
  subset 2 (13.74) + agentic c=1 (16.1) + c=10 (10.9) = **159.3 min, $78.0 at
  $29.39/h** ($45.1–55.8 at $17–21/h). The suite once is optional context if credit is
  short; the guard is the 100-prompt numerics set + 50-task churn subset. Without the
  suite, session A is 110.9 min, $54.3 at $29.39/h.

### (b) Sharded-Markov serving A/B: dropped, kernel measured

- **Decision:** keep `SUPERINFER_DSPARK_SHARDED_MARKOV=1` on by default, or close it.
  The serving A/B cannot answer it on this hardware, so the decision is **drop the
  4×H200 A/B**; the kernel result is retained as evidence for a later SM100 run.
- **Today's 1×H200 re-time** (rows 1, fixed kernel, `time_markov_shard.py`; evidence
  `~/superinfer-logs/markov-retime-20261109-064845`): stock 177.07 µs/loop,
  `shard-cublas` 54.93 µs/loop (5 positions, tp 4 slice, cold L2, 10 blocks × 20
  replays). Saving +122.07 µs [121.79, 122.36] minus the 19.5 µs exchange MODEL term =
  **+102.57 µs/step [102.29, 102.86]**; rows-1 full per-call cost 74.43 µs. Correctness
  on the node: `MARKOV-SHARD PASS: 240 loops, tp 4, gemv cublas` (temperatures
  0/0.7/1.0/mixed, forced ties) and `MUTANT: FAIL as required`. Against the session
  rule (saving ≥ 90 µs at rows 1) this reads **INCLUDE**.
- **PR #525** (`si-markov/step2-h200-timing`, open, cklxx) applies the other gate: the
  **full per-call cost must be ≤ 90 µs at rows 1 AND 8**. Rows 1 = 74.18 µs; rows 8 =
  71.33 µs kernel + 19.50 µs exchange = **90.83 µs, over by 0.83 µs → DROP**. The
  exchange is a MODEL term (3.6–5.6 µs), so rows 8 spans 89.33–99.33 µs; the central
  reading is over the bar, and the margin is recorded explicitly. The two readings gate
  different things — saving at rows 1 versus absolute cost at rows 1 and 8 — and they
  agree that the lever is within noise of the bar, not that it is shippable.
- **Why the serving A/B is a null on 4×H200.** The serving sharded chain is
  Blackwell-only: `vllm/v1/worker/gpu/spec_decode/dspark/sharded_markov.py:151-152`
  rejects a capability below (10, 0) with "a GPU older than SM100";
  `make_sharded_sampler()` logs "Sharded DSpark Markov sampling is off" and returns
  None; and the installability check in `speculator.py:168` is only
  `tp_group.world_size > 1`, which does not consult capability. So
  `SUPERINFER_DSPARK_SHARDED_MARKOV=1` on 4×H200 (SM90) neither raises nor installs the
  shard: both arms run the fused sampler. The A/B would compare fused to fused — a
  **null experiment**, not a NO-DIFFERENCE result about the sharded chain.
- **What would make it runnable:** a 4×B200/B300 (SM100) rental, or a Hopper port of the
  serving chain. The Triton `markov_shard.py` kernel measured above is not wired into
  vLLM, so the kernel number alone does not make the serving path runnable.
- **Follow-up bug:** the force-on path (`flags.py` plus `speculator.py`) checks group
  size only; on an unsupported capability the flag is silently ignored rather than
  raising or logging the veto. File it separately; it is not fixed in this plan.
- **Denominators, for an SM100 rerun.** 90 µs/step is **1.10%** of the 8,196 µs step;
  98.64 µs is 1.20%; 164.1 µs is 2.00%. The end-to-end expectation after TTFT dilution
  is about **1.0–1.13%** (1K-c1 TTFT 0.293 s of 5.25 s, dilution 0.944; 10K-c1 0.604 s
  of 9.40 s, dilution 0.936).
- **Rerun recipe (SM100 or a Hopper port), retained not scheduled:** one rental,
  alternating server restarts 0/1/0/1/0/1 (≥3 per arm), analysed by block, because
  boot-to-boot drift is ±5% on the 1K-c1 cell inside one boot and swamps a ~1.1%
  effect. One node, weights downloaded once (hash-checked) and never re-downloaded;
  restarts only, which also reset the prefix cache (also send `/reset_prefix_cache` if
  exposed); 10 warmup requests per block, discarded; weight hash recorded. Metric:
  per-request **TPOT excluding TTFT** (`(wall − ttft)/(completion_tokens − 1)`), paired
  by request, block-adjusted; real-text 1K and 10K cells, `ignore_eos=true`, fixed
  output length, same seeds. Gate: paired 95% CI **lower bound of the relative TPOT
  improvement ≥ 0.5%**. Accuracy is replaced by greedy output identity from the timing
  blocks plus an unchanged acceptance length (the shard's drafts are bitwise identical
  to stock), which avoids accuracy-suite arms. N: pilot 50 requests/arm on both shapes,
  compute the paired-difference CV, then `n/arm = ((1.96+0.84) × CV_d / 0.006)^2`:

| `CV_d` | 1% | 2% | 3% | 5% | 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| requests/arm | 22 | 88 | 197 | 546 | 2,181 |

  A base 3 blocks/arm × 50 = 150 requests/arm covers `CV_d ≤ 2.6%`; add block pairs
  (one restart per arm, ~44.4 min/pair) if the pilot is wider. Cost for an SM100 base
  session (6 blocks): first boot 30 + 5 restarts ×10 = 80; timing
  6 × (1K 50×5.25 s + 10K 50×9.40 s) = 73.2; logprob guard 2×2.6 = 5.2; warmup 7.0;
  total **165.4 min, $81.0 at $29.39/h**. At `CV_d=3%` (4 blocks/arm) ~212.1 min,
  $103.9; at `CV_d=5%` (11 blocks/arm) ~539.3 min, $264.2. None of this is in the
  current SXM total.

### (c) Agentic replay

- **Decision:** the agentic speed input to the scorecard at c=1 and c=10, and whether
  the prefix reuse is real.
- **Gate (each arm):** the replay's exit code, `--max-error-rate 0.01` (exit 3 above
  it) and `endpoint_error_rate ≤ 0.01` in `summary.json`; `client_invalid_rate = 0`; 0
  shape misses and 0 missing usage.
- **Both arms run**, closed-loop, at `--replay-concurrency 1,10`, against the same
  server. The old "c=8 wall ≤ 0.7 × c=1, else use c=1" selection rule is retired: the
  scorecard reports time and cost at both levels because AA's concurrency is unknown.
- The replay runs **closed-loop**: later turns reuse the prefixes the server actually
  saw, so the cache-hit fraction is realized, not a lower bound; compare it with the
  trace's 88.2% when the server reports cached tokens. `--deadline-min 45` bounds each
  arm.
- **Content:** real text (the recorded SWE-smith prefixes), so the DSpark acceptance is
  the served one. The closed loop appends the server's own replies; only turn 1 has a
  frozen prefix, which is why only turn 1 is hash-verified.
- **Cost:** 27.0 min for both (MODEL, perfect reuse) = **$13.2 at $29.39/h**
  ($7.7–9.5 at $17–21/h), marginal on A's boot; add a 30-min boot if separate. The
  no-reuse bound is 119.5 min for both.
- **If credit is short:** the c=10 arm is the cheaper one (10.9 min), but dropping an
  arm leaves the scorecard without one of its two c-levels; report that, not a single
  level as if it were the plan.

### (d) AA sweep cells

- **Decision:** the 1k/10k/100k speed inputs to the scorecard at c=1 and c=10.
- **Gate:** the driver's exit code (nonzero on a FAIL/NOT-AA cell, timeout, budget stop,
  stale dir or self-destruct failure); every runnable cell's input P50 within
  `max(50 tokens, 10%)`, exact output length, one run per cell (64 requests per
  concurrency level, 128 total), and zero failed requests. There is **no
  answer-minimum gate** in the current methodology. Vision is NOT-AA with a reason.
- **Content:** the real-text `aa-prompts-*.jsonl.gz` sets at fixed AA shapes; the cells
  are no longer a random-token lower bound. The other timing arm is the agentic replay
  at c=1 and c=10; the Markov A/B is SM100-only.
- **Cost:** **26–29 min MODEL** (17 min of token work at the measured rates + 7.6 boot
    - ~2 min of cell overhead), $12.7–14.2 at $29.39/h ($7.4–10.2 at $17–21/h) on session
  A's already-up server. Add the boot back only if A's server is not reused.
- **If credit is short:** do not drop cells; drop the c=10 level of the sweep and label
  the scorecard's 1k/10k/100k inputs as c=1 only.

## 4. GPU execution plan: `scripts/aa-session-sxm.sh`

One command runs this plan's A + B on one 4×H200 SXM node. It is CPU-only until `--yes`;
`--dry-run` prints every vastai command, the cost estimate, the offer filter and the
generated remote script, and makes no vastai call. The offer must be **4× H200 SXM,
SM90, driver ≥ 580, not CN, disk ≥ `--disk`** (default 700 GB; the weights are 475 GiB),
its machine_id must not be in the retry exclusion list, and **`max_min × dph ≤
--max-usd`** (default $210). The credit check is `credit ≥ dph × --max-min` — the gate
uses the hard cap, not the expected spend.

The launcher also enforces host quality and lost-response safety: `create --raw`'s
`instance_api_key` is redacted before anything is written; the instance state is polled
while waiting for ssh, and `exited`/`stopped` or `intended_status != running` is a
**bad host** (exit 6, logs saved, machine_id written to `$OUT_ROOT/bad-hosts.txt` so a
retry's offer filter excludes it); the ssh endpoint prefers `public_ipaddr` +
`ports["22/tcp"][0].HostPort` from `show instance` over `ssh-url` (which can return the
proxy even with `--direct`); ssh-ready is bounded to ~5 minutes after `running`; and an
on-box deadman is started at first contact, so a killed local launcher still stops
compute at the hard deadline with the instance-scoped key.

| Step | What runs | Minutes | $ at 29.39/h | Basis | PASS | FAIL |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 0 | Offer, cost-cap and credit checks, create, ssh (state polled; bad-host exit 6), deadman started with the instance id | ~3 | 1.5 | ASSUMPTION; billed only after create | 4× H200 SXM; driver ≥ 580; SM90; not CN; disk ≥ 700; `max_min × dph ≤ --max-usd` (search quote, then the rented instance's actual `dph_total` re-checked; over-cap destroys and exits); credit covers the cap; state stays running; ssh within ~5 min | stop before create; `exited`/`stopped`/non-running state or refused ssh → bad host, exit 6 |
| 1 | Base packages, `runtime_venv.sh`, `node_check.sh --overlay`, pandas resolved from the runtime lock's constraints without changing the freeze, hash-locked `numpy==2.2.6` + `pytest` grader venv, pinned `vastai==1.11.0` CLI, weights download + sha256 check | 30 | 14.7 | MODEL (30-min boot ASSUMPTION; the 2026-11-08 sweep reached its first cell ~35 min after start) | `RUNTIME-VENV PASS`; `ALIGN-NODE PASS`; `FREEZE-DIFF: changed=0`; `GRADER: PASS numpy=2.2.6 pytest=`; `VASTAI-CLI: PASS pin=1.11.0`; `DEADMAN: ARMED` (id/key resolved before any measurement); `WEIGHTS-HASH: PASS` with `bad=0` | non-zero step, no `ALIGN-NODE PASS`, a changed pre-existing package, a missing grader import, `DEADMAN: SKIP` (a killed launcher could not stop billing), or any hash mismatch |
| 2 | Serve check, production recipe from `plan.json` (standard rejection), then startup probes | 7.6 | 3.7 | MEASURED, run 43 launch → ready | `/health` 200; the server process env has every required `SUPERINFER_*` flag = 1 and the superinfer shim on `PYTHONPATH`; `FLAG-PROBE: PASS`; `CACHE-PROBE: PASS` (two turns sharing a prefix return `usage.prompt_tokens_details.cached_tokens > 0`, which fails if the serve argv lacks `--enable-prompt-tokens-details`) | the process exits, no health before the timeout (bounded at 25 min), any required flag resolves off, or the cache field is missing/zero |
| 3 | AA sweep, 6 cells (1k/10k/100k × c=1,10) × 1 run (**128 requests**: 32×1k, 16×10k, 16×100k per level = 64; outputs 1,000/1,500/2,000); the driver's own preflight (overlay `ALIGN-NODE PASS`, pandas, gzipped prompt sets, serving block, sampling 0.6/1.0, pinned `--additional-config`); the launcher's plan copy drops the optional extras (real160-p95, gsm8k-c1; `real-al` no longer exists) | 26–29 | 12.7–14.2 | MODEL: 17 min of token work (3.35 prefill + 13.7 decode at 159.6 tok/s c=1 and the measured c-scaling) + 7.6 boot + ~2 cell overhead; the driver's own stop is `budget_min=165`, and it kills the server process group on timeout; its exit code is the gate | exit 0; `SWEEP-RUN: PASS` and at least one `AA-CELL` as secondary evidence; every cell `requests == num_prompts` and no FAIL; vision `NOT-AA` with a reason; input P50 within `max(50, 10%)` and output exact | any nonzero exit (FAIL/NOT-AA cell, timeout, budget stop, stale dir, self-destruct); or no `SWEEP-RUN: PASS` / `AA-CELL` (secondary); a cell whose requests differ (review gate) |
| 4 | Restart serve + agentic replay at **c=1 and c=10**, **closed-loop** (`replay_max_tokens`, `ignore_eos`), `--deadline-min 45` per arm, price profile `deepseek-v4.1-flash-1017` (cost NOT-AA; pricing assumes the 1017 release, unverified) | 34.6 | 16.9 | MODEL (7.6 serve + 16.1 c=1 + 10.9 c=10) | exit 0 per arm (3 = FAILED, 1 = ABORTED); `endpoint_error_rate ≤ 0.01`, `client_invalid_rate = 0`; `AA-SHAPED` lines; 0 shape misses / missing usage; turn 1 prompt tokens match the pinned hash; the cache fraction from usage is reported or `NOT-AA` with a reason | any nonzero exit in either arm, endpoint error rate > 1%, or a client-invalid session |
| 5 | Task suite, **aa profile at c=10 only**, on the **committed ~70% seeded stratified subset** (`--task-subset` default; `--full-suite` opts out); temperature 0.6 / top_p 1 / reasoning max / max_tokens 65,536; price profile 1017, unverified; `--grader-python` (numpy 2.2.6 venv); `--deadline-min` = remaining budget − 10 min | 48.4 at the plan model (69.1 × 0.70); bounded by the window | 23.7 at the plan model | MODEL: full c=10 69.14 from the measured 10K-c8 aggregate ratio (2.04× decode) and the 100K/10K prefill ratios, ×0.70 for the subset; see the measured-rate table below | a `SUITE:` line for every workload at **c=10**; `accuracy_all` and the token ratio reported; no `NOT-RUN`; **no `INVALID` row**; endpoint error rate ≤ 1% | non-zero step (exit 3 above `--max-error-rate`, exit 4 `TRUNCATED-BY-DEADLINE`), a `NOT-RUN`/`INVALID` row, or a missing workload line (the launcher's SUITE-GATE fails) |
| 6 | Stop, pull evidence, destroy | ~5 | 2.4 | ASSUMPTION | evidence sha256 OK; `CLEANUP: DESTROYED`; exit 0 | missing evidence exits nonzero; `CLEANUP: LEAKED` exits 5 |
| 7 | Local `aa_scorecard.py score` on the pulled evidence (time/cost per Index task) | 0 (local) | 0 | after destroy; a failure costs no GPU time | `SCORECARD: PASS` (exit 0), `scorecard.md`/`scorecard.json` in evidence | missing tool, `SCORECARD: NO-DATA` (exit 3) or any other nonzero exit → session exits nonzero, instance already destroyed |
| | **Total (plan model, ~827 tok/s implied)** | **154.6–157.6** | **75.7–77.2** | MODEL | | |

The 154.6–157.6-min total is the **plan-model** figure: its 48.4-min suite assumes the
same ~827 tok/s implied by the old 69.1-min full-pass estimate, not one of the measured
rates. The measured-rate budget below re-derives every token-driven row from the §1/§2
formula at each column's per-request decode rate (c=1); the c=10 work uses the measured
2.04× decode scaling. The suite and replay rows use the session's actual work:

- Suite (340 tasks, the committed subset): 340 × 10,000 output tokens = 3.40M output;
  prefill 3.436M × 340/499 = 2.342M input / 17,820 tok/s = 2.19 min; c=10 aggregate
  decode = 2.04 × the column rate.
- Replay (both arms): 283,500 output tokens and 8,159,073 new prefill tokens per arm;
  c=1 at the column rate, c=10 at 2.04×; prefill 8.159M / 17,820 = 7.63 min per arm;
  862 × 0.05 s host overhead = 0.72 min; 7.6 min serve2 boot once.

| Step | At 159.6 tok/s | At 315 tok/s | At 606.4 tok/s |
| --- | ---: | ---: | ---: |
| 0 offer/create/ssh | 3.0 | 3.0 | 3.0 |
| 1 setup + venvs + weights | 30.0 | 30.0 | 30.0 |
| 2 serve check | 7.6 | 7.6 | 7.6 |
| 3 sweep, 6 headline cells | 26.6 | 19.9 | 16.6 |
| 4 serve2 + replay c=1 + c=10 | 67.7 | 45.9 | 35.2 |
| 5 suite, c=10 on the 70% subset (3.40M output + 2.19 prefill) | 176.2 | 90.4 | 48.0 |
| 6 teardown | 5.0 | 5.0 | 5.0 |
| **Total** | **316.1** | **201.8** | **145.4** |
| **$ at $29.39/h** | **154.8** | **98.9** | **71.2** |
| **$ at $21.00/h (runcrate 4×H200 SXM)** | **110.6** | **70.6** | **50.9** |
| Suite window (420 − earlier − 10) | 275.0 (fits, 98.8 slack) | 303.6 (fits, 213.2 slack) | 317.6 (fits, 269.6 slack) |

The **cap** is `--max-min 420` = **$205.7** at $29.39/h ($147.0 at $21/h); all three
rate totals are under it, and the funding gate still needs credit ≥ $205.7, so the
top-up is ≥ **$200.2** from $5.53. With the subset the c=10 pass fits the default cap
at all three measured rates; the deadline bites only below about 110 tok/s (solving
`2.19 + 3.40M/(2.04·r·60) = 369.4 − step3(r) − step4(r)`). Setup and preflight failures
abort; **measurement steps (sweep, both replay arms, suite) record their own exit code
and the session continues**, so one failed measurement does not discard the others'
evidence; the final exit is nonzero if any measurement failed. The launcher measures
sweep(c=1,10) + replay(c=1,10) + suite(c=10); it does not run the §3a numerics guard,
the 50-task churn subset or a full-suite pass. Those follow-ups account for **53.9 min**
(numerics guard 16.4, churn subset 27.4, A/A restart 10.0, rounding) **not run by the
launcher**.

**A/A noise: the −2 pt accuracy gate may fail without a real change.** At temperature
0.6 and one repeat, with `d` discordant tasks out of `n`, the paired difference
Δaccuracy has `SE = sqrt(d)/n`; the one-sided 95% bound clears −2.0 pts only if
`d ≤ (0.02·n/1.645)²`. The session's `n` is the committed 340-task subset, so the
threshold is **17 discordant tasks (5.0% of 340)**, not the 36.9 (7.4%) implied by the
full 499-task suite. Plausible same-config resampling on these tasks can exceed that,
which would make a real A/A comparison look WORSE. The plan's first paid session is
therefore a **baseline**, not a comparison: its write-up must report the observed flip
rate (same-config discordance) if a second session exists, or state that no A/A floor
was measured. A candidate-vs-baseline verdict needs either a second same-config session
(A/A; adds one session: ~145/202/316 min at 606.4/315/159.6 tok/s, $71/99/155 at
$29.39/h or $51/71/111 at $21/h) or a gate calibrated to the measured flip rate (no
extra session). The scorecard's compare command exits 4 for a WORSE or NOT-COMPARABLE
result and 0 only when every concurrency is BETTER.

**NOT-RUN gate: the §3a token-level numerics guard.** The guard is not built yet, so
this session's only accuracy evidence is the suite's `accuracy_all` (plus the replay's
failure rate). The guard is not silently omitted: it is a separate run (~16.4 min) in
the A + B budget, and a session without it must not be reported as having passed the
token-level accuracy gate.

**Primary scorecard (time and cost per Index task).** The session's primary output is
`aa_scorecard.py score`, run locally on the pulled evidence **after** the instance is
destroyed, so a scorecard failure costs no GPU time:

```bash
python3 tools/benchsuite/aa_scorecard.py score \
    --run-dir "$OUT/evidence" --sweep-dir "$OUT/evidence/sweep" \
    --replay-dir "$OUT/evidence" --suite "$OUT/evidence/suite/tasks.jsonl" \
    --manifest "$OUT/evidence/run-metadata.json" \
    --node-usd-per-hour "$OFFER_DPH" --out "$OUT/evidence/scorecard"
```

`scorecard.json` and `scorecard.md` stay in evidence. The scorecard reads the
machine-readable inputs, never the human-readable lines: the sweep's per-cell JSON
(`sweep/cells/aa-<wl>-c<c>.json`, per-request output tokens, duration including TTFT,
ok/error kind, cell wall clock), both replay arms' `sessions.jsonl`/`summary.json`
(answer tokens, answering time, ok/endpoint failure, cached/uncached input), the
suite's `tasks.jsonl` (correct, status, completion/reasoning/prompt/cached tokens,
spans) and `run-metadata.json`. The suite is also passed `--model-revision <pinned>`,
`--plan-hash <sha256 of the executed plan copy>` (the same value the sweep manifest and
`run-metadata.json` record) and, by default, the committed seeded `--task-subset` file
(`--full-suite` opts out), so every session runs the same task set. Because the suite
runs at c=10 only, the scorecard uses its token ratio for the API-price metric at both
concurrencies; that formula is AA's published per-eval cost × r and does not depend on
suite rows at c=1. A run with no suite token data at all is still NO-DATA.

The launcher also records, in evidence:

- `run-metadata.json` (scorecard manifest schema): the actual rented $/h
  (`node_usd_per_hour`, the same value exported to the sweep as
  `SUPERINFER_PRICE_PER_HOUR`), model id and revision, `plan.sha256`, `plan_hash`,
  serving-block sha256, reference profile and suite hash, the sampling profile
  (`plan.json` `sampling`, the suite's `aa` profile, the replay's temperature 0), the
  executed sweep cells, both replay concurrencies, start/end and the status rc.
- `gpu-util.csv`: a 1 s `nvidia-smi` utilisation/power sample for the whole measurement
  window. **Diagnostic only**, never a headline, and labelled as such in the metadata.
Both are evidence, not gates (except the metadata write, which is reported).

The scorecard's exit code is the gate: 0 (every primary metric MEASURED at c=1 and
c=10) prints `SCORECARD: PASS`; 3 (a primary input is missing) prints
`SCORECARD: NO-DATA`; anything else prints `SCORECARD: FAIL`. NO-DATA, FAIL and a
missing scorecard tool all exit the session nonzero *after* the destroy; the evidence
and any partial output remain in `$OUT`. A NOT-COMPARABLE diagnostic inside a
successful scorecard is reported in `scorecard.md` and does not change the exit code.

**Suite profile.** The step is wired to superinfer-45's contract:
`run_suite.py --suite … --root … --url … --model … --out … --profile aa --concurrency
10 --price-profile deepseek-v4.1-flash-1017 --grader-python <numpy 2.2.6 venv>
--deadline-min <window>`. The `aa` profile sends temperature 0.6, top_p 1, reasoning
effort max and max_tokens 65,536; the default profile keeps the legacy temperature 0 and
unpriced behaviour. The profile, `--max-error-rate`, `--deadline-min` and
`--grader-python` are on this branch (aa/metrics merged at `81364d08f`); the launcher
passes `--max-error-rate 0.01` to the suite and the replay and writes `max_error_rate` in
the sweep plan copy. The c=10 minutes are MODEL from the 2026-11-08 sweep's measured 10K
scaling (2.04× aggregate); the measured c=8 point is used as the c=10 proxy because
throughput is flat from c=4 through c=8 and the c=16 cells are noisy.

**Budget protection and what the deadline truncates.** The speed inputs are protected:
the headline sweep cells (c=1,10) and both replay arms run before the suite, inside the
budget with margin, and the suite is the only step that can be cut (the table above has
one row per step at the three measured rates). The c=4/8/16 sweep cells are diagnostics;
the launcher keeps them only when the remaining budget covers them after reserving the
replay at **2× `--replay-deadline-min` (90 min by default; both arms can each consume
their 45-min deadline)**, a **120-min suite minimum** and a 10-min teardown. Otherwise it
removes them from the executed plan copy and prints
`SWEEP-PLAN: diagnostic_cells=dropped reason=...`.

Every session runs the same committed seeded subset
(`tools/benchsuite/data/task-subset-aa-session.json`, ~70% of each workload, sized to
fit at 159.6 tok/s); `--full-suite` opts out and makes the session non-pairing with
subset runs. A missing default subset fails the pack preflight before renting rather
than silently running the full suite, and the same subset is what keeps paired
comparison valid when the deadline trims the pass. With it the c=10 pass fits the
default cap at all three measured rates; the deadline bites only below about 130 tok/s,
and a truncation is still a measurement failure for the session.

The suite's task counts are the `benchsuite/integration` @ `f0fbde59b` snapshot (499
tasks). If superinfer-45 or superinfer-95 add or change workloads, their task counts and
token totals are **TODO** until the integration branch publishes them; the minutes above
are priced from the 499-task, 10k-output row.

Other sensitivities (MODEL):

- Suite measures 2,000 output tokens/task at c=10 on the 70% subset: 24.9 min, $12.2.
- Boot is 90 min (slow weights): add 60 min to the session; the same if the download is
  slow inside the 30-min boot assumption.
- The sweep runs to its 165-min driver budget: the box timeout (415 min) ends the
  session first; evidence is still pulled, the deadman still stops compute, and the
  session is at most ~420 min / $205.7.

**Gate enforcement map.** Every PASS/FAIL row above is enforced by one of these
mechanical checks; anything not listed here is a review gate and must be read from the
pulled evidence.

| Gate | Enforced by |
| --- | --- |
| cost cap | offer filter: `max_min × dph ≤ --max-usd`, refuse before create |
| credit | local check `credit ≥ dph × --max-min` before create |
| pack identity | `--pack` without `overlay.list`, unresolvable rev, or a rev != full HEAD fails before renting |
| pack preflight | unpack the two tarballs; required files, trace/histories/selection/encoder/tokenizer sha256 against the manifest, encoder import, and the default committed task subset (unless `--full-suite` or an explicit `--task-subset`) — no rental on failure |
| runtime venv | remote `grep '^RUNTIME-VENV PASS'`, exit 1 |
| overlay | remote `grep '^ALIGN-NODE PASS'`, exit 1 |
| environment isolation | `FREEZE-DIFF: changed=0` and `GRADER: PASS numpy=2.2.6` greps, exit 1 |
| weights | remote `grep '^WEIGHTS-HASH: PASS'` with `bad=0`, exit 1 |
| serve | `start_serving` health/exit, `start_or_die` exits its rc (setup failure aborts) |
| serving flags | `FLAG-PROBE: PASS`: every required `SUPERINFER_*` flag = 1 in the server's `/proc/<pid>/environ`, the shim on its `PYTHONPATH`, `superinfer` importable, each `flag()` true — exit 1 before measurement |
| bad host | instance state `exited`/`stopped` or `intended_status != running` → logs saved, machine_id excluded, exit 6 |
| lost-response create | label lookup in cleanup whenever create was attempted; single destroy; `CLEANUP: NO-INSTANCE` only if no label instance exists |
| suite error rate | measurement step exit code (3 above `--max-error-rate`, 4 `TRUNCATED-BY-DEADLINE`); recorded, session continues |
| suite NOT-RUN / INVALID / per-workload line at c=10 | remote `NOT-RUN` grep and the `SUITE-GATE` python (real-format regex `^SUITE: workload=(\S+) .*\bconcurrency=(\d+)\b`, expected concurrency `("10",)`, `status=INVALID`), gate failure |
| sweep failure | measurement step exit code (nonzero on FAIL/NOT-AA/timeout/budget/stale/self-destruct) |
| sweep evidence shape | `SWEEP-RUN: PASS` and `AA-CELL` greps, gate failure |
| replay exit (each arm) | measurement step exit code per arm (3 above `--max-error-rate`); one arm failing does not skip the other |
| replay verdict (each arm) | prefix grep for `AA-SHAPED`, gate failure; `summary.json` endpoint_error_rate ≤ 0.01 and client_invalid_rate = 0, gate failure |
| primary scorecard | local `aa_scorecard.py score` after destroy: exit 0 → `SCORECARD: PASS`; exit 3 → `SCORECARD: NO-DATA`; anything else → `SCORECARD: FAIL`; missing tool or a non-PASS outcome fails the session (exit 1), with no instance left |
| run metadata | `run-metadata.json` written from the plan + rented $/h + the pinned vastai CLI version; reported if the write fails |
| GPU utilisation | `gpu-util.csv` sampled every second; diagnostic only, never a gate |
| unreachable host | 5 consecutive ssh poll failures → status `unreachable`, pull, destroy |
| evidence integrity | missing evidence with any status exits nonzero; sha256 comparison, exit nonzero |
| teardown | single destroy; `CLEANUP: LEAKED` exits 5; on-box deadman stops compute at the hard deadline if the launcher dies |

Review gates (not machine-enforced): the suite's `accuracy_all` level (there is no
per-workload accuracy floor), the sweep's per-cell `requests == num_prompts` and input
P50 shape (the driver's exit code covers FAIL/NOT-AA cells; the counts are read from
the AA-CELL lines), the replay's shape-miss/missing-usage counts, and the §3a numerics
guard (NOT-RUN).

**Stop and cleanup rules.**

- Steps run in order (setup → serve check → sweep → serve + replay c=1/c=10 → suite →
  teardown → local scorecard). Setup and preflight failures abort. Measurement steps
  (sweep, each replay arm, suite) record their rc and the session continues; the final
  exit is nonzero if any failed, and evidence is always tarred and pulled;
  `/data/STATUS` carries the final rc. The instance is destroyed before the local
  scorecard runs.
- The sweep starts and stops its own servers on port 8000, so the launcher's server is
  stopped before it and restarted for the replay; the suite reuses the replay's server.
  A port that does not free aborts the next serve instead of measuring the wrong
  process. **Teardown ownership:** the launcher owns `destroy`; the sweep's
  instance-scoped `self_destruct` is switched off in a generated plan copy
  (`sweep-plan.json`), so the sweep can never stop the instance before the replay.
- Cleanup is idempotent and single-destroy. A local watchdog destroys at `--max-min`;
  `EXIT`/`INT`/`TERM` destroy once and then check `vastai show instances`; a signal
  during cleanup cannot destroy twice. Once `create` was attempted, cleanup always
  looks the instance up by `--run-id` label, so a lost response or Ctrl-C during create
  still destroys it; the create-error path's own destroy is not repeated.
- The box bounds the run with `timeout --max-min − 5`. An **on-box deadman**, uploaded
  and started at first ssh contact before any payload, sleeps to the same hard deadline
  and stops the instance with the **instance-scoped** `CONTAINER_API_KEY` from
  `/proc/1/environ` (id from `CONTAINER_ID` or `/root/.vast_containerlabel`), so a
  killed launcher (kill -9, laptop sleep) still ends GPU billing. `uv tool install
  vastai==1.11.0` runs during setup so the stop does not depend on PyPI at deadline
  time; the remote's own stop after the pull or a 5-minute grace remains the second
  backstop. `vastai stop` exits 0 even when the API answers `success:false`, so the
  stop is confirmed only by the CLI's `stopping instance <id>.` line; a rejected stop
  is retried once and then reported FAIL, never PASS.
- The remote writes `/data/run-remote.pid` at start; the poll treats it as alive only
  while that pid exists and its `/proc/<pid>/cmdline` is the remote script (a `pgrep`
  from the polling ssh matches itself). A dead remote is reported promptly as
  `died without STATUS`. A host that stops answering for 5 consecutive ssh polls is
  reported as `unreachable`: the launcher pulls what it can and destroys.
- The final lines are `CLEANUP: DESTROYED` (exit 0) or `CLEANUP: LEAKED` (exit 5).
  Missing evidence exits nonzero even when `/data/STATUS` is 0.
- Residual risk: if the local host dies **and** the box cannot reach Vast or loses its
  instance key, storage keeps billing until someone destroys the instance by hand.

The rehearsal is mandatory and runs on CPU: `scripts/test_aa_session.py` drives the local
side with fake `vastai`/`ssh`/`scp` (success; measurement failure continuing; SIGINT
during create, ssh wait and upload; kill -9 with the deadman started; watchdog expiry;
re-entrant cleanup with one destroy; evidence missing; ssh unreachable; bad host and
machine exclusion; key redaction; failed destroy → `LEAKED`, exit 5) and
`scripts/test_serve_config.py` proves the launcher's server config equals the sweep's
`resolve_serving` output. `scripts/test_aa_session_rehearsal.py` runs the generated
remote script in a GPU-less `ubuntu:24.04` container with fake `vllm`,
`nvidia-smi` shims and real-formatter output fixtures (ordering, continue-on-failure,
flag probe, suite deadline/no-budget, `INVALID`/`NOT-RUN`, `STATUS` codes 0/1/143/127,
deadman self-stop with and without ssh env, evidence collection).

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
  are from that review; external numbers are labelled "as reported by AA, secondary
  source, not independently verified."
- The accuracy power numbers for a **3-point drop** (0.015–0.048 at N=100; 0.997 at
  N=499 zero-churn; 0.562 at 3% churn and 0.256 at 10% churn; required N 390 / 1,567 / 4,315) are from the reviewer's
  calculation, 2026-11-09, re-run at the integration's 499 tasks. Together with the A/A
  flip noise above, they are why a single task-accuracy delta is not a decision on its
  own: the scorecard gates comparisons on accuracy, error rate and the token profile,
  and the first session is a baseline whose flip rate must be measured before a
  candidate-vs-baseline verdict is trusted.

## 6. What would change this plan

- Session A measures the actual output tokens. If the p50 is near 2,000 rather than
  10,000, the SXM total drops to ~$87 at $29.39/h; if it is above 10,000, re-budget
  before buying B.
- A Hopper port of the serving chain or an SM100 (B200/B300) rental reopens §3b: the
  kernel is measured at +102.57 µs/step rows 1 and 90.83 µs rows 8, and the rerun recipe
  (pilot `CV_d` sizing, 165.4-min base) is retained there.
- `repo-qa` has landed (superinfer-95): 90 context tasks across 1K/10K/100K plus the
  90-row closed-book control are already in the suite counts and the accuracy denominator.
- The c=10 suite pass is MODEL from the measured 10K-c8 scaling; a measured c=10
  output speed replaces the 2.04× ratio and re-prices the suite step.
- A cheaper $17–21/h offer would cut every dollar figure by ~30–40%; the plan keeps
  both columns rather than hiding the primary rate.

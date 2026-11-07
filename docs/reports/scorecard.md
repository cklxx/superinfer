# Scorecard spec: what we could publish today, and what is missing, 2026-11-07

`SCORECARD: 13 of 32 cells filled from runs 52 / 56 / 57 / 58. Every filled cell except gsm8k (c8)
is at concurrency 1, so the cost column is not a serving cost. Every latency cell is short prompts
(real160: mean ISL 205 tokens, max 1311) or the agent session; the 10K row is empty and the 100K row
holds only the pooled long-context gate.`

An Artificial-Analysis-style scorecard for DeepSeek-V4.1-Flash on 4×H200 SXM, and an honest audit
of which cells our runs can fill. No device time was used. Every number is labelled MEASURED (run
and source) or MODEL; empty cells are marked `—` and §3 says what each would cost to fill.

## 1. The scorecard

Rows are prompt-length regimes. Columns are the five families the plan asked for. All cells are
batch 1 / concurrency 1 unless stated, because that is the only point we have ever measured.

| Regime | TTFT p50 | TTFT p95 | tok/s per user p50 | AL | τ | gsm8k | long-context | $/1M output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **≤ 1K prompts** | **30.2 ms** | — | **453.7**¹ | **3.065** | 0.413 (derived) | **0.984** | n/a | $10.65 (MODEL) |
| **10K prompts** | — | — | — | — | — | — | — | — |
| **100K prompts** | — | — | — | — | — | — | **0.9974** | — |
| **Multi-turn agent session** | **378.9 ms** | **1498.3 ms** | **642.6** | *3.512 synth* | *0.502 synth* | — | — | $7.52 (MODEL) |

Bold = MEASURED. Italic = measured but under the synthetic sampler, which forces acceptance and so
cannot be read as a real AL. Plain = derived from bold cells (τ) or MODEL ($/1M).

¹ `vllm bench serve` `output_throughput` at c1 (total output tokens / duration), which is a mean
per-user rate including TTFT, not a p50. The agent-session cell is agentx's per-user p50. The column
holds two different statistics until the real160 arm is re-read per request.

Sources, cell by cell:

| Cell | Value | Source |
| --- | --- | --- |
| ≤1K gsm8k | 0.984 (250 questions, c8) | run 56, MEASURED |
| ≤1K TTFT p50 | 30.2 ms | run 58 rk5, `vllm bench serve` real160 ×80, c1, T 0.7 |
| ≤1K TTFT p95 | — | run 58 rk5 recorded p50 / p90 / p99 only (`metric_percentiles='50,90,99'`, `save_detailed=False`): p90 224.5 ms, p99 998.1 ms, MEASURED |
| ≤1K tok/s per user | 453.7 | run 58 rk5 `output_throughput`, MEASURED (end-to-end, includes TTFT; mean, not p50 — note ¹) |
| ≤1K AL | 3.065 | run 58 rk5 spec counters, MEASURED |
| ≤1K τ | 0.413 = (3.065−1)/5 | derived from the AL above |
| 100K long-context | 0.9974 (n 384) | run 56, MEASURED — **pooled**, see §2 |
| ≤1K $/1M | $10.65 | MODEL: $17.40/h ÷ (453.7 tok/s × 3600) |
| Agent session TTFT p50 / p95 | 378.9 / 1498.3 ms | run 58 sb, `sb/profile_export_aiperf.json` `time_to_first_token`, MEASURED (first *output* token: 1323.1 / 4084.0 ms) |
| Agent session tok/s p50 | 642.6 | run 58 sb, agentx 1.0.12 cc-traces, c1, 900 s |
| Agent session AL / τ | 3.512 / 0.502 | run 58 sb — **synthetic sampler**, forced acceptance |
| Agent session $/1M | $7.52 | MODEL: $17.40/h ÷ (642.6 tok/s × 3600) |

Alternative fills on other nodes, kept to show the node spread. Run 56's are the ≤ 1K (real160)
regime, run 52's is the synthetic gate and run 57's is the agent session:

| Source | TTFT p50 / p95 | tok/s | AL | τ | $/1M (MODEL) |
| --- | ---: | ---: | ---: | ---: | ---: |
| run 56 stack, real160 c1, $21/h | 90.3 / 319.3 ms² | 428.0 | 3.072 | 0.414 | $13.63 |
| run 56 main, real160 c1, $21/h | 84.4 / 326.3 ms² | 381.7 | 2.939 | 0.388 | $15.28 |
| run 52 main, synthetic c1, $21/h assumed³ | — | 623.1 | *3.510* | *0.502* | $9.36 |
| run 57 b1, agent session synthetic c1 | — | 632.9 | *3.51* | *0.502* | — (node $/h not in the report) |

² MEASURED, computed from the per-request `ttfts` in run 56's `laneA/abba-{b1,b2}` (stack) and
`abba-{a1,a2}` (main) `bench.json`, 120 requests per arm, linear interpolation (reproduces each
leg's reported p50: 78.8, 86.7 ms).
³ Run 52's report gives a node total (~$56), not a rate; $21/h is run 56's rate on the same
provider.

**13 of 32 cells** (the 1K long-context cell is n/a, not empty): 9 MEASURED, one of which is the
synthetic sampler's forced AL, and 4 derived or MODEL (two τ, two $/1M). The node spread between runs 56 and 58 on nominally the same regime is 453.7
vs 428.0 tok/s (+6.0%), and run 51 → 52 moved main 595.8 → 623.1 (+4.6%) on the same tree and
gate, which the report attributes to the node. So single-cell differences under ~6% should not be
published as deltas.

## 2. Why the filled cells are weaker than they look

Four problems, in descending order of how much they would embarrass us in public:

**The cost column is not a serving cost.** Every throughput we have is at **concurrency 1** — one
request in flight on four H200s. Dividing node rent by a single user's token rate is the most
expensive possible denominator; a real $/1M is measured at the throughput-optimal concurrency,
which **we have never measured at any prompt length**. The $7.52–$15.28 range above should be read
as "what one user costs us on a rented node", not as a price. This is the single biggest hole in
the scorecard, and it is a hole in the *measurement programme*, not in the spec.

**No report quotes a TTFT p95.** Every report records TTFT p50 or a median delta (run 52's +63 ms
median, run 54's 36 ms median, run 58's 30.2/39.9/27.9 ms p50). The data is partly in hand: run 58's
agentx export has p95 (1498.3 ms, agent session) and run 56 kept per-request TTFTs (319.3 ms p95,
stack). Run 58's real160 arms do not: `vllm bench serve` ran with `--metric-percentiles 50,90,99`
and without `--save-detailed`, so that p95 needs a re-run.

**The long-context cell is pooled, not per regime.** `longctx_gate.py` scores 32 768 / 131 072 /
262 144 / 307 200 tokens and run 56 reports one number, 0.9974 over n=384, across all four. So the
cell sits in the 100K row by courtesy (it is the row's only cell). A scorecard row per regime needs the per-length breakdown,
which the gate already computes and the report discards.

**The agent-session row's acceptance is synthetic.** `sb` runs the synthetic sampler at a forced
AL 3.51, which is why its τ (0.502) sits above every real-content measurement (0.388–0.414). Its
tok/s is a real speed number; its AL and τ are not acceptance measurements at all and are marked
italic for that reason. The real-sampler acceptance we do have is the ≤ 1K row's 3.065, on real160's
short coding prompts, not agent content; B's AL on the agent trace has never been measured (stack A:
3.86–3.88, runs 23 / 24 / 29).

Two smaller ones: gsm8k ran at c8 while every latency cell is c1, so the quality and latency
columns are not the same operating point; and run 56's step breakdown is at ~136K context under
nsys, so its 5211 µs step is not comparable to run 58's unprofiled 4961 µs.

## 3. What each empty cell costs to fill

Ordered by value per unit of node time, cheapest first.

| Gap | How | Node cost |
| --- | --- | --- |
| TTFT p95, every regime | Agent session and run 56 real160: done above from data in hand. Run 58-class real160: re-run with `--metric-percentiles 50,95,99 --save-detailed` | zero for what is above; one bench arm otherwise |
| Long-context per length | Re-report `longctx_gate.py`'s existing per-length scores instead of pooling | zero, if the run's raw output was kept; otherwise one short gate |
| 10K and 100K latency / throughput / AL | `vllm bench serve` at fixed ISL 10K and ~74K (the agent load's p50), c1, T 0.7, alongside the existing real160 arm | ~30 min on a node already up (the 100K prefill dominates) |
| gsm8k at c1 | Re-run the gsm8k gate at c1 so quality and latency share an operating point | ~15 min |
| Real AL for the agent session | Run the agent session with `rejection_sample_method=standard` instead of the synthetic sampler | ~20 min |
| **$/1M at a real concurrency** | A concurrency sweep (c1, 2, 4, 8, 16, 32) at each regime, reporting the knee | **~2 h, and it is the one that changes the headline** |

The concurrency sweep is the item worth buying node time for. Everything above it is either free
or minutes, and until the sweep exists the cost column cannot be published at all.

## 4. Definitions, so the columns mean one thing

- **TTFT**: first-token latency per request, p50 and p95 over the arm's profiling requests.
- **tok/s per user p50**: `output_token_throughput_per_user` p50 from `vllm bench serve` /
  agentx. End-to-end, so it includes TTFT; the decode-only figure (`decode ms/token`, TTFT
  excluded) is the one to use for step-level comparisons, per run 58 §K-sweep.
- **AL**: acceptance length = 1 + accepted/drafts over the phase, from the server's spec-decode
  counters. The bonus token is included, so AL ∈ [1, k+1] and k=5 gives a ceiling of 6.
- **τ**: (AL − 1) / k, the mean fraction of drafted tokens accepted. Derived, not measured
  separately.
- **gsm8k**: `tests/evals/gsm8k`, 250 questions; state the concurrency, since it is c8 today.
- **long-context**: `longctx_gate.py` key-value retrieval accuracy; state the target length.
- **$/1M output**: node rent ÷ output tokens per hour. Must state the concurrency, and is
  meaningless at c1 (§2).

## 5. Where the regimes come from

The row labels are prompt-length regimes. Only the short one has a latency load behind it today:

| Regime | Load we have | ISL |
| --- | --- | ---: |
| ≤ 1K | **real160** (short coding prompts) for latency / AL; gsm8k questions for quality | real160: mean 205 tokens over run 58 rk5's 80 requests (`bench.json` `total_input_tokens` 16 390); p50 60, max 1 311 over all 160 rows of pack e2e-r5's `real160.jsonl` (sha256 4d615cd7…, V4.1 tokenizer) |
| 10K | nothing. The logprob check has `key4k` / `key32k` prompts, but it measures divergence, not latency | — |
| 100K | the long-context gate only (accuracy, pooled 32K–307K). The 862-request agent load (ISL p50 74 210, max 157 115, `real-load/selection.txt`) has only ever been served on stack A (runs 23 / 24 / 29) | — |
| Multi-turn agent | agentx cc-traces, synthetic sampler | varies by trace |

An earlier version of this spec filed the real160 cells under 100K; real160 is short prompts (run 58's
30.2 ms TTFT could not include a 74K prefill). The 10K and 100K rows need a latency load before they
can be filled. `vllm bench serve` with fixed ISL is enough; no new dataset is needed.

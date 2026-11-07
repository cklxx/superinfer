# Scorecard spec: what we could publish today, and what is missing, 2026-11-07

`SCORECARD: 11 of 32 cells filled from runs 52 / 56 / 57 / 58. Every filled cell is at concurrency
1, so the cost column is not a serving cost. The 1K and 10K prompt rows are empty, and no TTFT p95
exists anywhere.`

An Artificial-Analysis-style scorecard for DeepSeek-V4.1-Flash on 4×H200 SXM, and an honest audit
of which cells our runs can fill. No device time was used. Every number is labelled MEASURED (run
and source) or MODEL; empty cells are marked `—` and §3 says what each would cost to fill.

## 1. The scorecard

Rows are prompt-length regimes. Columns are the five families the plan asked for. All cells are
batch 1 / concurrency 1 unless stated, because that is the only point we have ever measured.

| Regime | TTFT p50 | TTFT p95 | tok/s per user p50 | AL | τ | gsm8k | long-context | $/1M output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1K prompts** | — | — | — | — | — | **0.984** | n/a | — |
| **10K prompts** | — | — | — | — | — | — | — | — |
| **100K prompts** | **30.2 ms** | — | **453.7** | **3.065** | **0.413** | — | **0.9974** | **$10.65** |
| **Multi-turn agent session** | — | — | **642.6** | *3.512 synth* | *0.502 synth* | — | — | **$7.52** |

Bold = MEASURED. Italic = measured but under the synthetic sampler, which forces acceptance and so
cannot be read as a real AL.

Sources, cell by cell:

| Cell | Value | Source |
| --- | --- | --- |
| 1K gsm8k | 0.984 (250 questions, c8) | run 56, MEASURED |
| 100K TTFT p50 | 30.2 ms | run 58 rk5, `vllm bench serve` real160 ×80, c1, T 0.7 |
| 100K tok/s per user p50 | 453.7 | run 58 rk5, MEASURED (end-to-end, includes TTFT) |
| 100K AL | 3.065 | run 58 rk5 spec counters, MEASURED |
| 100K τ | 0.413 = (3.065−1)/5 | derived from the AL above |
| 100K long-context | 0.9974 (n 384) | run 56, MEASURED — **pooled**, see §2 |
| 100K $/1M | $10.65 | MODEL: $17.40/h ÷ (453.7 tok/s × 3600) |
| Agent session tok/s p50 | 642.6 | run 58 sb, agentx 1.0.12 cc-traces, c1, 900 s |
| Agent session AL / τ | 3.512 / 0.502 | run 58 sb — **synthetic sampler**, forced acceptance |
| Agent session $/1M | $7.52 | MODEL: $17.40/h ÷ (642.6 tok/s × 3600) |

Alternative fills on other nodes, kept to show the node spread. The first three are the 100K
regime; run 57's is the agent session:

| Source | tok/s p50 | AL | τ | $/1M |
| --- | ---: | ---: | ---: | ---: |
| run 56 stack, real160 c1, $21.00/h | 428.0 | 3.072 | 0.414 | $13.63 |
| run 56 main, real160 c1, $21.00/h | 381.7 | 2.939 | 0.388 | $15.28 |
| run 52 main, synthetic c1, $21.00/h | 623.1 | *3.510* | *0.502* | $9.36 |
| run 57 b1, agent session synthetic c1 | 632.9 | *3.51* | *0.502* | — (node $/h not in the report) |

**11 of 32 cells** (the 1K long-context cell is n/a, not empty), and 2 of the 11 are synthetic-sampler acceptance. The node spread between runs 56 and 58 on nominally the same regime is 453.7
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

**There is no TTFT p95 anywhere.** Every report records TTFT p50 or a median delta (run 52's +63 ms
median, run 54's 36 ms median, run 58's 30.2/39.9/27.9 ms p50). A latency scorecard without a tail
is not a latency scorecard. `vllm bench serve` already emits the percentile; nothing needs
building, it just was never extracted.

**The long-context cell is pooled, not per regime.** `longctx_gate.py` scores 32 768 / 131 072 /
262 144 / 307 200 tokens and run 56 reports one number, 0.9974 over n=384, across all four. So the
cell sits in the 100K row by courtesy. A scorecard row per regime needs the per-length breakdown,
which the gate already computes and the report discards.

**The agent-session row's acceptance is synthetic.** `sb` runs the synthetic sampler at a forced
AL 3.51, which is why its τ (0.502) sits above every real-content measurement (0.388–0.414). Its
tok/s is a real speed number; its AL and τ are not acceptance measurements at all and are marked
italic for that reason. The real agent-content acceptance we do have is the 100K row's 3.065.

Two smaller ones: gsm8k ran at c8 while every latency cell is c1, so the quality and latency
columns are not the same operating point; and run 56's step breakdown is at ~136K context under
nsys, so its 5211 µs step is not comparable to run 58's unprofiled 4961 µs.

## 3. What each empty cell costs to fill

Ordered by value per unit of node time, cheapest first.

| Gap | How | Node cost |
| --- | --- | --- |
| TTFT p95, every regime | Extract the percentile from the `profile_export_aiperf.json` files **already pulled** from runs 56 and 58 | **zero — the data is in hand** |
| Long-context per length | Re-report `longctx_gate.py`'s existing per-length scores instead of pooling | zero, if the run's raw output was kept; otherwise one short gate |
| 1K and 10K latency / throughput / AL | `vllm bench serve` at fixed ISL 1K and 10K, c1, T 0.7, alongside the existing real160 arm | ~20 min on a node already up |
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

The row labels are prompt-length regimes, and only one of them has a load behind it today:

| Regime | Load we have | ISL |
| --- | --- | ---: |
| 1K | gsm8k questions only (quality, no latency arm) | ~0.1–1K |
| 10K | nothing. The logprob check has `key4k` / `key32k` prompts, but it measures divergence, not latency | — |
| 100K | **real160**, drawn from the 93 SWE-smith agent trajectories | p50 74 210, max 157 115 |
| Multi-turn agent | agentx cc-traces, synthetic sampler | varies by trace |

So "100K prompts" is really "ISL p50 74K", and the 1K / 10K rows need a load built before they can
be filled. `vllm bench serve` with fixed ISL is enough; no new dataset is needed.

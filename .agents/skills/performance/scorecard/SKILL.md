---
name: scorecard
description: "Use when a latency, throughput, acceptance, quality or cost number is about to be published, compared across regimes, or put in a scorecard. Decides which cells exist and at what operating point."
version: 1.0.0
---
# scorecard

every cell → docs/reports/scorecard.md; read its operating point first, because a c1 latency cell beside a c8 quality cell is not one operating point and a number without load/concurrency is not publishable ← MODEL
cells filled → 13 of 32 from runs 52 / 56 / 57 / 58; 10K row empty, 100K row holds only the pooled long-context gate ← MEASURED
every filled cell except gsm8k (c8) → concurrency 1, one request in flight on four H200s
$/1M output at c1 → $7.52–$15.28 → what one user costs on a rented node, not a price; the throughput-optimal concurrency has never been measured at any prompt length ← MODEL (node $/h ÷ tok/s × 3600)
TTFT p95 → exists for the agent session (1498.3 ms) and run 56 real160 (319.3 ms); run 58's real160 arms ran --metric-percentiles 50,90,99 without --save-detailed → p95 needs a re-run ← MEASURED(run 58, run 56)
agent-session AL 3.512 / τ 0.502 → synthetic sampler, forced acceptance → never read as acceptance ← MEASURED(run 58 sb)
"100K prompts" → real160 is short prompts (mean ISL 205, max 1311); the 862-request load at ISL p50 74,210 has only ever been served on the A stack ← MEASURED(run 58 rk5, real-load/selection.txt)
tok/s per user → end-to-end, includes TTFT; decode ms/token is the TTFT-excluded figure for step-level comparison — the two have been mixed up
quality and latency are not one operating point → gsm8k c8, every latency cell c1
long-context 0.9974 → looks like a headline accuracy but is pooled over 32K/131K/262K/307K (n 384), not a per-regime cell; longctx_gate.py computes the per-length scores the report discards ← MEASURED(run 56)
publish a cost column ? a concurrency sweep exists at that regime : the column is omitted
what a cross-node single-cell delta must clear → ab-design
which load produced a cell → load-choice

cheapest gaps first → references/what-each-empty-cell-costs.md

# What each empty scorecard cell costs to fill

Source: docs/reports/scorecard.md §3, cheapest first.

TTFT p95, agent session and run 56 real160 → already derivable from data in hand ← MEASURED(runs 56/58)
TTFT p95, run 58-class real160 → one bench arm with `--metric-percentiles 50,95,99 --save-detailed`
long-context per length → re-report `longctx_gate.py`'s existing per-length scores instead of pooling → zero if raw output kept
10K and 100K latency / throughput / AL → `vllm bench serve` at fixed ISL 10K and ~74K, c1, T 0.7 → ~30 min on a node already up
gsm8k at c1 → ~15 min; today's 0.984 is c8 ← MEASURED(run 56)
real AL for the agent session → serve it with `rejection_sample_method=standard` instead of the synthetic sampler → ~20 min
$/1M at a real concurrency → sweep c1/2/4/8/16/32 per regime, report the knee → ~2 h; the only item that changes the headline

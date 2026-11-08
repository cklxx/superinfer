---
name: load-choice
description: "Use when choosing or reading a benchmark load (synthetic gate, real load, real sampler, CPU replay). Decides which load answers a speed question and which answers an acceptance question."
version: 1.0.0
---
# load-choice

synthetic gate → acceptance schedule fixed at AL 3.51 → speed only; read the load's acceptance source first, because a fixed synthetic AL rules out every drafter, k or verifier decision ← MEASURED(runs 23/24/27)
real load → acceptance on 862 recorded agent prefixes, A stack only; its AL → drafter-acceptance ← MEASURED(run 29)
real sampler → per-position acceptance with real rejection; same-config legs drift 6–16% tok/s → not a speed number ← MEASURED(run 56)
CPU trajectory replay → acceptance on recorded continuations only; no latency, no live traffic
temperature ∉ {0, 1} → post-forward graph falls back each step (post_forward.py:954) → loads and probes at 1.0
temperature 0.7 → output tok/s length-confounded (EOS moves) → use decode time per output token ← MEASURED(run 58)
agentx "c1" is not batch 1: 97–99% of +1.0–2.5 ms chunk gaps overlap another request in batch 2/3 ← MEASURED(runs 57/58)
chunk gap by regime → alone 5.35–5.55, batch 2 6.97–7.06, batch 3 9.55–9.67 ms ← MEASURED(runs 57/58)
batch-2 share per arm → 9.0–12.4% → compare per-regime medians, not whole-arm p50 or tail bins ← MEASURED(runs 57/58)

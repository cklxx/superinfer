---
name: rental-mistake-costs
description: "Use when choosing what to check before paying for GPU time, or when explaining why a rental produced no number. Decides which failure to guard against first, by what it has already cost."
version: 1.0.0
---

# The ledger of what each mistake cost

Ordered by measured loss. Each line's falsifier is a rental that hits the same failure and loses less.

| mistake | cost | provenance |
|---|---|---|
| ingress unmeasured, 476 GiB never landed | whole budget, bench never ran — stopped at 23 GB on a 121 MB/s host | MEASURED(Qatar NVSwitch node) |
| forgotten instance sitting idle after the collect | ~**$14** in 50 min at $17.14/h | MEASURED(H200 NVL) |
| label read instead of `num_gpus` | bill understated by **2x** — label `mpk-dspark4` carried `num_gpus: 8` at $29.80/h | MEASURED |
| per-card price extrapolated | $27 quoted against **$42.94/h** actual | MEASURED, see infra/offer-pricing |
| toolchain discovered missing on the box | one round each, four rentals in one night | MEASURED(`no cargo`, cmake 3.22, `libz3.so.4.16`, `graphviz`) |
| arms enabling a fusion the engine then disabled | three arms measured nothing; report read as a dead lever | MEASURED(2026-10-09) |
| destroy before export | 0.228 ms of paired measurements lost, ~**$0.33** idle | MEASURED |
| image that never starts a container | storage billed on a `success:false` create | MEASURED(`vllm/vllm-openai:latest`, 2026-11-07) |
| unattended poller that ORDERS on first sight of stock | a box bought and metered while attention was elsewhere | MEASURED(`tools/hotaisle_grab.sh`) |
| leftover hourly cron that can rent | an H200 rented with no one able to say who ordered it | MEASURED |

## Depth

the four silent fallbacks, and the step-zero script that catches them: `references/the-four-silences.md`
the smoke-before-download ladder and the falsification pass: `references/cheap-guards-before-paying.md`

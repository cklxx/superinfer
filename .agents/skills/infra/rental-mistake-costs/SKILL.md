---
name: rental-mistake-costs
description: "Use when choosing what to check before paying for GPU time, or when explaining why a rental produced no number. Decides which failure to guard against first, by what it has already cost."
version: 1.0.0
---

# Look at the top row: an unmeasured ingress has cost the whole budget, so measure the download rate before any big rental; guard the idle box second, and the arm you were about to run after that ← MEASURED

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

## Trap

The guard that looks sufficient is a completion poll → it is not a hard-budget watchdog; a leftover hourly cron rented an H200 with no one able to say who ordered it ← MEASURED.
"Some numbers came out" reads as a result → arms that enabled a fusion the engine disabled measured nothing; the report read as a dead lever ← MEASURED(2026-10-09).

## Boundary

Guard in this order; spend the cheap check before the expensive rental:
- smoke on one card before the download → ~**2 GPU-minutes against 195, and 510 GB unspent** ← MEASURED
- plan's own `param_bytes` read locally → card count before any download (`1102.93 GB` BF16 against a `510.29 GB` checkpoint = 8 cards) ← MEASURED
- ops counted by kernel name → **276 of 841 ops over 11 kernel names carry no kernel at all** ← MEASURED; the audit is CPU-only
- an independent agent asked to FALSIFY the guarantee list → overturned four of five claims in one pass ← MEASURED
Once a guard's measured falsifier loses less than the guard costs, demote it.

## Depth

the four silent fallbacks, and the step-zero script that catches them: `references/the-four-silences.md`
the smoke-before-download ladder and the falsification pass: `references/cheap-guards-before-paying.md`

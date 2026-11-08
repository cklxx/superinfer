---
name: trace-validity
description: "Use when a number comes from nsys, ncu, in-kernel stamps, spec-decode counters or a trace parser. Decides whether the tool output can be trusted and what it actually measures."
version: 1.0.0
---
# trace-validity

A trace measures the trace, not serving; check instrumentation overhead first, because over 3% it is not evidence (wo_b +4.1%, MoE stamps +16.7%) ← MEASURED(dn1, 1×H200 NVL)
CUPTI correlation ids → process-local; join with process identity, else cross-process joins ("host 6–8 ms ahead", withdrawn) ← MEASURED(amd #18)
PDL kernel bound only to preds ended by its start → over-credits the next kernel (SmallDecode → step-anatomy references/b-base-verify-chain.md)
stamps tool padding discount applied twice → TB/s 1.11× low ← MEASURED(superinfer/docs/model-vs-measured.md 10-30)
nsys window → changes behaviour; a stall seen only under nsys → moe-co-residency (Engram all-gather)
nsys 2025.3.2 + stamps → deadlock in graph capture; 2026.5.2 stamps off works ← MEASURED(run 57)
decode wall / draft calls → wall-time-per-draft proxy, not GPU step latency
1 + accepted / draft calls → pooled AL of that counter window, not a per-request AL
execution proof → per-step counters or repeated trace nodes; import, `info_once`, capture counter or one request ≠ replay proof
liveness → server log line; /proc/PID/environ is overwritten by setproctitle (run 51 false NOT LIVE) ← MEASURED(run 51)

same-stream gaps → union the intervals; summing overlapping gaps reported 119.9 µs/step drafter idle that is not there (true 55.1 → draft-overhead) ← MEASURED(run 57)

instrumentation over 3% → not evidence; parser defect found → every dependent number provisional, reparse retained raw SQLite or withdraw

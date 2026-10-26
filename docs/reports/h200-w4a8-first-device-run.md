# H200, W4A8, first device run of the MPK path: 113.59 tok/s and a determinism failure

Date 2026-10-26. Instance: one H200 141 GB (`$3.96/h`, Japan), destroyed after the run. Code: `38fcc03`.
Verdict: **SMOKE-W4A8: FAIL greedy output differs between requests**. The engine ran; the run is not admissible.

## What the device reported

| Field | Value |
|---|---|
| runtime / weights / device | `mirage` / `w4a8` / `NVIDIA H200` |
| protocol | batch 1, prompt 2048, out 256, greedy, 100 warmup, 3 reps |
| decode | **113.59 tok/s** |
| ITL p50 / p95 | **8.804 ms / 8.829 ms** |
| TTFT | **17,978.3 ms** (three reps: 17,978.3 / 17,971.0 / 17,979.7) |
| e2e | 12.66 tok/s |
| peak HBM | **62,823,202,816 B** (62.8 GB); torch peak 61.8 GB |
| load | 61.2 s |
| warmup | 100 requests in **2,021.9 s** (20.2 s each) |
| plan | 196 ops, activations bf16, weights w4a8, 57.57 GiB (17,998 tasks, 374 events) |
| determinism | **false**; `drift: ["warmup 1" … "warmup 8"]`; `out_lengths [256, 256, 256]` |

The CPU dry-run of the same protocol reports `deterministic: true`, so the drift is device-only.

## Why the bandwidth number does not add up

8.804 ms per step over 62.8 GB of weights would need 7.1 TB/s, and one H200 has 4.8 TB/s. So a step does not read every
weight byte: either the eight-layer release subset is not all resident, or part of it is served from L2. Any tok/s claim
from this run therefore describes the path, not the model.

## The Engram gate opened

The plan used to be refused with `MPK wiring: Engram refused`. `38fcc03` adds the explicit switch:
`W4A8_DROP_ENGRAM=1 bash scripts/smoke-w4a8.sh` makes every `build_v41_graph` call pass
`drop_engram_layers=True`, and the plan records the omission instead of raising. The refusal guard and its test are
untouched.

## Suspects for the drift, cheapest first

1. **No sequence reset between requests.** `measure()` runs 100 warmups on one runtime object, and neither
   `superinfer/engine/mpk.py` nor `superinfer/mpk/adapters/mirage/bind.py` contains any `reset` / `clear_kv` / page-table
   reset (grep returns nothing). Same-process drift with cross-process agreement would confirm this.
2. **`argmax_partial_sm100` on SM90.** `deepseek_v4_1.py:113` says the sm100 task is used on target 90 too.
3. **Arrival-order atomics.** MoE combine and fp32 atomic adds differ bitwise between runs; with vocab 512 and random
   fixture weights, near-ties flip the argmax.
4. **No barrier between the argmax slots write and the host read** (`wire.py:635-645`, patch `0006`).

## The experiment that separates them

Run request A then B in one process; run request A in two processes; run A, rebuild the runtime, run A again. Same-process
drift with cross-process agreement means state, not kernels.

## Artifacts

`docs/reports/artifacts/h200-w4a8-20261026T140140Z/` holds the run's `console.txt` and `report.jsonl` (24 KB), copied
verbatim from the instance before it was destroyed.

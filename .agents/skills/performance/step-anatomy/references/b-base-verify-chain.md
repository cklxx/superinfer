# B base: verify chain per kernel, and what moved it

Source: superinfer/docs/optimization-log.md "Current state", 11-06/11-07 rows; superinfer/reports/b-base-run56-2026-11-05.md; /data/tmp/si-gemm-e2e/REPORT.md.

SmallDecode → 444 credited; real 8.0–8.6 µs/layer fold layers, 7.5–7.7 index-source; ~140 µs/step is wq_b fold tail ← MEASURED(run 56 re-read)
CombineInvRope → busy − run is PDL early start; tail 4.16 µs ← MEASURED(run 56)
DenseFp8 at 6 rows → 1.1–1.8 TB/s (21–27% of DRAM peak), SM busy 16–22%; stalls: weight-stage wait 32–48%, split-K cluster barrier 25–31% ← MEASURED(dn1, 1×H200 NVL)
run 57 carry per lever, dev0 → verify −148, draft −17 µs/step vs e2e −152 ← MEASURED(run 57)
verify chain carry → LowBatchMoE −112, wo_b −46.5, wo_a −28.6, wqa_wkv −20.3, engram −2.2; wq_b fold +7.2, index_wq_b +6.1 lose in-chain; untouched kernels +48 (NCCL +69) ← MEASURED(run 57)
shared_down dense pin → never runs (shared expert lives inside LowBatchMoE) ← MEASURED(run 57)
dense pins v4 live → "15 tactics pinned" on all 4 ranks, all 5 arms ← MEASURED(run 58)
batch-2 decode B vs A → +24 / −12 µs on matched pairs vs A/A +26: load-mix artifact ← MEASURED(run 57)

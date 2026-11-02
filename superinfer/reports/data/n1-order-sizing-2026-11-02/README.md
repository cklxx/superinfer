# N1 shared-W13 ordering, sized from serving traces (CPU only) — STOP

Can MoE kernel ordering (graph edges / event waits, no kernel change) give the shared expert's W13 Humming its standalone ~10 µs back in serving? **No.** The fast natural order (A) is a launch-placement outcome, mostly in light-route layers, and edges cannot force it. The forceable orders are MODEL −0.6 (F1) and −2.6 µs/layer (F2), both below the 4.4 µs/layer bar. Frozen rules and verdicts: [`kernels/moe_gemm/CLAIMS.md`](../../../kernels/moe_gemm/CLAIMS.md) record 5.

## Inputs

Run 24 (`sbdn.sqlite`) and run 27 (`capture.sqlite`) serving nsys exports: 4×H200, TP4, b1 verify, 13,801 MoE layers. Times are µs from MoE input ready (end of the `LamportMHC` all-reduce + mHC kernel).

## Timeline by natural order (MEASURED medians, `sizing/timeline.txt`)

| Order (run 24, n) | prenorm | Humming (shared W13) | top-k | ring | routed end |
| --- | --- | --- | --- | --- | --- |
| normal (8968) | 1.25 → 9.63 | 1.47 → **21.38** | 4.99 → 9.15 | 9.76 → 50.11 | 77.34 |
| A (187) | 1.25 → 9.73 | 3.01 → **12.80** | 5.22 → 17.34 | 17.82 → 49.92 | 73.09 |
| B (240) | 4.06 → 24.43 | 2.34 → 12.86 | 4.38 → 8.59 | 9.12 → 50.96 | 76.00 |

Run 27 agrees within 1.4 µs for normal and A; its B ring and routed ends are 2.2 and 3.1 µs earlier. In A, the first shared W2 after the ring is the next layer's (`shared_end` ≈ 195 µs). So the layer's own shared chain (W13, act, W2) ended before its ring started; this is inferred from how the trace is walked, not timed.

**What this shows.** In A the prenorm GEMM (`tf32_hc_prenorm_gemm`, 16 CTAs × 232,448 B) runs over the same window as in normal order, yet Humming takes 9.8 µs instead of 19.9. So "prenorm first, then Humming" is not what A is. MODEL: in normal order the 16 prenorm CTAs hold 16 whole SMs, and 16 of Humming's 132 one-per-SM CTAs wait for them. Humming then ends at about prenorm end + 10 µs. A differs in where CTAs land at launch, which graph edges do not control.

## A is mostly light-route layers (`sizing/dproxy.txt`)

Same-layer paired, A's `w13_ring` is −10.27 / −11.27 µs and its `w2_ring` −8.00 / −8.46 (runs 24 / 27). With the run 29a per-expert slopes (0.943 and 0.653 µs), both imply about 11–13 fewer distinct experts (MODEL). In normal-order layers, `w2_ring` stays at 29.4–33.3 µs across 0 to ≥9 µs of overlap with the shared W2, so removing that overlap does not explain it. B's routes match normal: paired `w13_ring` / `w2_ring` are within −2.4 to +0.7. That makes B the unconfounded "Humming not blocked" measure: routed end −1.3 / −3.6 µs.

Placement is STOP as well:
- Humming (96 regs × 640 = 61,440) and the DeepGEMM prenorm (255 × 256 = 65,280, full 232,448 B smem set by its host code) each fill an SM's register file.
- A Humming-fast change is bounded by B: [0, 3.6] µs/layer, below the 4.4 bar.

## Forceable orders (MODEL from the medians above, unpaired)

| ID | Edge | Humming end | Ring end vs normal | Routed end vs normal | µs/step (DAG) |
| --- | --- | --- | --- | --- | --- |
| F1 | routed experts wait for the shared gate_up end (`flag-028fb4de6.diff`) | ~21.4 (unchanged) | +3.4 | ≈ −0.6 | ≈ −24 |
| F2 | F1, plus Humming waits for the prenorm end | ~19.4 | +1.4 | ≈ −2.6 | ≈ −102 |

Assumptions:
- With nothing co-running, the ring takes A's 32.1 µs.
- Ring end → routed end is A's 23.2 µs once the shared chain is off `w2_ring`.

Both assumptions are optimistic for the edges, all the more because they are light-route values (section above). e2e (MODEL, run 29 defaults: 7.923 ms wall per draft, AL unchanged because the change only reorders): F1 ≈ 1.003×, F2 ≈ 1.013×. The bar is 4.4 µs/layer (−170 µs/step).

## Files

- `sizing/`: the sizing kit and its outputs (`order.json.gz` is `order.json` compressed; `SHA256SUMS` hashes the uncompressed file). Scripts run as `python3.12 -I -B <script> …`. `NOTE.md` is the first-pass note. Its N1-A row and "prenorm first" framing are superseded by record 5.
- `flag-028fb4de6.diff`: the F1 opt-in flag (`SUPERINFER_MOE_RING_AFTER_SHARED_W13`, default off). It is not proposed for merge; the branch stays unmerged.
- `local-sm89/`: 4070 graph check of F1 through the real `SharedExperts` wrapper with stand-in kernels:
    - Off and on give bitwise-equal outputs, with the same 16 kernel nodes. On adds exactly one edge: shared gate_up GEMM → first routed kernel.
    - Mutant (`wait_w13` no-op) FAILs as intended.
    - Not checked: the real V4.1 MoE runner, torch.compile, TP4, H200 placement.
- `phase-pack-v1/`: the sealed 4×H200 serving phase for F1 (pack SUMS `9db19bca…`). It stays as provenance and was **never run**. Its order gate counted only "ring after Humming end", which F1 satisfies by construction even when Humming stays slow.

AI assistance was used; no human review is implied. No GPU time was spent on this record beyond the 4070 graph check.

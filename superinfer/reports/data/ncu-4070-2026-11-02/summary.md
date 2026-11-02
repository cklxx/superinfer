# Nsight Compute on the 4070 Ti SUPER: why the P0 consumer is slow (2026-11-02)

The question from run 37 ([CLAIMS record 7](../../../kernels/moe_gemm/CLAIMS.md)): split the
H200 stamp fit, ≈ 1.05 µs per claim + ≈ 0.83 µs per K group per consumer warp. Is it
shared bank conflicts or dependency/issue latency, and what is in the per-claim epilogue?
The shipped `w13_ring` / `w2_ring` are profiled the same way, for comparison.

**Labels.** MEASURED means the local RTX 4070 Ti SUPER (sm_89, 66 SMs, GDDR6X), with ncu
2026.3.1 locking clocks at 2.6 GHz SM. MODEL means an arithmetic transfer to the H200.
No H200 was used.

**What was profiled.** One MoE layer of M2's fixture: recorded D22 route row 0, seeded
MXFP4 weights. `ncu_driver.py` rebuilds both extensions for sm_89 with `-lineinfo` and
profiles the 4th launch after 3 warm-ups.

- **P0 kernel:** the reduced sm_89 build of run 37's source (`ba7fb290f`), A1 = dynamic
  claims, claim-ahead 1, unstamped, 22 routed + 2 stand-in experts.
- **Ring:** `w13_ring → w13_act → w2_ring → w2_sum` at main, routed only, local
  stages 5/5 (the node runs 8/7).

The reports are `out/*.ncu-repz` (`--set full`, source imported). Region tables come from
`ncu_attrib.py`, which joins ncu's per-instruction stall samples to `nvdisasm -gi` inline
chains. `run.sh` reproduces everything.

## Kernel table (MEASURED)

| | moe_pipeline (A1) | w13_ring | w2_ring |
| --- | ---: | ---: | ---: |
| Duration (µs) | 300.1 | 122.2 | 60.9 |
| Registers / block / grid | 92 / 384 / 66 | 85 / 256 / 64 | 85 / 256 / 66 |
| Achieved occupancy | 24.4% (12 warps/SM, 8 consumers) | 16.0% (8 warps/SM) | 16.2% |
| Issue-slot use / IPC per SMSP | 20.8% / 0.21 | 14.8% / 0.17 | 14.8% / 0.17 |
| DRAM read, % of peak | 57.6% (113 MB) | 86.2% (69 MB) | 87.0% (35 MB) |
| Shared load bank conflicts per request | 0.005 | 0.79 | 0.003 |
| Shared store bank conflicts per request | 2.99 | 6.56 | 0 |
| Stall mix (share of samples) | barrier 22, sleep 12, wait 12, mio 11, short_sb 10, branch 9 | short_sb 26, mio 25, long_sb 24, math 7 | mio 27, long_sb 22, short_sb 19, math 7 |

On this GPU the ring is DRAM-bound and the pipeline is not.

## Where the pipeline's consumer warps spend time (MEASURED, `out/pipeline-regions.md`)

The consumer regions hold 64.6% of all stall samples, for 8 of the 12 warps.
The kernel has 81.5 claims per CTA, so 3.68 µs per claim. The split:

| Consumer part | Share of consumer samples | ≈ µs per claim | Dominant stalls |
| --- | ---: | ---: | --- |
| K-group loops (W13 + W2) | 22.1% | 0.81 | math pipe 27–40%, wait 13–24%, selected 23%, short_sb 13–14% |
| Barrier after `store_acc` (`pipeline.cu:600`, PCs 0x3330 + 0x3450) | 24.6% | 0.91 | barrier 100% |
| Warp reduction + fp32 partial stores (rest of 601–612) | 31.1% | 1.15 | short_sb (LDS → FADD), lg / mio (STG) |
| `store_acc` to smem + first barrier (595–600) | 6.2% | 0.23 | mio 77%: 16 STS, 4-way bank conflicts |
| Proxy fence + barrier + `__threadfence` + counter atomic (613–633) | 9.4% | 0.35 | barrier 53%, membar 31% |
| Claim wait (full mbarrier) + stamps | 6.5% | 0.24 | branch / short_sb (`test_wait` spin) |

**Findings (MEASURED, 4070):**

1. **The K-group loop has no bank-conflict problem.**
    - Shared loads conflict 0.005 per request.
    - The x-fragment `LDS.64` is 2-way (`out/pipeline-conflicts.txt`), and these loads are 4–5 of the 144–153 loop instructions.
    - The loop stalls on the tensor pipe (math throttle), fixed-latency dependencies (wait), and LDS → use (short scoreboard). It has no long scoreboard: its data is in smem.
    - Per K group per warp it runs ≈ 0.34 µs (≈ 890 cycles at 2.6 GHz): 103,680 groups over 528 consumer warps in ≈ 66 µs of loop time.
2. **The epilogue is the bottleneck: 71% of consumer time.**
    - The largest single cost is waiting at the CTA barrier after `store_acc`, for the slowest of the 8 warps to finish its K share.
    - The reduced build splits 10 K groups over 4 warps (2 or 3 each), and 18 over 8 (2 or 3).
    - Then comes the 8-warp smem reduction with global partial stores, and the per-claim `__threadfence` + atomic behind a second barrier.
    - Producer warp 0 sleeps (57% of its samples) and the act loader branches: the role warps are idle, not limiting.

## Does it transfer to the H200?

**Transfers:**

- **The inner-loop SASS.** The sm_89 K-group loops are 153 instructions (W13, 69,120 trips) and 144 (W2, 34,560 trips), with the same mix — 8 HMMA, 4–5 LDS, 56–57 LOP3, 16 PRMT, 16 FFMA — as the H200 node build's sm_90a loops (run 37 `sass_gate.json`, 144 / 153).
    - Correction to record 7: its 1,640-cycle conversion used the 144-instruction body, which is W2. The W13 body is 153 instructions.
- **The epilogue code path.** Same source: three `bar.sync`s, the smem reduction, fp32 partial stores, `__threadfence`, an acq_rel atomic.
- **The shared-memory address patterns and their conflicts.** The `store_acc` STS are 4-way; the loop loads are near conflict-free.

**Does not transfer:**

- **cp.async instead of bulk copies.** The sm_89 claim wait is a `test_wait` spin: 51% of executed instructions, but only 4% of samples. sm_90 uses `try_wait` and bulk copies.
- **No setmaxnreg.** 92 registers for all warps, vs 56 / 200 split from 152 on sm_90a.
- **Reduced tiles.** W13 claims of 320 K, single-block W2 claims, and 81.5 claims per CTA (H200: 21.3).
    - The full build splits W13 claims evenly (20 / 4 = 5 groups per warp), so the 0.91 µs skew-barrier term is a reduced-build effect for W13. It remains for W2 (18 / 4, 18 / 8).
    - The per-claim fixed cost is a larger share here.
- **66 SMs and GDDR6X** (≈ 0.67 vs 4.8 TB/s). The ring is DRAM-bound here (86–87%), but runs at ≈ 69% of HBM peak on the H200 (3.32 TB/s, run 29a).
- **Tensor throughput per SM.** Ada's fp16 mma with fp32 accumulation is slower. The 27–40% math-throttle share in the loop is likely smaller on the H200.

**MODEL reconciliation with the H200 stamps.** On the H200 a W13 claim (5 groups per warp) consumes 4.77 µs. The 4070 says the loop itself is cheap and the epilogue and barriers are not. So the H200 fit's "0.83 µs per K group" most likely absorbs barrier waiting: the skew between 8 warps grows with groups per warp. It is not loop latency alone. Only an H200 NCU run can split it exactly.

## The ring (MEASURED)

- The ring reaches a similar per-warp rate on the H200 (≈ 0.69 µs per group per warp, MODEL from run 29a) because each warp streams its own K range through its own cp.async ring. There is no per-group synchronization; a partial is stored once per 1,280-K chunk.
- Here its rate is set by DRAM at 86% of peak, with loop stalls on short scoreboard (the dequant chain), long scoreboard and MIO.
- Two observations to check with an H200 NCU run, where the ring is not DRAM-bound. Neither is a fixable stall while DRAM-bound:
    - w13_ring's `x_slab` reads (`mxfp4_tile.cuh:104`) show long-scoreboard stalls: 11% of samples on two `LOP3`s waiting for them.
    - The `LDGSTS` fills write ≈ 2.9× the ideal shared wavefronts.

## What it implies for a P0-v2

**Named change: "warp-private partials".**

- Each consumer warp stores its own fp32 partial for its K range, and bumps the claim counter with one release-add per warp.
- The finisher sums `per_nb × kKc` partials in a fixed order, so outputs stay deterministic.
- This removes the two per-claim CTA barriers, the smem reduction, and the skew wait. It costs `per_nb`× the partial-store bytes and finisher reads.

**MODEL saving on the H200, per layer (21.3 claims per CTA):**

- **Low:** only the stamp-fitted fixed term goes: 1.05 µs × 21.3 ≈ 22 µs, so X ≈ 117.
- **High:** everything the change removes on the 4070 goes:
    - the skew barrier (0.91), `store_acc` (0.23), and the fence, barrier and atomic block (0.35), = 1.49 µs per claim;
    - the reduction and store cost stays, since the stores grow;
    - scaled by the clock ratio (2.6 / 1.98 GHz) as if cycle-bound, ≈ 1.96 µs per claim, × 21.3 ≈ 42 µs, so X ≈ 97.
- **Band [97, 117] µs per layer.** Both ends stay above A0's 63.8 and far above the P0 band [41.0, 51.4].
- The high end is generous: for W13 claims, the full build has no K-share skew.

**Verdict: a fixable stall exists (the per-claim epilogue and its barrier), but fixing it does not make this design competitive.**

- The remaining gap is structural. 8 consumer warps per SM split each claim and must meet, while the ring runs 16 independent warps per SM on the H200.
- No P0-v2 is proposed on this structure. Any new design needs a new frozen record and the user's go (record 7).

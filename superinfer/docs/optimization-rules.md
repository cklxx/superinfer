# Optimization rules

These rules decide what to optimize, how much headroom is left, and how a kernel
change must be designed and checked. How to prove a result is in
[verification-protocol.md](verification-protocol.md). Every number used under
these rules is labelled MEASURED (artifact and run), MODEL (formula and inputs)
or EXTERNAL (citation), as that protocol requires.

## 1. The framework: drafting, verification, acceptance

At batch 1 with speculative decoding:

```text
tok/s = AL / (T_draft + T_verify + T_other)
```

- **AL:** accepted tokens per draft call, including the bonus token.
    - Measure it on real load, from counter deltas.
    - The synthetic gate's acceptance shape is fixed, so it may not be used for any drafter, k or verifier decision.
- **T_draft:** the draft graph and its preparation.
- **T_verify:** the target forward over 1 + k rows. It was 85% of the step in run 15: verify graph 7187.5 µs of 8503.0 (MEASURED).
- **T_other:** everything outside the two graphs: eager work, sampling, host gaps.

Rules:

1. **Name the part and the term.** Every proposal states which part it changes (drafting, verification or acceptance) and which term moves.
2. **Report side effects on the other terms.** A change that moves one term and touches another reports both. Examples:
   - block verification raises AL but switches off the draft-prep graph;
   - a different drafter changes AL and the verify forward's routed experts.
3. **Know the significance threshold.** At today's step (~8.5 ms) and real-load AL (3.881), 2% equals:
   - about 170 µs per step;
   - or an AL change of about 0.078.

   A lever whose MODEL upper bound is below that is not started, unless it is free (already built and gated).

## 2. Headroom: one table per part

Each part is analysed as a table of blocks. For the verify forward the blocks are:

- regular attention layers;
- indexer layers;
- routed + shared MoE layers;
- routers;
- all-reduce + mHC boundaries;
- prologue and head;
- intra-graph gaps.

The draft graph gets the same treatment.

1. **Reconcile first.**
   - Assign every kernel to a block, removing overlap so no time is counted twice.
   - Blocks plus gaps must add up to the measured graph time within 5%, or the remainder is its own row.
   - Never fill a row by subtracting independent medians.
2. **Analyse kernel types, not launches.** One verify forward is 931 launches of 38 kernel types. The top 15 types are 95% of kernel time (MEASURED, run 19 node trace).
   - Give each type that holds ≥2% of verify kernel time a row.
   - Group the rest as "other".
3. **Record five measurements per kernel type:**
   - µs per step (time per call × calls);
   - bytes per call and the achieved bandwidth;
   - FLOPs per call;
   - overlap with other streams;
   - the gap before the next dependent kernel.
4. **Three reference numbers per block:**
   - **current:** MEASURED in serving;
   - **best demonstrated:** the fastest same-work time on H200, from our harness, a serving variant, or EXTERNAL with the setting matched;
   - **bytes floor:** MODEL bytes ÷ the best demonstrated bandwidth, 4.04 TB/s (head GEMV, 331 MB in 81.9 µs, PR #470). It is a reference, never a target.
5. **Verdict per block.** Apply mechanically, and state which branch fired:
   - **CONTINUE:** gap to best demonstrated ≥ 170 µs per step, and a named change closes it.
   - **PROTOTYPE-ONLY:** nothing faster has been demonstrated, but the block runs below 60% of 4.04 TB/s and at ≥ 2× its bytes floor. The next step is the cheapest harness test that shows a faster version is possible.
   - **STOP:** gap < 170 µs, or the block runs at ≥ 85% of 4.04 TB/s, or every known approach is closed.
6. **Headroom.** The headroom of a part is the sum of its CONTINUE gaps (MODEL from MEASURED rows). PROTOTYPE-ONLY rows are listed separately as undemonstrated.

## 3. Kernel design: six CUDA principles

Each new or changed kernel states, for each principle:

- whether it applies;
- the metric that shows the kernel meets it (Nsight Compute metric, SASS count or in-kernel stamps);
- the before/after value.

Ratios and thresholds are for the H200 at batch 1, where almost every verify kernel streams weights once per step.

### 3.1 Move only necessary bytes, at full width

- Global loads are coalesced and vectorized: 16-byte loads, 128-byte segments per warp.
    - Check: sectors per request (`l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio`).
- DRAM bytes read equal the MODEL logical bytes, with no padding and no re-reads.
    - Check: `dram__bytes_read.sum` against the MODEL bytes; any excess is a defect.
    - Example: Humming's 10% pad is already skipped by our ring kernels. Stamp TB/s must use logical bytes; a double pad discount once made them 1.11× low.
- Achieved bandwidth is reported for every weight-streaming kernel, as bytes ÷ serving time.

### 3.2 Use L2 deliberately, and time it cold

- Serving reads each layer's weights once per step, so weights come from DRAM.
    - Time kernels with L2 flushed: a read or memset larger than L2 before each launch. Warm timing hid the real latency in the MoE combine: 81K warm vs 125K cold cycles (MEASURED).
    - Nsight Compute flushes by default.
- Rely on L2 only for data reused within a step: activations, the verify rows' KV, and mHC state.
- A prefetch or an L2 persistence window ships only with a measured serving gain. The router-gate prefetch was a net loss: gate cold 4.31 vs warm 3.69 µs, and the prefetch cost more than it saved (MEASURED, run 11).
- Check co-running kernels for L2 thrash: compare `lts__t_sector_hit_rate.pct` alone and co-run.

### 3.3 No shared-memory bank conflicts in inner loops

- Lay out shared memory so a warp's 32 lanes hit 32 distinct banks: pad the stride, swizzle, or interleave.
    - `keys[t*64+i]` made every access a 32-way conflict. The indexer select cost about 42 µs; interleaving brought it to about 0 (MEASURED, 4070).
- Avoid shared-memory atomics on keys that collide, such as a histogram on a shared top byte.
- Check: `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` and `_op_st.sum`. The target is 0 in the inner loop.

### 3.4 Keep enough bytes in flight; prove residency

- At batch 1 compute is small, so a kernel is fast only if each SM keeps enough loads in flight: a cp.async or TMA ring with enough stages.
    - Check: achieved bandwidth vs the stage count, and `sm__warps_active.avg.pct_of_peak_sustained_active`.
- Registers round up to the allocation granule; 89 registers cost the same as 96. Check `launch__registers_per_thread` and the occupancy limiters.
- **Co-residency is measured, not computed.** Two kernels that should share SMs must show it in per-CTA start/end stamps.
    - Register and shared-memory arithmetic said early-W2's kernels fit together. Stamps showed each waited for the previous one to exit, and it lost 10–16 µs/layer (MEASURED, run 23).
- Kernels that share SMs use the same L1/shared carveout. Otherwise a TPC partner can't host a large-shared-memory CTA: without carveout hints a spinner deadlocked, and a hint on one kernel only cost 194 → 737 µs (MEASURED, 4070).
- Persistent or spinning kernels need a residency proof before any timing. The resident ring cost +23.6 µs/layer (MEASURED, run 19).

### 3.5 Minimize issued instructions; no spills, no divergence

- At M ≤ 6 a weight-streaming kernel can be issue-bound. Count SASS instructions per weight word in the inner loop.
    - Check: `smsp__inst_executed.sum` and `smsp__issue_active.avg.pct_of_peak_sustained_active`, or `cuobjdump -sass` counts.
- No local-memory spills: STL/LDL = 0 and no stack growth. Control unrolling (`#pragma unroll 1`) when a prologue grows the stack.
- No warp divergence in the inner loop. Template new paths (`template <bool kNew>`) so the old path's SASS stays byte-identical.
    - A per-item branch took the routed ring from 58.5 to 72.0 µs/layer on H200 (MEASURED), while the 4070 showed +1.7%.
- **Precision:** FP8 tensor-core accumulation is inexact, up to 3e-4 × the row max. Use e4m3 → f16 with f16 MMA when results must match tightly.

### 3.6 Remove launch, sync and serialization overhead

- The step runs in CUDA graphs:
    - no host syncs (`.item()`, D2H copies) in the step;
    - no memsets on the hot path;
    - no nested graph replay inside a capture.
- Dependent kernels use PDL edges. Check that a captured graph keeps them.
- **Side streams only with measured overlap.**
    - The indexer side-stream split lost: 149 vs 121 µs.
    - The shared expert serialized behind W2's resident CTAs.
- Inside a conditional (IF) graph body, never fork to a stream the outer capture has already joined; give the body its own streams. Otherwise capture fails with cudaErrorStreamCaptureMerge (MEASURED, run 23).
- Collectives: prefer the fused one-shot all-reduce in the boundary. Measure rank skew and the polls, not only the collective alone.

## 4. Order of work for a kernel change

1. Find the block's row in the headroom table and its verdict. Stop if STOP.
2. Name the principle(s) the change addresses, and predict the metric change and the µs saving as an interval `[L, U]` (verification-protocol.md §1).
3. Build behind an opt-in flag. Keep the default path's SASS identical.
4. **Harness under serving conditions:**
   - cold L2;
   - real routing and shapes;
   - co-running kernels present;
   - same carveout and graph capture.

   Record the principle metrics before and after.
5. Follow the verification chain: harness → serving marks → step delta → end to end, with the accuracy gate at operating length.
6. Close: update the headroom row with the new current value, and record the outcome, including misses, in the owner's CLAIMS file.

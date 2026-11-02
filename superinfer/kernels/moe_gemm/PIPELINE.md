# One pipelined expert kernel per MoE layer (design, CPU-only, 2026-11-02)

Replaces `w13_ring → w13_act → w2_ring → w2_sum`, the shared-expert branch
(Humming W13 → `act_and_mul` → Humming W2) and the shared + routed add with one
launch per layer. Nothing is built. Labels follow
[verification-protocol.md](../../docs/verification-protocol.md): MEASURED (run,
artifact), MODEL (formula, inputs).

**Headroom row** ([optimization-rules.md](../../docs/optimization-rules.md) §2):
routed + shared MoE layers, verify forward. MEASURED run 27: the routed chain
(work + launch gaps) is 2754.1 µs/step, 68.85 µs/layer. The block streams
112.5 MB per layer at D = 22 (MODEL), so it runs at 1.63 TB/s, 40% of 4.04 and
2.47× its bytes floor. Nothing faster has been demonstrated, so the verdict is
**PROTOTYPE-ONLY**. The next step is the cheapest harness test (§5).

**Summary.**

- Frozen MODEL interval for the saving: **[−722, −1167] µs/step**, with the
  kernel at **[40.9, 52.0] µs/layer** at D = 22 (DAG, §3). The rough
  −1.1 ms/step ceiling sits near U, not in the middle.
- Two conditions are required, not optional:
    - the shared expert is folded in;
    - the kernel leaves room on every SM for `mhc_pre_big_fuse` (requirement
      R1, §1.2).
- If either fails, the DAG gives −66 to −548 µs/step, and the real figure is
  worse, because the DAG cannot model residency.
- The run 18 fused-layer NO-GO is the closest prior attempt. Anchored on its
  measured merged-stream span, the design is worth −430 µs/step.

## 1. Mechanism

### 1.1 Work units and dependencies

Per rank (TP4): hidden 5120, per-rank intermediate 576, top-6, 6 rows. Weights
are read in place in Humming's layouts, as today.

| Unit (claim) | Bytes | Count at D = 22 | MODEL µs on one SM at 25.2 GB/s |
| --- | ---: | ---: | ---: |
| Routed W13: (expert, pair p = gate block p + up block p+9, K chunk of 512) | 34,816 | 22 × 9 × 10 = 1,980 | 1.38 |
| Routed W2: (expert, 2 output blocks of 64, full K 576) + h_e 9,216 from L2 | 39,168 | 22 × 40 = 880 (last 2 experts: single blocks) | 1.55 |
| Shared W13 (MXFP8): (pair, K chunk of 256) | 33,792 | 9 × 20 = 180 | 1.34 |
| Shared W2 (MXFP8): (1 output block, full K 576) | 38,016 | 80 | 1.51 |

There are about 3,120 claims per layer, about 24 per CTA. The 25.2 GB/s per
SM is 3.32 TB/s ÷ 132. Dependencies are per expert or per block, never grid-wide:

- **W13 partial → act.** The 10 K-chunk tiles of (e, p) each store one fp32
  partial (128 rows × 8 token slots, 4 KB) and then increment `cnt13[e][p]`
  with a release. The tile that completes the count hands (e, p) to its CTA's
  finisher warp. That warp sums the 10 partials in chunk order, applies the
  clamped SiLU exactly as `w13_act` does, writes h for 64 rows × 6 tokens,
  fences, and increments `h_ready[e]`.
- **h → W2.** A W2 claim for expert e loads its weights at once, since they do
  not depend on h. Only the 9.2 KB h_e copy waits for `h_ready[e] == 9`.
- **W2 → combine.** Each W2 claim computes full-K outputs for its blocks
  directly, so W2 has no split-K partials. It stores y_e[nb] as bf16, the
  rounding `w2_sum` already applies, then increments `cnt2[nb]`.
    - The claim that brings `cnt2[nb]` to D + 1 (routed plus shared) hands nb
      to its finisher warp.
    - The finisher computes `bf16(fp32(bf16(Σ_k w[t,k]·y_{e(t,k)}[t])) +
      fp32(y_shared[t]))`, in top-k order. That matches `w2_sum` plus today's
      bf16 add.

### 1.2 CTA layout, registers, shared memory and the residency room (R1)

One CTA per SM, 132 CTAs, persistent for **one layer only**. Run 19's
cross-layer resident ring was the failed variant (§2). Each CTA has 3
warpgroups, 384 threads, `__launch_bounds__(384, 1)`, and launches at 152
registers.

| Warpgroup | `setmaxnreg` | Role |
| --- | ---: | --- |
| WG0 (dec) | 56 | warp 0: claims tiles (one `atomicAdd` per claim, one claim ahead) and issues the weight and scale bulk copies (TMA tensor maps; 1-D `cp.async.bulk` per 512 B lane chunk as a fallback); warp 1: x once, h copies after their `ld.acquire` poll; warps 2–3: act and combine finishers fed from a shared-memory mailbox |
| WG1, WG2 (inc) | 200 | consumers: wait on a slot's mbarrier, dequant + `mma.sync` through the existing `tile_group` / `e8m0x8_to_float` (same per-group arithmetic as today), K split over 8 warps, padded shared-memory reduction, one partial or y store per claim |

Registers: 128 × 56 + 256 × 200 = 58,368 = 384 × 152.

Shared memory (MODEL, ≤ 225 KB):

- x as B fragments: 61,440 B, staged once;
- tile ring: 140 KB in flight per SM (today 2 × 7–8 stages × 16 warps ≈ 143 KB);
- K-reduction scratch: 16 KB;
- h_e cache: 9.2 KB;
- mbarriers and the mailbox.

**R1: room for `mhc_pre_big_fuse`.**

- The MoE-side `S` branch (16-CTA tf32 prenorm GEMM → `mhc_pre_big_fuse`) runs
  inside this window, and the next boundary waits on it.
- MEASURED run 27 CUPTI attributes:
    - big_fuse: grid 6 × 96 threads, 56 registers (5,376 per CTA), 96 B of
      shared memory;
    - prenorm: 16 × 256 threads × 255 registers, 232,448 B, i.e. a whole SM.
- Today's ring leaves 20,480 registers per SM, so big_fuse fits beside it.
- This kernel leaves 65,536 − 58,368 = 7,168 registers, 1,664 thread slots
  and 3,072 B of shared memory (2,048 B after our CTA's 1 KB reserve). That
  fits one big_fuse CTA per SM, which needs 96 B + 1 KB (MODEL).
- DAG MODEL if big_fuse cannot fit and runs after the kernel instead: L falls
  from −722 to −66 µs/step, U from −1167 to −512.
- R1 is therefore gated in the harness by measurement, not by this
  arithmetic.
- Every kernel launched here uses the MaxShared carveout. A big_fuse or
  prenorm CTA that lands first only delays our CTA on that SM. The dynamic
  queue absorbs late-starting CTAs.

### 1.3 Queue order, the dynamic tail and deadlock freedom

One global claim counter walks a fixed, topologically sorted list:

1. shared W13: route-independent; it streams while each CTA reads the top-k
   ids and builds the expert list;
2. routed W13 for e0 … e2;
3. then, interleaved by bytes, W13 for e_k and W2 for e_{k−3} (the lag is 3
   experts);
4. shared W2 claims, kept as end-of-stream filler;
5. the last experts' W2, at single-block granularity.

- Lag (MODEL): h_e is ready about 1.4 µs (tile) + ~1–2 µs (counter, finisher,
  fence) after its last W13 claim. The queue covers about 1.6 µs of full-GPU
  work per expert, so lag 3 leaves 1.5–2 µs of slack. The prototype sweeps lag
  {2, 3, 4}.
- **Dynamic, but bookkept per claim.** Run 14's dynamic prototype did
  bookkeeping per item in the consumer loop and lost 14–26 µs. Here there is
  one producer atomic per 34–39 KB claim (about 24 per SM per layer),
  prefetched one claim ahead. Consumer loops carry no bookkeeping. A slow or
  late SM simply takes fewer claims.
- **Deadlock-free regardless of residency.** Every wait is on items earlier in
  the list, and those have already been claimed by running CTAs. Claimed items
  wait only on earlier items again, so progress holds by induction even with a
  single resident CTA.
    - There is no grid barrier, no cooperative launch, and no wait on another
      kernel's CTAs.
    - Consumers wait in hardware on mbarriers. Polling happens only on WG0's
      warp 1, with nanosleep backoff. So spinners do not steal the consumers'
      issue slots (the early-W2 lesson).
- **Epochs instead of memsets.** Counters are monotonic. Targets are
  `expected × (seq + 1)`, and the last exiting CTA (done counter = 132)
  advances `seq`. Graph replays need no clean-up node.

### 1.4 Act, the in-rank sum and the TP4 sum

- **Act:** inside, on finisher warps (§1.1). There is no `w13_act` kernel, no
  act CTAs and no act tail.
- **In-rank top-k sum** (today's `w2_sum`, 4.48 µs MEASURED): inside, as 80
  combine finishers, each fired by its block's last W2 claim. The shared output
  is added in the same place, which removes the add kernel (1.54 µs).
- **TP4 cross-rank sum:**
    - It stays in the AllReduce + mHC boundary (`kernel_cutlass_kernel_vllmmode_24`
      publish → `_25` collect). The kernel's output is the rank partial that
      the boundary consumes today, bf16 [6, 5120].
    - Option P4, owned by si-moe: the combine finisher pushes its 6 × 64 slice
      into the one-shot Lamport buffers itself. This is the 10-30 contract:
      `multimem.st`, −0 sanitize, stage word written last. It removes the
      publish launch. DAG: an extra −62 µs/step, not counted in [L, U].
    - The collect is never moved inside. A cross-GPU wait in a persistent
      kernel would put rank skew on spinning CTAs.

### 1.5 Shared expert

- Folded in as route-independent claims (§1.3). The MXFP8 decode is a separate
  templated consumer loop, `consume<kFp8>`. The branch is per claim, outside
  the K loop. The routed `consume<kFp4>` SASS must be byte-identical with and
  without the FP8 path compiled in.
- The shared act finisher issues all of its chunk partials together; the run 19
  fold summed its two halves serially.
- Why the fold is required:
    - a 1-CTA/SM kernel at about 225 KB cannot co-reside with Humming's shared
      W13 CTAs (132 × 640 × 96 regs, 152,576 B; MEASURED run 27);
    - an unfolded shared branch would either delay our CTAs, as with today's A2
      stall, or serialize behind them, as `shared-after-w13` did in run 20.
- The DAG no-fold rows (−548 / −878) are therefore optimistic.

### 1.6 Launch and numerics

- Launched as the PDL dependent of `_dsv4_topk_kernel`. Before
  `griddepcontrol.wait`, only weight-only work may run: barrier init,
  tensor-map prefetch and shared W13 bulk copies. x can still be in flight from
  the boundary, because the gate GEMM itself starts early (λ −0.86 µs).
- Run 27 shows topk's dependent starting +0.64 µs after topk ends, so no
  early-start credit is assumed.
- Partials, h and y live in fixed slots and are summed in fixed order, whichever
  CTA produced them. Outputs are therefore bitwise reproducible across replays
  despite the dynamic claims.
- They are **not** bitwise equal to the ring: W2's K summation order and the
  shared decode differ. The gate is the N2 ruling: error vs the FP32 oracle
  ≤ min(0.01, 1.10 × the baseline's oracle error).
- Memory order: partials and h use a generic store → `fence.acq_rel.gpu` →
  `red.release` handoff; the reader does `ld.acquire` and then
  `fence.proxy.async.global` before the bulk copy of h.

## 2. Why the earlier failures do not repeat

| Earlier failure (MEASURED) | Cause | What this design changes | Residual risk, and the reading that checks it |
| --- | --- | --- | --- |
| Run 18 fused-layer NO-GO: merged W13→W2 stream 52.0 vs 55.3 µs/layer, **tail 9.9 µs**, steady 3.09 TB/s, whole kernel 2.36 TB/s | Static even per-warp ranges: the per-SM rate spread (max/min 1.25–1.62, uncorrelated across launches) accumulated over both phases. The coop router lost too (11.5 vs 9.85). | Claims are dynamic per 34–39 KB tile, so a slow SM takes fewer claims. Single-block claims at the end bound the tail at about one claim (1.5 µs × the slow factor) plus a finisher. The router stays stock. | Tail > 3 µs. Read the last-CTA-end minus median-CTA-end stamp, and the time from the last W13 claim to kernel end. |
| Run 19 resident ring **+23.6 µs** (59.6 → 83.2, smem-matched); streaming phases were not slower | Grid barriers between the four phases: each drained to the slowest SM, then refilled | No grid barrier. Dependencies are per (e, p), per expert and per block, and weights prefetch across them. One layer per launch. | Dependency stalls. Read the consumer mbarrier wait time on h claims (≤ 5% of consumer time) and h_ready lag per expert. |
| Run 23 early-W2 **−16.3 µs/layer**: act CTAs (576 × 80 regs) kept W2 CTAs from becoming resident under PDL; co-residency was computed, not measured | Three kernels needed each other's SMs | One kernel. The act runs on resident finisher warps, so no CTA ever waits for another kernel's CTAs to exit. The only co-runner is big_fuse (R1), and that is measured. | R1. Read big_fuse CUPTI start vs kernel end, and X with vs without `S`. |
| Run 19 shared fold +1.2 µs, routed ring 58.5 → 72.0 (SASS 1.6–1.8×); the 4070 showed +1.7% | Per-item branches in the inner loop; act halves serial | Branch per claim; templated loops; routed SASS byte-identical gate; act halves issued together | Read the sm_90a SASS diff and instructions per K group. |
| 4070 vs H200 inversions (stream/v1 0.90 vs 1.03; select fix −9..−16 vs +7; fold +1.7% vs +23%) | Different SM count, L2, issue limits; the 4070 cannot host 102,960 B CTAs | Nothing is ranked or timed on the 4070. The kernel needs sm_90a: bulk copies with mbarrier tx counts, `setmaxnreg`, ~225 KB of shared memory. The 4070 runs only a portable `Loader<kCpAsync>` build of the same queue, flags, epochs and mutants, for function. Speed comes from H200 stamps and NCU only. | none for ranking; functional coverage of the TMA path exists only on H200 |

**What is new, and therefore untested:** dynamic per-claim scheduling with
fixed-slot reductions, and bulk-copy producers. Their costs are priced into L
(tail 3, issue 3, `S` residency 1 µs). The run 18 anchor (−430 µs/step) is the
outcome if the dynamic tail does nothing.

## 3. Frozen MODEL [L, U]

MEASURED inputs:

- run 29a recorded-route slopes: W13 0.943 µs/expert (3.32 TB/s), W2 0.653 (2.40 TB/s);
- run 30 S1 kernel fixed cost: 6.047 µs;
- run 27 trace and topology: routed chain 68.85 µs/layer;
- coordinator-supplied chain: 70.9 µs at D = 22 (harness).

Bytes (MODEL, shapes plus one e8m0 per 32):

- W13: 3.133 MB per expert;
- W2: 1.567 MB per expert;
- shared: 6.083 + 3.041 MB, MXFP8.

```text
U: X = 6.047 + (D·(W13B + W2B) + SharedB) / 3.323 TB/s + tail 1.0
L: X = 6.047 + D·(0.943 + 0.653) + SharedB / 2.399 TB/s + tail 3 + issue 3 + S residency 1
```

| | X at D = 22 (harness) | X at D̄ 22.48 (serving) | Saving vs 70.9 / 68.85 | DAG step delta, fold, R1 held |
| --- | ---: | ---: | ---: | ---: |
| U | 40.9 | 41.6 | 30.0 / 27.3 µs/layer | **−1167** (p10/p90 −1169/−1166) |
| L | 52.0 | 52.7 | 18.9 / 16.1 µs/layer | **−722** (−724/−720) |
| G3 anchor (run 18 merged span + shared + act) | 59.3 | 60.0 | | −430 |

- The DAG cut is a per-instance offset (68.85 − X), so each layer's route-size
  variation is kept. A fixed X per layer gives −771 / −1216 instead.
- In-kernel publish (P4) adds about −62. Not counted.
- The bar: −170 µs/step is reached at X = 66.5 µs/layer with the fold. The fold
  also removes the add and the shared branch's launches.
- The cap: without the fold, the routed path is capped at −1025 µs/step (the
  shared branch becomes critical).
- Check of the coordinator's −1.1 ms:
    - chain-linear 40 × (68.85 − 41.6) = −1090, and the DAG gives −1167 at U;
    - so −1.1 ms is the U end, and plan with L, −722;
    - central X ≈ 47 (−950) is not a prediction.
- DAG limits: no co-residency, cache or contention model. It cannot credit the
  removed Humming contention (serving ≤ 3.6 µs/layer, #46), nor charge R1. Both
  are measured in §5.
- No e2e claim. Tok/s: not run e2e; defaults 464.2 real trace (run 29).

Reproduce:

```sh
cd superinfer/bench/dag_sim
/data/tmp/si-gemm-run/imgpy pipeline_whatif.py   # numpy + regex; output in pipeline_whatif.txt
```

## 4. Nsight Compute: what confirms or kills it

Profile the A1 kernel and A0's kernels with `--cache-control all` and
`--clock-control none` (rates at real clocks), and `--graph-profiling node`.
NCU serializes kernels, so it cannot show co-residency. That comes from stamps
(§5).

| Principle | Metric | Confirms | Kills or iterates |
| --- | --- | --- | --- |
| Residency (3.4) | `launch__registers_per_thread`, `launch__shared_mem_per_block_{static,dynamic}`, `launch__occupancy_limit_{registers,shared_mem,warps}`, `launch__waves_per_multiprocessor`, `sm__ctas_launched.sum` | 152 regs, ≤ 225 KB, limit 1 CTA/SM, waves 1.0, 132 CTAs | > 1 wave or a resource above the frozen gate (INVALID until fixed) |
| Bytes (3.1) | `dram__bytes_read.sum` vs MODEL logical 112.5 MB at D = 22; `dram__bytes_write.sum` | ≤ 1.02× logical | > 1.10× (re-reads or pad) |
| Bandwidth | `dram__bytes_read.sum.per_second`, `dram__throughput.avg.pct_of_peak_sustained_elapsed` | whole kernel ≥ 2.16 TB/s (112.5 / 52.0) | < 1.88 TB/s (X > 60, the run 18 anchor) |
| L2 (3.2) | `lts__t_sector_hit_rate.pct`; `lts__t_sectors_op_read.sum` × 32 − DRAM bytes | L2-hit traffic ≈ MODEL 32 MB (partials 15.8, h 8.1, x 8.1) | ≫ MODEL, i.e. thrash; hit rate near 0 on partials or h |
| Bank conflicts (3.3) | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum` | 0 in consumer loops; small in the reduction | conflicts in the inner loop |
| Issue (3.5) | `smsp__inst_executed.sum` ÷ weight KB per claim type; `smsp__issue_active.avg.pct_of_peak_sustained_active` | routed W13 ≤ today's 181 instructions per 1.25 KB K group; issue ≤ 70% | issue > 85% (issue-bound), or W2 / FP8 > 1.2× W13 per KB |
| Stalls | `smsp__pcsamp_warps_issue_stalled_{long_scoreboard,barrier,membar,sleeping,lg_throttle,mio_throttle,math_pipe_throttle,no_instructions}` | consumers dominated by mbarrier wait while DRAM ≥ 2.16 TB/s; `lg_throttle` ≈ 0 in consumers | `membar` (finisher fences) or `sleeping` (polls) ≥ 10% of consumer samples; `long_scoreboard` with DRAM below target means too few bytes in flight |
| Spills | `l1tex__data_pipe_lsu_wavefronts_mem_local.sum`, SASS STL/LDL | 0 | any |

Today's baseline for the issue row:

- MEASURED, offline SASS of main's sm_90a 8/7/2 build: the `w13_ring<int, 8>`
  streaming loop is 300 instructions; its hot path, without the seek and
  partial-store blocks (each once per 40 groups), is about 181 per warp per K
  group (1,280 B: 8 HMMA, 3 LDGSTS).
- MODEL: at 3.32 TB/s that is 45–56% of SM issue capacity at 1.98–1.6 GHz.
- So today's rate is not plainly issue-bound, and the design's gain is
  structural rather than a faster inner loop.

NCU is blocked on Vast (no profiler counters in containers). It needs either a
VM with GPU passthrough and root, where the guest owns the driver, or a host
with `NVreg_RestrictProfilingToAdminUsers=0`. Verify that with
`ncu --query-metrics` and a one-kernel probe in the first minute. Candidate H200
VMs (AWS p5e, GCP A3 Ultra, Azure ND H200 v5, Lambda) have not been checked for
this.

## 5. Cheapest H200 prototype test (P0)

**Build:** the kernel as in §1, routed MXFP4 plus a **shared stand-in**: two
route-independent MXFP4 experts, placed first in the queue. The real MXFP8
decode is P1.

- The stand-in keeps the shared **bytes**: 2 × 4.700 = 9.40 MB against the real
  9.12 MB, +0.28 MB.
- It does not keep the decode. MXFP4 decodes two values per byte, MXFP8 one,
  so the FP8 path's issue cost per byte is unknown and is measured in P1.
- P0 is graded against its own frozen band at D = 22, computed with the §3
  formulas and 24 MXFP4 experts:
    - U = 6.047 + 24 × (0.943 + 0.4715) + 1 = **41.0**;
    - L = 6.047 + 24 × 1.596 + 7 = **51.4**.
- The real-fold band [40.9, 52.0] is graded in P1.
- Lag is a parameter.

CPU first:

- **The 4070 is for correctness only, never timing.** It runs a reduced-tile
  build of the same scheduler, flags, epochs, finishers and consumer loop.
    - Two differences besides tile size are unavoidable: sm_89 has no
      `cp.async.bulk` and no `setmaxnreg`. So the loader template uses
      `cp.async` there, and the register split is compiled out.
    - The mutants and the oracle run there.
- An offline sm_90a build must pass the resource and SASS gates below before
  any pack.

**Pack interface** (as runs 30–34):

- one root; `run.sh --dry-run`;
- private site-packages with alignment checked;
- the runtime resource gate runs first, before any timing;
- raw stamps are kept;
- `PULL_SHA256SUMS` is written last.

**Fixture**, reusing the run 31 B / si-moe n1-phase harness pieces:

- recorded D = 22 top-6 routes (`routes-d22.json`, E = 64) and seeded
  synthetic weights in Humming layout;
- real-shape MXFP8 shared weights (`dense_gemm_bench.make_weight` /
  `build_humming`) for A0;
- a 40-layer captured graph;
- a 256 MB read flush outside the graph before every replay;
- the **real `S` co-runners**: tf32 prenorm GEMM + `mhc_pre_big_fuse`, forked
  on a side stream at layer input as in serving.

| Arm | Graph per layer |
| --- | --- |
| A0 | route producer → `w13_ring → w13_act → w2_ring → w2_sum`, + Humming shared branch forked at layer input, + add, + `S` |
| A1 | route producer → pipelined kernel, + `S` |
| A1-noS | A1 without `S` (R1 control) |
| A1-probe | A1 with big_fuse replaced by the stamped resource-equivalent probe |
| A1-static | A1 with a static per-CTA tile list (no queue atomics); CLAIMS record 6 addendum |

Interleave A0 / A1 / A1-noS / A1-probe / A1-static cyclically and reversed over 20 complete rounds.

**Raw evidence**, every layer, not just the last:

- per CTA: start, end and SM id;
- per claim: index, kind, consume start and end;
- per expert: h_ready time; per output block: combine time;
- full Chrome traces with launch attributes;
- `cudaFuncGetAttributes` and the occupancy API logged on the node;
- the node-built binary and `cuobjdump -res-usage`.

CUPTI and globaltimer are never subtracted across epochs.

**R1 co-residency proof.** big_fuse is vLLM's tilelang kernel, so it cannot be
stamped. The test uses two readings:

1. **Resources:** arm A1-probe replaces big_fuse with a resource-equivalent
   probe:
    - same shape: 6 CTAs × 96 threads, `__maxnreg__(56)`, 96 B static shared,
      default carveout;
    - it stamps SM id, start and end on globaltimer and busy-waits for
      big_fuse's 12 µs.
    - R1 holds if, in ≥ 95% of layers, each probe CTA starts while our CTA on
      the same SM id is running. That is one clock, so the comparison is valid.
2. **Timing:** in A1, the real big_fuse's CUPTI end precedes the kernel's CUPTI
   end in ≥ 95% of layers.

Both must hold. The probe proves room, and CUPTI proves the real kernel used
it.

**Resource gate**, frozen; a mismatch makes the run INVALID:

- 384 threads, 152 launch registers, STACK 0, LOCAL 0;
- static + dynamic shared ≤ 230,400 B;
- MaxShared carveout; 1 CTA/SM;
- ≥ 5,376 registers and ≥ 1 KB of shared memory left per SM;
- the routed consumer loop has no LDGSTS and ≤ 181 instructions per K group
  (sm_90a SASS).

**Correctness:**

- per-layer clamped inputs at layers 0, 20 and 39 (chained random layers
  amplify about 20× per layer): error vs the FP32 oracle ≤ min(0.01, 1.10 ×
  A0's);
- 20/20 replays bitwise identical;
- mutants must be caught: finisher without its fence (delayed-finisher
  variant), W2 without the h wait, epoch not advanced (watchdog), expected
  count − 1.

**Pass rule**, frozen before data. X = A1's CUPTI route-producer end → kernel
end, median over layers × replays.

- **HIT:** X ∈ [41.0, 51.4] µs (P0 stand-in band) and paired A0 − A1 > 0 in 20/20.
- **Secondary readings:**
    - end skew ≤ 3 µs;
    - h-wait ≤ 5% of consumer time;
    - big_fuse ends before the kernel in ≥ 95% of layers, and
      X(A1) − X(A1-noS) ≤ 2 µs (R1);
    - 132 SM ids.
- **MISS, continue only on the coordinator's ruling:** X outside the band and
  the paired saving ≥ 4.4 µs/layer.
- **KILL:**
    - paired saving < 4.4 µs/layer (the conservative 2% bar; the DAG bar with
      the fold is X ≤ 66.5);
    - R1 fails (either R1 reading below 95%);
    - any correctness failure.
- **INVALID:**
    - resource gate mismatch;
    - missing raw evidence;
    - A0 outside 70.9 ± 10%: report harness-only, no transfer.

**Cost.** One 1×H200 node. Build and two arms take about 10 minutes, with a
15-minute cap; the pack follows run 31's deadline-bounded launcher. NCU
(§4) runs on a separate provider. Effort to P0: 3–4 worker-days. P1 (real
MXFP8 decode + dock integration): +2–3. Serving marks, then e2e and the
accuracy gate, follow per optimization-rules §4.

## 6. Not claimed

- No kernel, no measurement and no e2e result exists for this design. All
  savings are MODEL.
- Untested: the dynamic-claim tail, bulk-copy producer rates, FP8 decode cost,
  R1 residency, and the PDL early start (none credited).
- The DAG cannot model co-residency or contention. The serving shared-W13
  contention removed by the fold (≤ 3.6 µs/layer) is not credited, and R1 is
  charged only as a sensitivity.

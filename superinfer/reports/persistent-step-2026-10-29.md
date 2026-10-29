# Persistent decode step for V4.1-Flash: design note (no code)

This note is about the "extreme" path. One persistent kernel per rank would run
the whole b1 DSpark k5 step (verify, accept, draft), loop over steps without
returning to the host, and stream later weights on chip while the dependent
chains run. Setup: 4×H200 TP4, batch 1.

Labels: MEASURED numbers come from files. MODEL numbers come from the scripts in
[`data/persistent-step-2026-10-29/`](data/persistent-step-2026-10-29/), which
reuse #470's [`floor_model.py`](data/h200-floor-2026-10-29/floor_model.py)
byte table and latency terms unchanged.

## Summary

- **The overlap floor is about 2.46 ms, not about 2.0 ms** (MODEL,
  `overlap.txt`, 156K context).
    - max(bytes 2.01, latency 1.17 ms) would need the routed-expert reads to
    overlap the dependency chain.
    - They cannot. Top-k → experts → combine → all-reduce → next layer is one
    chain, and the 4.46 GB of dependent reads (routed experts, plus the
    compressed-KV gathers after the indexer) take 1103.2 µs.
    - Lower bound: latency + dependent bytes = 2272.8 µs.
    - Simulated step:
        - no prefetch: 2662.9 µs;
        - 16 MB on-chip buffer: 2485.9 µs;
        - 50 MB (all of L2): 2463.8 µs;
        - unbounded: 2255.9 µs.
- **L2 capacity does not bind; the gaps are short.** One boundary is 4.82 µs,
  so about 19.5 MB of idle HBM. Most of the gain is there by 8–16 MB
  (2524.0 / 2485.9 µs).
- **Persistence on top of #470's per-window floor is worth about 0.14 ms**:
  2608.0 → 2463.8 µs, 6% (MODEL, `arithmetic.txt`).
    - The larger device-loop win comes from removing the eager and inter-graph
    time: 619.1 µs/step MEASURED (6c) against an 87.7 µs floor.
    - The whole-step graph of `superinfer/spec_graph/DESIGN.md` §3 already
    captures that, without a persistent kernel.
- **Guessing experts does not open a path below 2.27 ms.**
    - The next verify window's experts are in the previous window's set 43.7%
    of the time, per layer (MEASURED on the dspark4 reference routes,
    disjoint windows).
    - Prefetching the whole previous set would read 2319 MB per step to no
    use. That is 574 µs of HBM time, against 245.5 µs of idle HBM in the
    unbounded case.
- **Recommendation.** Stage it.
    - Do the whole-step graph first.
    - Do cross-launch L2 prefetch with today's kernels second (M1 below).
    - Leave the persistent kernel last. It only adds the in-step launch gaps
    (≤ 49 µs/step on the MoE side, `kernels/moe_layer/LAYER_PATH.md`).
    - Today's 3.83× is inside the kernels, and persistence does not touch it.

## 1. Overlap floor (MODEL, `overlap.py`)

**Phases.** The step is 268 phases in execution order:

- for each of the 40 target layers: attention, boundary, gate + top-k,
  experts, combine (plus the Engram gather on layers 0 and 13), boundary;
- target head;
- accept;
- 3 draft layers;
- draft head;
- 5 Markov positions.

Each phase has three terms:

- dependency latency (#470's hand-off 1.0 µs, attention chain 12 µs,
  all-reduce 2.82 µs);
- prefetchable bytes;
- bytes it can only read after it starts.

**Timing.** A phase lasts max(latency, unbuffered bytes / BW). The gate phase
is serial: gate GEMV, then hand-offs. Idle HBM time in a phase reads later
phases' prefetchable bytes in order, into a buffer of capacity C. Three steps
run back to back so that the next step's weights can load during the Markov
loop, and the last step is reported. BW is 4.041 TB/s (#470: head GEMV).

**What can be prefetched, per step** (MB/rank, `overlap.txt`):

| phase kind | prefetchable | dependent | why |
| --- | ---: | ---: | --- |
| attention (40) | 1767.1 | 68.2 | weights, SWA KV and index keys are known in advance; the top-k KV rows are not, since they follow the indexer |
| gate + top-k | 157.4 | 0 | router gate weights |
| experts | 432.9 | 4136.1 | shared expert and mHC `fn` are known; the routed experts follow top-k |
| combine (Engram) | 78.9 | 0 | Engram `wkv` |
| target head, draft head | 331.0 each | 0 | |
| draft attention / experts | 200.6 / 32.5 | 0 / 253.8 | |
| Markov × 5 | 66.2 each | 0 | |

**L2.** H200's L2 is 50 MiB: `humming_config.py`'s fake-H200 properties, from
the datasheet, not measured here. One attention layer's prefetchable set,
1767.1 / 40 MB, is about the size of all of L2. That does not matter, because a
phase only needs the part its predecessor's idle time can carry.

**Buffer sweep.** At 156K (`overlap.txt`); 4K is the same within 10 µs:

| buffer | step µs | tok/s at AL 3.51 |
| --- | ---: | ---: |
| 0 | 2662.9 | 1318 |
| 8 MB | 2524.0 | 1391 |
| 16 MB | 2485.9 | 1412 |
| 25 MB (one L2 half) | 2477.0 | 1417 |
| 50 MB (L2) | 2463.8 | 1425 |
| unbounded | 2255.9 | 1556 |

C = 0 comes out 55 µs above #470's 2608.0 because here the shared expert reads
serially with the routed experts. #470 lets it overlap.

**Sensitivity.** From `overlap-sensitivity.txt`, at 16 MB / 50 MB:

| case | 16 MB | 50 MB |
| --- | ---: | ---: |
| hand-off 1.5 µs, chain 15 µs | 2794.9 | 2775.8 |
| 4.8 TB/s | 2269.2 | 2252.4 |
| D = 28 | 2765.1 | 2742.9 |

**Expert prediction** (`expert_reuse.txt`). The next window's experts that are
already in the previous window's set, per layer:

- 0.437 for disjoint 6-token windows;
- 0.405 at 12 tokens apart, the popularity baseline.

Shift 4 gives 0.607, but it shares two tokens. In real verify steps those
positions held rejected drafts, so 0.437 is the relevant figure. Even if all
245.5 µs of idle HBM went to prefetching the previous set, at most about
0.437 × 245.5 ≈ 107 µs would come off the chain (MODEL, `arithmetic.txt`).
This is not a lever at b1.

## 2. Device-side step loop

**What runs between two verify forwards today.** 6c, MEASURED,
`j8/prof-6c/step.txt`:

- GPU per step: verify graph 8516.2 µs, draft graph 851.5 µs, 334.8 µs of
  eager kernels, GPU idle 628.4 µs.
- The eager kernels:
    - target head `nvjet` 81.9;
    - `humming` 35.0;
    - `_resample` 31.7;
    - `_prepare_dflash_inputs` 27.5;
    - elementwise 22.8;
    - `_compute_local_logits_stats` 21.6;
    - NCCL AllGather 15.9;
    - `_compute_swa_indices_and_lens` 15.0;
    - `_gather_block_tables` 11.6;
    - others.
- The host is 6.7–7.1 ms ahead of the GPU (`h200-runs-2026-10-29.md`, job 8),
  so its work is hidden today. Its own per-step cost on H200 has not been
  measured. It becomes the bound once the GPU step falls below it. On GB300,
  upstream found the host loop busy 4.95 of a 5.37 ms step until the metadata
  builds were graphed (`kernels/attn_layer/DESIGN.md` §4.6).

**The host's per-step work in MRV2:**

1. EngineCore schedules: KV block allocation, spec-token accounting, stop
   checks.
2. `SchedulerOutput` is broadcast to the 4 TP workers.
3. `execute_model` (`vllm/v1/worker/gpu/model_runner.py:1722`) updates request
   state and appends block tables (H2D).
4. `prepare_inputs` (`:1357`): NumPy `query_start_loc` and logits indices, H2D;
   positions and seq_lens on device.
5. `prepare_attn`: FlashMLA, indexer and SWA metadata.
6. Verify graph replay.
7. `sample_tokens`: rejection and resample.
8. The DSpark post-forward graph (#453/#465).
9. Async D2H of the sampled IDs → scheduler update → detokenize and stream.

**What moves to the device for b1.** `superinfer/spec_graph/DESIGN.md` §3
already specifies this, and this note does not redo it:

- §3.2 device state;
- §3.3 the captured body: target forward, head and rejection, device
  stop-and-commit, draft and Markov, next-target inputs, slots, SWA, indexer
  and compressor metadata;
- §3.4 a scheduler lease: KV, output records, readout, renewal, cancellation;
- §3.5 device stopping and TP agreement.

A persistent kernel changes only the vehicle: one launch loops over the
lease's steps instead of the host queueing that many graph replays. On top of
§3 it needs:

- A **device control word in mapped host memory**, polled once per step at a
  boundary: lease remaining, cancel, renewal epoch. All 4 ranks must take the
  same branch. Piggyback the decision on the step's first all-reduce, or have
  rank 0 publish it through the peer buffer. No rank may leave the loop alone.
- An **output ring the kernel writes into pinned mapped memory**, per §3.4
  readout, without a copy engine. The host acknowledges through the control
  word.
- **Block tables leased for the whole loop**, as in §3.4. The kernel never
  allocates.
- **A watchdog**: a step deadline after which every rank parks, and the host
  reports instead of hanging (see risks).

## 3. Staged path

| stage | what | from | gain (MODEL unless marked) | gate |
| --- | --- | --- | --- | --- |
| S0 | today: verify graph + draft graph + eager + post-forward graph | #453/#458/#465 | 9986.8 µs step (MEASURED, 6c) | — |
| S1 | whole-step graph with run-ahead | `spec_graph/DESIGN.md` §3 (si-spec) | up to 619.1 − 87.7 µs, the eager + inter-graph gap (`h200-floor` `budget.txt`) | step median from `step_timeline.py`, plus e2e b1 tok/s on the pinned agentx trace; in-process snapshot A/B bitwise; `VLLM_GPU_SYNC_CHECK=error` |
| S2 | per-sublayer launches near their floors | attention: si-attn's layer launch (#462, c1i-launch); MoE: si-moe's five-launch path (`LAYER_PATH.md`), si-gemm's dock (#460) as L3/L4, `AllReduceMHC` finalize/collect (#464) as L5/L6 | the 3.83× → 1.92× budget of #470 | each owner's floor ratio, e2e b1 tok/s |
| S3 | cross-launch L2 prefetch, no persistence | side-stream `cp.async.bulk.prefetch.L2` + PDL; si-moe's "cold vs warm gate" step 0 | 177 µs per step at a 16 MB buffer (2662.9 → 2485.9, at floor kernels) | M1 below |
| S4 | persistent step kernel | S2 kernels as device functions, phases with dependency counters, a producer warp group streaming weights, the device loop of §2 | in-step launch gaps (≤ 49 µs MoE side, LAYER_PATH.md) + the rest of S3 (2485.9 → 2463.8) + graph launch | e2e b1 tok/s; hang-free soak |

Notes on the stages:

- S1 removes the host from the dependency chain. Until S2 lands it gains
  nothing measurable from launch gaps: goal 2's post-forward graph gave
  315.3 against 315.2 tok/s e2e (`spec_graph/V41.md`).
- S3 uses the same prefetch as S4, without a megakernel. Most of the overlap
  gain is captured at S3.

**First prototype milestone, M1: L2 prefetch under the attention chain.**
1×H200, graph replay, cold-L2 protocol (96 MB memset before each timed launch).

- Run layer i's attention (si-attn's layer launch).
- A side stream prefetches layer i's router gate (3.93 MB), shared expert
  (8.85 MB) and FFN mHC `fn` (1.97 MB) into L2.
- Then run the stock gate GEMM, top-k and shared expert.

Gates:

1. The gate GEMM and shared expert drop toward their L2-warm times.
2. The attention launch slows by less than that saving.
3. Outputs are bitwise equal to the run without prefetch.
4. The net saving is at least 2.5 µs per layer (×40 = 100 µs, the 1% gate of a
   10 ms step).

If the net saving is below 1 µs, prefetch is not worth a persistent kernel's
complexity, and S4 waits until S2 is near its floors. M1 is a microbenchmark;
the serving gate stays e2e b1 tok/s.

## 4. Risks

- **The upside is small next to the kernel gap.** Persistence plus prefetch
  takes the per-window floor from 2608.0 to 2463.8 µs (−6%). Today's step is
  3.83× the floor, and that gap is inside the routed GEMMs, the attention and
  indexer kernels, and the boundaries.
- **Prior attempt.** The Mirage persistent megakernel on branch `old` ran
  4×H200 W4A8 at ITL p50 57.95 ms with TTFT 117.8 s (MEASURED,
  `old:docs/reports/artifacts/h200x4-20261027-run2/runs/full-argmaxfix-20261027T103803Z/out.txt`),
  against 3.173 ms ITL p50 for stock vLLM with DSpark (`spec_graph/V41.md`). Generic task kernels and a task runtime were
  far from the floors, and reaching that run took hang and argmax fixes.
- **Hangs.**
    - A persistent kernel needs every CTA co-resident.
    - A cross-rank wait inside the kernel turns one rank's fault into a hang on
    all four.
    - There is no host timeout inside a kernel. A device watchdog and a parking
    protocol are required.
- **L2 and HBM contention.**
    - Prefetch traffic queues in front of the chain's dependent loads: the
    KV gathers, Lamport polls and top-k reads. That raises the very hand-off
    latency it hides behind.
    - Prefetched lines can evict KV, activations or AR buffers.
    - H200 L2 has two halves with a far-side penalty.
    - Needs eviction hints (`evict_last` while pending, `evict_first` after use)
    and M1's slowdown check.
- **SM split.** Producer warps take issue slots and registers from
  latency-bound consumers. si-attn's launch is sized for the whole GPU.
- **Numerics.** Where kernels are unchanged, outputs must be bitwise equal to
  stock. Any reorganized reduction needs the noise-floor oracle. An e2e gsm8k
  accuracy check is required before any default-on.
- **Serving.** The §3 lease protocol carries the complexity of stop strings,
  cancellation latency, preemption and prefix-cache publication, and every
  fallback must drain cleanly.
- **Visibility.** nsys sees one kernel, so in-kernel stamps per phase are
  needed from day one.
- **Host becomes the bound.** Once the GPU step is under the host step, S1's
  run-ahead must hide it, and the host's H200 per-step cost is not measured.

## Not verified

- All floors are MODEL on #470's inputs (achieved BW 4.041 TB/s from one GEMV;
  si-attn's hand-off and chain).
- The H200 L2 size is the datasheet figure, as used by `humming_config.py`.
- The expert-reuse rate comes from the 10-28 dspark4 reference routes
  (`/data/tmp/dspark4/pull/x/ref-check/runs/accept-20261028T030118Z/routes.json`,
  6 prompts × 255 tokens, greedy text, not in the repo; the same file feeds
  #460's `route_d.py`). Serving routes were not checked.
- The simulator lets prefetch use all idle HBM time at full BW and ignores L2
  hit latency and contention.
- The host per-step cost on H200 is not measured.

# Run 27 topology: offline critical path (si-spec, 2026-11-01, no GPU)

Sources:
- `/data/tmp/run27/pull/out/out/topology-r26c/`: `ARTIFACT_SHA256SUMS` verified OK; `capture.nsys-rep` is 12.1 MB.
- `capture.sqlite` here: exported locally with nsys 2026.3.2, rc 0, 589,847 events.
- Analysis script: `/data/tmp/si-spec-cpath-offline/critical_path.py`, which uses the bundle's own `join_trace.join()`.
- Full output: `critical-path.json`.

## Is the trace complete? Yes (MEASURED)

- Profiling ran from 0 to 574.8 ms. CUPTI buffers flushed afterwards on all 4 ranks, about 39.5–40.5k events each.
- Every rank has 27 launches of each role graph:
  - target `exec_graph_id` 3086 has 871 kernels per launch; trace total 23,517 = 27 × 871;
  - post-forward 3176 has 174 kernels per launch; trace total 4,698 = 27 × 174.
- Graph ids and CUPTI node ids from the hook match the trace exactly:
  - target: 878 of 883 nodes joined (871 kernels, 5 memcpy, 2 memset);
  - post-forward: 190 of 193 nodes joined.
  - The unjoined nodes are event record/wait nodes (types 7 and 6), which leave no trace activity.
- Full-completion edges: 3 of about 106k observed edges start before their predecessor ends, by 32, 64 and 96 ns. 98% of kernel durations are multiples of 32 ns, so these are 1–3 timestamp ticks. `join_trace.py` treats any negative gap as fatal; the analysis tolerates up to 96 ns and counts them.
- The first launch on each rank is the first after `cudaProfilerStart` (10.9 ms on ranks 0–2, 7.3 ms on rank 3), so it is excluded. That leaves 104 launches per role.

All times below were MEASURED under `nsys --cuda-graph-trace=node`, using legacy software tracing because hardware tracing is unsupported on this node. Node-level tracing may inflate kernel times. Each kernel's time includes any cross-rank waiting inside it (Lamport flags, AllReduce/AllGather).

## Step (MEASURED, 4 ranks, launches 2–27)

| | median | min–max |
| --- | --- | --- |
| step period (target start → next target start) | 7.90 ms | 7.74–8.23 ms |
| target verify graph span | 6787.6 µs | 6594–7080 µs |
| post-forward graph span | 1116.0 µs | 1098–1133 µs |
| gaps target → post-forward, post-forward → next target | 7–8 µs, 6–7 µs | |

The GPU is busy back to back. The step is the target span plus the post-forward span plus about 14 µs of launch gaps. The profiled request had AL 3.02, 66 tokens (serve.log).

## Critical path

**Rule (an attribution, not a causal measurement).**
- Start from the last node to finish and walk backwards.
- At each node, move to the graph predecessor that ended latest. Both default and programmatic (PDL) edges count. Event nodes pass through at their predecessors' latest end.
- Each node on the chain is credited end(node) − end(binding predecessor).
- The credits sum exactly to the span (asserted for every launch).

**Target verify graph:**
- The chain has 626–627 of the 878 joined nodes (871 kernels, 5 memcpy, 2 memset), and 391–392 of its edges are PDL.
- Off-chain kernels are busy for 2738 µs per launch; that work is hidden behind the chain.
- Across 104 launches there are 9 distinct chains. The most common one appears in 59% of launches; the differences are near-tie branches.
- PDL edges: 167–172 of 611 dependents start before their primary ends. The median dependent starts 416 ns after the primary ends.

| Kernel (shortName) | chain credit µs/launch | share of span | on chain per launch |
| --- | --- | --- | --- |
| back_half_kernel (attention back half + mHC AR) | 2037.7 | 30.0% | 39.0 |
| w13_ring | 1650.3 | 24.3% | 39.9 |
| w2_ring | 653.9 | 9.6% | 39.9 |
| kernel_cutlass_kernel_vllmmode_25… | 375.8 | 5.5% | 77.0 |
| humming | 341.4 | 5.0% | 24.7 |
| w13_act | 284.9 | 4.2% | 39.9 |
| _dsv4_topk_kernel | 216.2 | 3.2% | 39.9 |
| w2_sum | 181.0 | 2.7% | 39.9 |
| kernel_cutlass_kernel_vllmmode_22… | 162.5 | 2.4% | 39.9 |
| kernel_cutlass_kernel_vllmmode_24… | 131.6 | 1.9% | 77.0 |
| vectorized_elementwise_kernel | 92.5 | 1.4% | 51.0 |
| ncclDevKernel_AllGather_RING_LL | 86.2 | 1.3% | 4.0 |

**Post-forward graph:**
- The chain has 181 of the 190 joined nodes (174 kernels, 11 memcpy, 5 memset).
- The chain is identical in all 104 launches.
- Off-chain busy time is 70.6 µs.

| Kernel | chain credit µs/launch | share |
| --- | --- | --- |
| nvjet_sm90_tst_256x8_64x6_2x1 (×2) | 167.5 | 15.0% |
| back_half_kernel (×3, draft layers) | 158.3 | 14.2% |
| nvjet_sm90_tst_128x8_64x12_2x1 (×5) | 121.7 | 10.9% |
| w13_act_kernel (×3) | 67.8 | 6.1% |
| humming (×4) | 66.9 | 6.0% |
| vectorized_elementwise_kernel (×38) | 61.9 | 5.6% |
| ncclDevKernel_AllGather_RING_LL (×2) | 44.9 | 4.0% |

## Not claimed

- No true slack and no recoverable time.
  - The `join_trace` dependency-only MODEL is blocked by design: event nodes are untraced, and PDL edges have no release milestone.
  - The chain says which kernels' time the span is made of. It does not say what would be saved if a kernel got faster: the next-latest branch may be only slightly shorter (off-chain busy time is 2.7 ms/launch).
- Credits include cross-rank waits inside kernels. This is one rank's chain per launch; no cross-rank critical path is claimed.
- The DOT files were not used. The JSON topology carries the same nodes and edges, and the DOT is kept for manual inspection.
- This is one request (AL 3.02, 66 tokens) under nsys node tracing. It is not end-to-end speed, and the step period is not a serving tok/s.

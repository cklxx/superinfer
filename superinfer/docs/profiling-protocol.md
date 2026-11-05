# Profiling protocol (H200, B base)

The order for every profiling node. A step that fails stops the run there.

1. **Check the machine first.** Release the node if any check fails.
   - Every GPU pair is NV18 (`nvidia-smi topo -m`).
   - The fabric state is `Completed` (`nvidia-smi -q`, Fabric).
   - Multicast works: a real `cuMulticastCreate` and `cuMulticastAddDevice` on every GPU, plus an NCCL NVLS all-reduce.
   - ncu is allowed: counters are readable (`RmProfilingAdminOnly` 0, or root with the capability).
   - Copy results off the node after every run, not only at the end.
2. **Unprofiled ABBA**, branches off vs on, with clock logging (`nvidia-smi` SM/mem clocks, power, throttle reasons at 1 Hz). Record real acceptance per draft position with the real sampler, not only the synthetic one.
3. **One light nsys trace**, ~300 steps at real context, for the critical path. Check the drafter share, the Engram fetch, and the rank-0 lag.
4. **Rank skew** from a separate stamped build. Calibrate the GPU timer offsets across ranks. Don't take timings from the stamped build.
5. **ncu at serving shapes with real routes**, `--clock-control none`: LowBatchMoE, DenseFp8Gemm, SmallDecode, CombineInvRope, IdxSelect2, indexer scoring, and the draft kernel.
6. **Before merging**: GSM8K, real acceptance, and a logprob check against stock.

Isolated ncu under locked clocks is not a step estimate. In runs 51/52, IdxSelect2's isolated 266→51 µs did not show in the per-step chunk gap ([run report](../reports/b-base-runs-2026-11-04.md)).

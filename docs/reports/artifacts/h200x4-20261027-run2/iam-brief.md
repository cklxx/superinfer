# 4xH200 run 2 (2026-10-27 17:21, instance 57942873): hang fixed, now an illegal memory access

Shared brief for every worker on it. The coordinator rents; workers make no vastai calls.

## Facts

### Node setup
- Same France host as run 1.
- Code from main 0d03775: teams fix #155, guard #156, allreduce trap #160, self-test #163.

### Results
- **NVSHMEM self-test PASS on the node:** `4 PEs, 40 teams, NVLS supported, max |err| 0 over 81 allreduces x 40 tiles`.
- **Full release (run f):**
  - `MPK: Rank0 is allocating 40 nvshmem teams`, then `[MPK INIT] Total tasks: 57010, Total events: 2208`, then `Finished Launching Persistent Kernel (Async)`.
  - It ran about 2 min at ~177 W, 100 % util, 2 % memory util. Run 1 sat at 125 W and 0 %.
  - Then all 4 ranks failed with `torch.AcceleratorError: CUDA error: an illegal memory access was encountered` at wire.py:1127 `self.stream.synchronize()`.
  - No `warmup 1/2` line. No allreduce trap line, but device printf may not flush.
- **Ladder on a795633 (H4 switches + watchdog, MPK_WATCHDOG_S=15), each rung a 4-rank run:**
  - rung c, `W4A8_DIAG_LAYERS=2` (hc on, NVSHMEM on): the same illegal memory access on all 4 ranks after ~3 min total, including load and compile. No WATCHDOG lines printed.
  - Rungs b (L2 hc off), a (L2 hc off, local allreduce, no NVSHMEM) and d (full + watchdog) are running. The coordinator will append their lines here.

### Logs on the desktop
`/data/tmp/four-run/pulled/run-f/`:
- `bench-eight-w4a8-20261027T094455585410Z-0d03775/`: rank-N.stdout with NVSHMEM_DEBUG=INFO, console.txt, plan.json, report.jsonl;
- `mpk-v41-*/task_graph_rankN.json` and `kernel_metadata_rankN.json`.

## Goal
Name the faulting task or tensor offline, so the node (still rented until ~19:20 CST) can run one confirming config. Report every finding to the coordinator at once, as a verdict line or file:line. Negative results count too.

## Owners
- **si-preflight:** event_audit and the task graphs.
  - Does any task's input/output offset or size exceed its buffer, given kernel_metadata (tensor sizes vs task tile offsets)?
  - Why did the watchdog print nothing in 3 min at 15 s?
- **si-manifest:** the NVSHMEM/allreduce side.
  - Symmetric-heap buffer sizes vs the 40 teams × tile offsets.
  - Argmax and its 32-col variant.
  - What differs between the self-test (passes) and the kernel's use.
- **si-engram:** the host side of a world-4 request.
  - Meta tensors, step/position buffers and the input-id/token buffers at world>1.
  - Prefill of 2048 tokens: any per-request buffer sized for world 1 or the 8-layer fixture.
- **si-world4:** plan the next on-node step given the ladder result.
  - E.g. compute-sanitizer on rung a, if a still faults. How do you wrap each rank under mpirun?
  - Smaller: LAYERS=1, a shorter prompt (BENCH prompt 16?).
  - Give exact env and commands.

## Update 18:30 (coordinator)

### Rungs b and a
- **Rung b** (L2, hc off, NVSHMEM on): illegal memory access on all 4 ranks.
- **Rung a** (L2, hc off, local allreduce): illegal memory access on 3 ranks.

### compute-sanitizer on the local config
L1, hc0, local allreduce, p16; logs in `/workspace/san/` on the node.
- Ranks 1–3: `Invalid __global__ write of size 4 at init_kernel+0xa20 in persistent_kernel.cuh:169` (`config.step[i] = 0`), `Address ... is out of bounds ... 339232257 bytes after the nearest allocation of size 65536`, from `init_request_resources <- init_persistent_kernel <- init_func`.
- Rank 0: clean.

### This is an artifact of the diagnostic switch
- wire.py (a795633, ~line 1375) passes `mpi_rank=0 if alone` under W4A8_DIAG_LOCAL_ALLREDUCE.
- The runtime then calls `cudaSetDevice(my_rank)` (persistent_kernel.cuh:1723), so ranks 1–3 launch on GPU 0 with pointers into their own GPU.
- So rung a and the local probes prove nothing about NVSHMEM. **"Not NVSHMEM" is NOT established.**

### Next on the node
- Node-local patch: `mpi_rank=shard.rank if shard is not None else 0`.
- Probes2 now: P1 sanitizer on local L1 p16 (fixed), P2 the same without sanitizer, P3 sanitizer on L1 hc0 with NVSHMEM (NVSHMEM_DISABLE_CUDA_VMM=1), P4 L1 hc0 NVSHMEM p16 with MPK_WATCHDOG_S=1.

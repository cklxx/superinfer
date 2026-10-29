# MoE peer protocol primitives

These are device helpers, a single-GPU simulation, and a physical TP4 test
harness. They are not the complete MoE layer or a validated multi-GPU
collective until the physical test has run. No serving path calls them.

`peer_protocol.cuh` defines dedicated two-slot payload/readiness views and
system-scope acquire/release epoch operations. Before writing epoch `e`, every
rank must have consumed `e-2`. Each writer fences its payload before the CTA
leader publishes readiness. After acquiring all peer tags, consumers add BF16
values in FP32 rank order and round once to BF16. Epochs start at one and must
not wrap; all storage starts with zero tags and stays alive across graph replay.
No flags are cleared between epochs.

The final persistent wrapper must synchronize **all payload-reading CTAs**
before its sole consumption-epoch publisher runs; the initial layer design
uses a grid-wide barrier. The simulator has one CTA per rank. The pipelined
physical test has one producer and one consumer CTA per rank, with only the
consumer reading peer payloads; its consumer block barrier therefore covers
all readers. This does not permit a block barrier when several CTAs read peers.

## Local check

Inside the pinned image, from the checkout, with a system-site-packages `.venv`:

```bash
export TMPDIR=/data/tmp
set -e
mkdir -p /data/tmp/moe-peer-build
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_90a -cubin \
  superinfer/kernels/moe_layer/peer_sim.cu \
  -o /data/tmp/moe-peer-build/peer_sim_sm90a.cubin
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_90a -ptx \
  superinfer/kernels/moe_layer/peer_sim.cu \
  -o /data/tmp/moe-peer-build/peer_sim_sm90a.ptx
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_89 --shared -Xcompiler=-fPIC \
  superinfer/kernels/moe_layer/peer_sim.cu \
  -o /data/tmp/moe-peer-build/peer_sim_sm89.so
.venv/bin/python -I superinfer/bench/moe_peer_protocol_check.py \
  --library /data/tmp/moe-peer-build/peer_sim_sm89.so
```

This builds only the standalone translation unit; it does not rebuild or
replace vLLM. CUDA 13.0 in the pinned image is the compiler. The `sm_90a` binary
is compile-only on the local SM89 GPU.

The check uses cooperative launch with a residency check: one resident CTA for
each of 2, 3 or 4 simulated ranks. It tests element counts 1, 257, 5120 and
245760, including tail tiles; 32 epochs across changed-input graph replays;
and an order-sensitive cancellation case. Payload starts poisoned with NaN.
Withholding a consumption acknowledgement must trigger the bounded simulator
timeout rather than permit parity-slot reuse. Expected final lines:

```text
NEGATIVE_CONTROL_PASS: withholding acknowledgement blocks parity reuse
SINGLE_GPU_SIM_ONLY: peer transport and system visibility NOT VERIFIED
```

The simulator's timeout/error channel and fault-injection argument are test
infrastructure, not a unilateral fallback policy for the future collective.
The timeout is measured in device clock ticks, not wall-clock time.

## Physical TP4 check

Functional PASS on 4xH200 NV18 (rental job 1b, #441). Its single-launch
timing is withdrawn: it measured cross-process launch skew, not the protocol.

`moe_peer_physical_check.py` uses a **dedicated FlashInfer `McastGPUBuffer` /
`SymmDeviceMemory` CUDA-VMM allocation**, the allocation mechanism used by the
pinned FlashInfer MNNVL one-shot collective. This is not PyTorch's separate
`torch.distributed._symmetric_memory` backend. Only unicast pointers are read;
multicast arithmetic would lose the explicit rank-order requirement. The
allocator requires multicast-capable topology even though arithmetic is unicast.
All pairwise native peer-atomic capabilities must pass before allocation.

Each real rank launches two resident CTAs: a producer can publish epoch `e+1`
while its consumer still holds `e`. The data-hazard probe first waits until all
consumers acquired `e`, then delays their payload reads while producers attempt
`e+2`. The correct guard holds those producers; a generated mutant replacing
`can_reuse_slot` with unconditional success must corrupt the data **without a
timeout**. This exercises a reachable overwrite hazard that the original
one-CTA lockstep simulation could not expose.

The normal path tests 1024 epochs at both 5120 and 245760 elements with changed
inputs, persistent flags, graph replay and bitwise rank-order cancellation.
Another fresh workspace withholds rank 0's acknowledgement and must report a
reuse-wait error. A second generated mutant removes system fences and release
stores; compiled PTX must reject it structurally. It is not executed: absence
of a runtime mismatch would not make a memory-order violation valid. The PTX
check is a necessary contract check, not a proof of every publication property.

The final timing measures one complete 5120-element BF16 epoch (producer plus
consumer CTAs), using 100 cold-L2 samples on every rank. It prints `MEASURED`
only after the physical correctness checks and saves raw per-rank samples.
This simple protocol harness is not an optimized layer all-reduce implementation.

Package on the workstation:

```bash
export TMPDIR=/data/tmp
bash superinfer/align/pack_overlay.sh HEAD /data/tmp/moe-peer-physical.tgz
```

On the four-H200 node, inside the pinned image, no repository required:

```bash
export TMPDIR=/data/tmp
set -e
STAGE=$(mktemp -d /data/tmp/moe-peer-stage.XXXXXX)
tar -xzf /data/tmp/moe-peer-physical.tgz -C "$STAGE"
# Use a fresh result directory. The outer deadline bounds the entire job.
timeout --signal=TERM --kill-after=10s 290s \
  bash "$STAGE/superinfer/bench/run_peer_physical.sh" /data/tmp/moe-peer-results
```

The wrapper creates a system-site-packages venv with `uv`, runs
`node_check.sh --overlay` and requires `ALIGN-NODE PASS`, then builds three
variants with pinned CUDA 13.0 and launches four processes. Expected lines:

```text
ALIGN-NODE PASS
PUBLICATION_CONTRACT_PASS: reference contains acquire/release/system fence
MUTANT_FLAGGED: no_release_fence lacks required PTX publication contract
PHYSICAL_GRAPH_PASS elements=5120 epochs=1024 rank_order=bitwise
PHYSICAL_GRAPH_PASS elements=245760 epochs=1024 rank_order=bitwise
REUSE_HAZARD_PASS
MUTANT_DATA_FAIL_EXPECTED: skip_reuse
WITHHELD_ACK_PASS: parity reuse blocked
MUTANT_FLAGGED: no_release_fence rejected by compiled PTX contract
MEASURED_PEER_5120 median_us=... p95_us=... source=...
PHYSICAL_PEER_PASS
PHYSICAL_JOB_DONE elapsed_seconds=... output=...
```

A deadline exit is a failure, not a skipped/passing test. The five-minute
budget is enforced externally; completion within that budget and actual
H200 latency remain unverified until the rental run.

## Per-epoch timing

`run_peer_physical.sh OUT timing` runs `moe_peer_timing.py`. It times CUDA
graphs of 32 and 288 back-to-back 5120-element BF16 reductions: one persistent
protocol launch, and vLLM's `FlashInferAllReduce.all_reduce` (it requires the
mnnvl one-shot backend). The per-epoch time is `(T288 - T32) / 256` from
slowest-rank medians of 50 samples, which cancels launch and start skew. The
protocol number is pipelined throughput with two slots, not single-epoch latency.
A third 288-epoch protocol replay records per-phase `clock64` stamps (null
pointer when timing) and runs a one-thread probe of dependent 2-byte loads,
acquire loads and system fences against the local arena and one peer arena.
Expected lines: `MEASURED_PEER_PROTOCOL_5120 ...`,
`MEASURED_FLASHINFER_ONESHOT_5120 ...`, `MEASURED_STAMP <phase> ranks0-3=[...]`,
`PEER_TIMING_PASS`.

## Not verified

Per-epoch H200 timing is pending. The local simulator and multi-stream smoke
use ordinary allocations on one GPU and prove no peer property; the physical
check is the peer evidence. No model or
serving integration is included. Multiple peer-reading CTAs per rank require
an additional barrier/lifetime test before the full layer is enabled.

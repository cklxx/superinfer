# MoE peer protocol primitives

These are device helpers and a **single-GPU simulation**, not the complete
MoE layer or a validated multi-GPU collective. No serving path calls them.

`peer_protocol.cuh` defines dedicated two-slot payload/readiness views and
system-scope acquire/release epoch operations. Before writing epoch `e`, every
rank must have consumed `e-2`. Each writer fences its payload before the CTA
leader publishes readiness. After acquiring all peer tags, consumers add BF16
values in FP32 rank order and round once to BF16. Epochs start at one and must
not wrap; all storage starts with zero tags and stays alive across graph replay.
No flags are cleared between epochs.

The final persistent wrapper must perform a **grid-wide barrier after all peer
reads** before its sole consumption-epoch publisher runs. The simulator has
only one CTA per simulated rank, so a block barrier is sufficient there. This
is not permission to use a block barrier for a multi-CTA real rank.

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

## Not verified

Real symmetric-memory allocation, peer mappings, native peer-atomic capability,
inter-GPU system-scope visibility, multi-CTA consumption publication, H200
execution/latency and full-layer integration require a separate TP4 test.
The local simulator uses ordinary allocations on one GPU, so its success proves
none of those properties. PTX acquire/release/fence instructions are necessary
but not sufficient evidence for the physical protocol.

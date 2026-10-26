# α measured on 8×H200: 34.68 µs per 10,240 B allreduce, 18× the design's threshold

Rented node: 8×H200 on one host, NV18 NVLink mesh (confirmed by `nvidia-smi topo -m`; every pair NV18),
NVLS multicast reported available by NCCL. Instance destroyed after the measurement.

## What was measured

Two independent methods, because the first one was wrong:

| method | 2,560 B | 5,120 B | 10,240 B | 20,480 B | 24,064 B | 40,960 B |
| --- | --- | --- | --- | --- | --- | --- |
| per-call + host sync, p50 µs | 36.69 | 36.35 | 37.31 | 37.13 | 37.95 | 39.33 |
| 500 back-to-back, CUDA events, p50 µs | 32.67 | 34.98 | **34.68** | 34.77 | 34.98 | 35.70 |

The first method includes the host's per-call overhead; the second does not. They agree within 3 µs, so the
floor is real: **α ≈ 34.7 µs** for one 10,240 B allreduce over 8 GPUs, flat from 2.5 KB to 40 KB. NCCL
reports the transfers going "via P2P" with multicast available, so this is not a CPU-proxy artefact.

## What it decides

`docs/reports/8card-design.md` section 3 set the threshold: strict ownership beats the replicated cut only
if one collective costs less than **1.92 µs**. Measured 34.68 µs, that is **18×** the threshold, so:

- **replicated KV path stays the default**, and `docs/reports/artifacts/v41-ownership-w8.tsv` is an analysis
  tool, not the serving layout;
- the design's 1.52 ms per-token prediction is unreachable on this hardware class: 81 collectives at
  34.7 µs is 2.81 ms of collective time alone;
- strict ownership would need 170 collectives, i.e. about 5.9 ms.

The consequence is a change of objective inside the design: at batch 1 on 8 cards the **number of
collectives** dominates, not the bytes. Every future proposal must be scored by collectives per token
multiplied by the measured α, not by bytes per token.

## What is still unmeasured

Mirage's own path is NVSHMEM NVLS one-shot pull (`allreduce_layer`, TaskType 302), not NCCL. It may be
faster than NCCL for this size on this fabric, but it would have to be ~18× faster to reach 1.92 µs, and no
published number is that low for an 8-way barrier-and-reduce. The honest next step is to measure
`allreduce_layer` itself on a rented 8-card node before any layout that depends on α below 30 µs.

## Cost

8×H200 cost $42.94/h; the round took 20 minutes on the node, **$14.30** (credit 146.25 → 144.02).

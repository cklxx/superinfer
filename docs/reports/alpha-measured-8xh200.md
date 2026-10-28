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

## Measured on Mirage's path, 2026-10-28

Run 8 (8×H200 HGX NV18 NVSwitch, Vast 56919023) measured the path the design actually runs —
Mirage's own NVSHMEM NVLS one-shot tile allreduce (`scripts/nvshmem-alpha.sh`, 81 chained per
launch, p50 of the slowest PE over 20 rounds; `artifacts/alpha-measured-8xh200-nvshmem.json` —
the NCCL-era `alpha-measured-8xh200.json` is left byte-identical, since the bench still reads it). The
34.68 µs above remains the measured NCCL alpha; it is no longer the number to cost the kernel by.

| path (1×5120 bf16, 40 tiles) | α p50 µs |
| --- | --- |
| nvls | **4.543** (pipelined 4.230, min 4.513) |
| oneshot | 7.537 |
| argmax (1×32, 64 B) | 4.345 |
| allgather | 9.452 |

Wider tiles are slower, not faster: nvls at 512 is 4.879 µs and at 640 is 5.111 µs.

Against the 1.92 µs strict-ownership threshold from section 3 of the design: nvls at 4.54 µs is
now **2.4×** away, not 18×. And 81 collectives at α 4.54 µs are **0.37 ms per token**, not the
2.81 ms the NCCL number implied — collective latency is no longer the step budget's dominant
term on this path, though it still does not clear the strict-ownership threshold.

At 4 ranks on the same NVSwitch box, oneshot is 3.936 µs (`artifacts/alpha-measured-4xh200-nvswitch.json`,
nvls 4.374 µs there) — the same as run 3's 4×H200 NVL node (oneshot 3.87 µs, 2026-10-28). Source:
`/data/tmp/run8/findings.md`; NVSHMEM-SELFTEST PASS on all 8 PEs (NVLS yes, P2P atomics all
pairs, max |err| 0 over 81 allreduces × 40 tiles).

# SM-starved 4070 proxy: calibration against H200 run 11

Why: the 4070 Ti SUPER asks each SM for about 3.5x fewer bytes per clock than
an H200 does at 3 TB/s. This is MODEL arithmetic: 2.96 TB/s / 132 / 1.98 GHz =
11.3 B/clk, vs 0.612 TB/s / 66 / 2.85 GHz = 3.25 B/clk. Because of that,
the stream kernel's local gate saw compute hidden behind loads, but on H200 it
was not hidden. `sm_starve.cu`
parks one spinning block (all of the SM's shared memory, no memory traffic)
on every SM except N, so our kernels run on N SMs.

**Inner-loop changes: check sm_90a SASS, not 4070 time.** The 4070 is
bandwidth-bound, while the ring on H200 is issue-bound. So instructions
added to `w13_ring` / `w2_ring` per item barely show on the 4070, but they
cost real time on H200. Measured on 2026-10-31 with the shared-expert fold
branch (43dbcdf1f), routed-only ring:

- 4070: +1.7% (209.4 → 213.0 µs/layer).
- H200 run 19: 58.5 → 72.0 graph µs/layer.
- sm_90a SASS: w13_ring 1,640 → 2,672 instructions, w2_ring 1,344 → 2,432.

Before any H200 job, build the base and the change with the H200 knobs
(`SI_STAGES=8 SI_STAGES2=7 SI_MINB=2`, sm_90a). Compare `cuobjdump -sass`
instruction counts and `-res-usage` registers. Template new paths so the
unchanged kernels stay byte-identical.

All TB/s figures in this file are 1.11x low. Before the fix, `stream_stamps.py`
applied the padding discount (1152/1280, 576/640) a second time, to byte
counts that were already logical. Ratios and times are unaffected.

The sweep and ranking below were measured on the register-batch `stream.cu`
at 3eaa276dd, which this tree replaces with the ring. The ring results are
in the last section.

Tools:

- `stream_stamps.py --free-sms N` gives per-warp stamps of `stream.cu`.
- `proxy_time.py --free-sms N` gives event timing of `moe_gemm` factories.

Both need the kernels to have run once first: lazy module loading would
otherwise deadlock a first launch against the parked blocks.

## Signature 1: compute vs loads-only in the stream kernel (36:21)

Window = last warp end minus the median streaming start, from
`SI_STAMPS` and `SI_STAMPS,SI_NOCOMPUTE`. All values MEASURED. 4070 data:
`sm89/proxy_sweep_36x21.sm89.log`. H200 data: run 11 `ds/s2.log`,
`ds/s3.log`, pack 411b1497a.

| Device | W13 compute / loads, µs | ratio | W2 ratio | W2/W13 loads-only TB/s |
| --- | --- | --- | --- | --- |
| 4070, 66 SMs | 127.0 / 123.9 | 1.03 | 1.03 | 1.03 |
| 4070, 16 SMs | 165.9 / 133.2 | 1.25 | 1.33 | 0.94 |
| 4070, 12 SMs | 208.9 / 143.4 | 1.46 | 1.48 | 0.84 |
| 4070, 10 SMs | 242.7 / 155.7 | 1.56 | 1.49 | 0.78 |
| 4070, 10 SMs, repeat x2 | 242.7-243.8 / 155.7-156.7 | 1.55-1.57 | 1.52 | 0.79-0.80 |
| H200, 132 SMs | 31.8 / 20.0 | 1.59 | 1.29 | 0.65 |

At 10 free SMs the proxy reproduces W13's compute/loads ratio (1.56 vs
1.59). Its with-compute rate per SM-clock is also close: 8.6 vs 7.1 B/clk.
This is MODEL arithmetic: 0.244 TB/s / 10 / 2.85 GHz, and
1.86 TB/s / 132 / 1.98 GHz.

The W2 load shortfall is only partly reproduced: 0.78 vs 0.65. The proxy
also overstates W2's compute cost: 1.52 vs 1.29.

## Signature 2: ranking against v1 (`sm89/proxy_rank.sm89.log`)

All values are MEASURED medians of stream/v1. The H200 pair is run 11 D1′
(v1) and s1 (stream).

| Case | 4070, 66 SMs | 4070, 10 SMs | H200 |
| --- | --- | --- | --- |
| 6:6 | 1.06 | 1.01 | 1.66 |
| 12:12 | 1.06 | 0.98 | 1.36 |
| 36:21 | 1.01 | 0.90 | 1.03 |
| 36:36 | 1.04 | 0.91 | 1.05 |

The proxy does not reproduce the ranking. It favors the stream kernel. Two
likely reasons, not isolated:

- v1's grid is set by the work, so on 10 SMs it runs about 13x more waves.
  Those waves overlap its per-CTA load -> compute -> reduce chain.
- Everything runs about 7.6x longer, which dilutes fixed costs (launches,
  the act handoff). At small M, those fixed costs are the H200 gap.

## Use

The 10-free-SM proxy is a valid local gate for one thing only: whether a
streaming kernel hides compute behind loads at H200-like per-SM demand. Use
its W13 and W2 compute/loads-only ratios.

It is not a speed gate against v1, and it cannot see fixed latency. The
full 4070 ranking matched the H200 within 0.02 at 36:21 and 36:36 here, but
missed small M by 0.3-0.6. Speed claims still need the H200.

## The ring (this tree's `stream.cu`)

Proxy at 36:21, 12 free SMs (`sm89/ring_proxy_36x21.sm89.log`, 7/5 stages,
1 CTA/SM on this GPU). All values MEASURED.

| Kernel | ratio | register path at 12 SMs |
| --- | --- | --- |
| W13 | 159.8 / 157.7 = 1.01 | 1.46 |
| W2 | 89.1 / 87.0 = 1.02 | 1.48 |

H200 run 12, same node and GPU, back to back (`h200/ring_run12/`). Values are
MEASURED medians in µs.

| Case | v1 | ring A (5/5, 3 CTAs/SM) | ring B (8/7, 2 CTAs/SM) |
| --- | --- | --- | --- |
| 6:6 | 29.4 | 53.9 | 45.1 |
| 12:12 | 43.9 | 56.9 | 53.2 |
| 36:21 | 78.4 | 67.9 | 66.4 |
| 36:36 | 110.7 | 93.5 | 91.7 |

Ring A stamps at 36:21: the W13 window is 26.6 µs with compute vs 20.9 µs
loads-only (ratio 1.27, register path 1.59). The proxy predicted the
compute-hiding improvement in direction, not size. It still does not rank:
the ring loses to v1 at 1-2 tokens on H200.

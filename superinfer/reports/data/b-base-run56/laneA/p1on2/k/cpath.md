
## device 0: target-verify replay (766 kernels), 266 replays, span median 4287.2 us (min 4243.4, max 7366.6); kernel busy sum 7633.0 us

| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe LowBatchMoE | 1524.9 | 34.8% | 2.4 | 1522.5 | 1662.0 | 139.5 | 37.0 |
| attn SmallDecode (MLA) | 444.1 | 10.1% | 1.2 | 442.8 | 582.5 | 139.6 | 39.9 |
| mhc Lamport AR | 349.5 | 8.0% | 27.0 | 322.5 | 325.3 | 2.8 | 79.5 |
| dense DenseFp8Gemm grid=128 cluster=8 | 227.8 | 5.2% | 0.0 | 227.8 | 607.5 | 379.7 | 39.8 |
| dense DenseFp8Gemm grid=160 cluster=8 | 219.8 | 5.0% | 0.0 | 219.8 | 450.7 | 231.0 | 39.8 |
| dense DenseFp8Gemm grid=112 cluster=8 | 201.6 | 4.6% | 7.0 | 194.5 | 285.9 | 91.4 | 31.3 |
| idx IdxLogits | 185.4 | 4.2% | 4.6 | 180.8 | 180.9 | 0.1 | 8.0 |
| attn CombineInvRope | 174.0 | 4.0% | 0.0 | 174.0 | 536.2 | 362.2 | 39.9 |
| mhc QuadFinalizePublish | 158.8 | 3.6% | 93.3 | 65.5 | 66.3 | 0.7 | 39.6 |
| linear LLBf16SplitK | 145.8 | 3.3% | 0.0 | 145.7 | 196.4 | 50.6 | 37.0 |
| attn QkvNorm | 136.0 | 3.1% | 6.4 | 129.6 | 267.9 | 138.3 | 33.8 |
| idx cooperative_topk | 119.4 | 2.7% | 4.1 | 115.3 | 115.4 | 0.0 | 8.0 |
| other | 74.4 | 1.7% | 14.3 | 60.2 | 124.3 | 64.1 | 21.8 |
| attn CuPrep3 | 70.0 | 1.6% | 2.5 | 67.6 | 67.6 | 0.0 | 8.0 |
| mhc hc_prenorm tf32 (deep_gemm) | 62.6 | 1.4% | 6.0 | 56.5 | 671.2 | 614.7 | 6.5 |
| cublas nvjet/splitK | 62.1 | 1.4% | 14.3 | 47.8 | 148.9 | 101.1 | 9.1 |
| mhc pre_big_fuse (tilelang) | 49.5 | 1.1% | 7.1 | 42.5 | 534.6 | 492.2 | 6.7 |
| idx IdxSelect2 | 38.2 | 0.9% | 0.0 | 38.2 | 60.6 | 22.4 | 1.0 |
| nccl | 32.1 | 0.7% | 10.6 | 21.5 | 113.1 | 91.6 | 0.8 |
| humming | 28.0 | 0.6% | 2.0 | 26.1 | 58.6 | 32.5 | 4.0 |
| attn UnionBuild | 28.0 | 0.6% | 3.7 | 24.3 | 37.1 | 12.8 | 5.3 |
| flashinfer mnnvl AR | 27.1 | 0.6% | 4.9 | 22.2 | 22.2 | 0.0 | 1.0 |
| dense DenseFp8Gemm grid=128 cluster=4 | 23.3 | 0.5% | 1.3 | 22.0 | 420.6 | 398.5 | 3.2 |
| dense DenseFp8Gemm grid=100 cluster=2 | 2.7 | 0.1% | 0.0 | 2.6 | 31.4 | 28.7 | 0.2 |
| attn QRope | 1.5 | 0.0% | 0.0 | 1.5 | 66.0 | 64.5 | 1.0 |

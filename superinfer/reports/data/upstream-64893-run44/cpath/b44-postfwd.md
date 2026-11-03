
## device 0: post-forward replay (94 kernels), 299 replays, span median 598.3 us (min 545.9, max 660.3); kernel busy sum 707.0 us

| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| cublas nvjet/splitK | 213.9 | 35.7% | 35.2 | 178.8 | 178.8 | 0.0 | 6.0 |
| other | 153.4 | 25.6% | 13.1 | 140.3 | 191.5 | 51.2 | 48.0 |
| moe LowBatchMoE | 67.6 | 11.3% | 0.0 | 67.6 | 68.4 | 0.7 | 3.0 |
| flashinfer mnnvl AR | 47.8 | 8.0% | 0.4 | 47.4 | 47.4 | 0.0 | 2.0 |
| dense DenseFp8Gemm grid=112 cluster=8 | 27.6 | 4.6% | 3.2 | 24.5 | 27.0 | 2.6 | 3.0 |
| mhc Lamport AR | 21.3 | 3.5% | 0.7 | 20.5 | 20.9 | 0.3 | 6.0 |
| dense DenseFp8Gemm grid=128 cluster=4 | 21.1 | 3.5% | 0.0 | 21.1 | 22.9 | 1.8 | 3.0 |
| dense DenseFp8Gemm grid=128 cluster=0 | 20.8 | 3.5% | 0.0 | 20.8 | 22.9 | 2.1 | 3.0 |
| dense DenseFp8Gemm grid=160 cluster=2 | 16.7 | 2.8% | 0.0 | 16.7 | 34.9 | 18.3 | 3.0 |
| linear LLBf16SplitK | 9.4 | 1.6% | 0.0 | 9.4 | 13.3 | 3.9 | 3.0 |
| mhc pre_big_fuse (tilelang) | 0.0 | 0.0% | 0.0 | 0.0 | 30.0 | 30.0 | 0.0 |
| mhc hc_prenorm tf32 (deep_gemm) | 0.0 | 0.0% | 0.0 | 0.0 | 48.9 | 48.9 | 0.0 |

## device 1: post-forward replay (94 kernels), 299 replays, span median 562.7 us (min 549.1, max 3198.1); kernel busy sum 705.6 us

| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| cublas nvjet/splitK | 215.0 | 35.9% | 36.1 | 178.9 | 178.9 | 0.0 | 6.0 |
| other | 152.6 | 25.5% | 13.0 | 139.6 | 190.8 | 51.3 | 48.0 |
| moe LowBatchMoE | 67.6 | 11.3% | 0.0 | 67.6 | 68.3 | 0.7 | 3.0 |
| flashinfer mnnvl AR | 47.4 | 7.9% | 0.4 | 47.0 | 47.0 | 0.0 | 2.0 |
| dense DenseFp8Gemm grid=112 cluster=8 | 27.6 | 4.6% | 3.2 | 24.4 | 27.0 | 2.5 | 3.0 |
| dense DenseFp8Gemm grid=128 cluster=4 | 21.2 | 3.5% | 0.0 | 21.2 | 22.9 | 1.8 | 3.0 |
| mhc Lamport AR | 21.1 | 3.5% | 0.7 | 20.4 | 20.7 | 0.3 | 6.0 |
| dense DenseFp8Gemm grid=128 cluster=0 | 20.9 | 3.5% | 0.0 | 20.9 | 23.0 | 2.1 | 3.0 |
| dense DenseFp8Gemm grid=160 cluster=2 | 16.7 | 2.8% | 0.0 | 16.7 | 34.9 | 18.2 | 3.0 |
| linear LLBf16SplitK | 9.4 | 1.6% | 0.0 | 9.4 | 13.2 | 3.8 | 3.0 |
| mhc pre_big_fuse (tilelang) | 0.0 | 0.0% | 0.0 | 0.0 | 30.0 | 30.0 | 0.0 |
| mhc hc_prenorm tf32 (deep_gemm) | 0.0 | 0.0% | 0.0 | 0.0 | 48.8 | 48.8 | 0.0 |

## device 2: post-forward replay (94 kernels), 299 replays, span median 596.6 us (min 576.2, max 3242.6); kernel busy sum 739.4 us

| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| cublas nvjet/splitK | 214.8 | 33.9% | 36.1 | 178.8 | 178.8 | 0.0 | 6.0 |
| other | 152.6 | 24.1% | 13.1 | 139.5 | 190.5 | 51.0 | 48.0 |
| flashinfer mnnvl AR | 81.0 | 12.8% | 0.4 | 80.6 | 80.6 | 0.0 | 2.0 |
| moe LowBatchMoE | 67.5 | 10.7% | 0.0 | 67.5 | 68.2 | 0.7 | 3.0 |
| dense DenseFp8Gemm grid=112 cluster=8 | 27.4 | 4.3% | 3.2 | 24.2 | 26.9 | 2.7 | 3.0 |
| mhc Lamport AR | 21.9 | 3.5% | 0.7 | 21.2 | 21.5 | 0.3 | 6.0 |
| dense DenseFp8Gemm grid=128 cluster=4 | 21.1 | 3.3% | 0.0 | 21.1 | 22.9 | 1.8 | 3.0 |
| dense DenseFp8Gemm grid=128 cluster=0 | 20.8 | 3.3% | 0.0 | 20.8 | 23.0 | 2.1 | 3.0 |
| dense DenseFp8Gemm grid=160 cluster=2 | 16.6 | 2.6% | 0.0 | 16.6 | 34.8 | 18.2 | 3.0 |
| linear LLBf16SplitK | 9.4 | 1.5% | 0.0 | 9.4 | 13.6 | 4.2 | 3.0 |
| mhc pre_big_fuse (tilelang) | 0.0 | 0.0% | 0.0 | 0.0 | 29.9 | 29.9 | 0.0 |
| mhc hc_prenorm tf32 (deep_gemm) | 0.0 | 0.0% | 0.0 | 0.0 | 48.7 | 48.7 | 0.0 |

## device 3: post-forward replay (94 kernels), 299 replays, span median 598.9 us (min 576.7, max 3232.2); kernel busy sum 742.7 us

| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| cublas nvjet/splitK | 213.1 | 33.5% | 34.7 | 178.5 | 178.5 | 0.0 | 6.0 |
| other | 152.3 | 23.9% | 13.0 | 139.3 | 189.4 | 50.1 | 48.0 |
| flashinfer mnnvl AR | 85.5 | 13.5% | 0.4 | 85.1 | 85.1 | 0.0 | 2.0 |
| moe LowBatchMoE | 68.0 | 10.7% | 0.0 | 68.0 | 68.8 | 0.7 | 3.0 |
| dense DenseFp8Gemm grid=112 cluster=8 | 26.5 | 4.2% | 3.2 | 23.3 | 26.4 | 3.1 | 3.0 |
| mhc Lamport AR | 24.5 | 3.8% | 0.7 | 23.7 | 24.0 | 0.3 | 6.0 |
| dense DenseFp8Gemm grid=128 cluster=4 | 21.1 | 3.3% | 0.0 | 21.1 | 23.1 | 2.0 | 3.0 |
| dense DenseFp8Gemm grid=128 cluster=0 | 20.6 | 3.2% | 0.0 | 20.6 | 22.7 | 2.1 | 3.0 |
| dense DenseFp8Gemm grid=160 cluster=2 | 16.5 | 2.6% | 0.0 | 16.5 | 34.9 | 18.4 | 3.0 |
| linear LLBf16SplitK | 7.7 | 1.2% | 0.0 | 7.7 | 12.8 | 5.0 | 3.0 |
| mhc pre_big_fuse (tilelang) | 0.0 | 0.0% | 0.0 | 0.0 | 30.0 | 30.0 | 0.0 |
| mhc hc_prenorm tf32 (deep_gemm) | 0.0 | 0.0% | 0.0 | 0.0 | 47.0 | 47.0 | 0.0 |

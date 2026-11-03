
## device 0: target-verify replay (798 kernels), 299 replays, span median 4503.9 us (min 4434.9, max 7034.4); kernel busy sum 8491.0 us

| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe LowBatchMoE | 1501.5 | 32.0% | 0.0 | 1501.5 | 1631.3 | 129.8 | 37.0 |
| mhc Lamport AR | 503.5 | 10.7% | 5.1 | 498.4 | 507.6 | 9.2 | 79.7 |
| attn SmallDecode (MLA) | 316.1 | 6.7% | 0.0 | 316.1 | 632.0 | 315.9 | 40.0 |
| idx IdxSelect2 | 237.2 | 5.1% | 0.0 | 237.2 | 260.1 | 22.9 | 1.0 |
| dense DenseFp8Gemm grid=112 cluster=8 | 231.8 | 4.9% | 6.6 | 225.2 | 304.8 | 79.6 | 35.1 |
| dense DenseFp8Gemm grid=128 cluster=8 | 221.9 | 4.7% | 0.0 | 221.9 | 626.5 | 404.6 | 40.0 |
| dense DenseFp8Gemm grid=160 cluster=8 | 219.7 | 4.7% | 0.0 | 219.7 | 453.7 | 233.9 | 39.9 |
| idx IdxLogits | 183.5 | 3.9% | 3.0 | 180.5 | 180.7 | 0.2 | 8.0 |
| attn CombineInvRope | 178.4 | 3.8% | 0.0 | 178.4 | 572.1 | 393.7 | 40.0 |
| dense DenseFp8Gemm grid=128 cluster=4 | 156.3 | 3.3% | 0.3 | 156.0 | 448.4 | 292.4 | 32.1 |
| mhc QuadFinalizePublish | 146.4 | 3.1% | 78.2 | 68.2 | 68.9 | 0.7 | 39.7 |
| linear LLBf16SplitK | 138.2 | 2.9% | 0.0 | 138.2 | 199.6 | 61.4 | 37.0 |
| attn QkvNorm | 135.6 | 2.9% | 0.0 | 135.6 | 365.1 | 229.5 | 34.8 |
| idx cooperative_topk | 115.2 | 2.5% | 1.3 | 113.8 | 113.8 | 0.0 | 8.0 |
| cublas nvjet/splitK | 73.1 | 1.6% | 15.4 | 57.7 | 152.1 | 94.4 | 11.3 |
| other | 64.3 | 1.4% | 7.5 | 56.8 | 121.6 | 64.8 | 20.6 |
| attn CuPrep3 | 57.6 | 1.2% | 0.0 | 57.6 | 58.9 | 1.4 | 8.0 |
| attn QRope | 44.0 | 0.9% | 0.0 | 44.0 | 394.3 | 350.3 | 31.8 |
| mhc pre_big_fuse (tilelang) | 38.1 | 0.8% | 2.3 | 35.8 | 547.4 | 511.6 | 5.9 |
| attn UnionBuild | 30.2 | 0.6% | 2.5 | 27.7 | 36.4 | 8.6 | 5.9 |
| nccl | 29.6 | 0.6% | 24.1 | 5.5 | 50.9 | 45.4 | 0.4 |
| mhc hc_prenorm tf32 (deep_gemm) | 29.3 | 0.6% | 1.1 | 28.2 | 666.4 | 638.2 | 3.4 |
| humming | 24.7 | 0.5% | 0.6 | 24.1 | 58.9 | 34.9 | 3.5 |
| flashinfer mnnvl AR | 11.3 | 0.2% | 4.4 | 7.0 | 7.0 | 0.0 | 1.0 |
| dense DenseFp8Gemm grid=100 cluster=2 | 0.1 | 0.0% | 0.0 | 0.1 | 32.5 | 32.5 | 0.0 |

## device 1: target-verify replay (798 kernels), 299 replays, span median 4503.6 us (min 4436.1, max 9828.1); kernel busy sum 8976.1 us

| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe LowBatchMoE | 1603.1 | 33.4% | 0.0 | 1603.1 | 1765.7 | 162.6 | 36.9 |
| mhc Lamport AR | 365.8 | 7.6% | 5.1 | 360.7 | 371.0 | 10.4 | 79.5 |
| attn SmallDecode (MLA) | 314.9 | 6.6% | 0.0 | 314.9 | 631.8 | 317.0 | 39.9 |
| idx IdxSelect2 | 237.0 | 4.9% | 0.0 | 237.0 | 259.7 | 22.7 | 1.0 |
| dense DenseFp8Gemm grid=112 cluster=8 | 233.8 | 4.9% | 6.6 | 227.2 | 309.3 | 82.1 | 35.2 |
| dense DenseFp8Gemm grid=128 cluster=8 | 221.3 | 4.6% | 0.0 | 221.3 | 625.7 | 404.3 | 39.9 |
| dense DenseFp8Gemm grid=160 cluster=8 | 219.8 | 4.6% | 0.0 | 219.8 | 452.0 | 232.2 | 39.8 |
| idx IdxLogits | 183.4 | 3.8% | 3.0 | 180.4 | 180.8 | 0.4 | 8.0 |
| attn CombineInvRope | 177.7 | 3.7% | 0.0 | 177.7 | 570.8 | 393.0 | 39.9 |
| dense DenseFp8Gemm grid=128 cluster=4 | 156.1 | 3.3% | 0.6 | 155.5 | 448.9 | 293.4 | 31.9 |
| mhc QuadFinalizePublish | 146.0 | 3.0% | 78.1 | 67.9 | 68.6 | 0.7 | 39.6 |
| linear LLBf16SplitK | 137.4 | 2.9% | 0.0 | 137.4 | 199.4 | 62.0 | 36.9 |
| attn QkvNorm | 136.4 | 2.8% | 0.0 | 136.4 | 363.0 | 226.7 | 35.0 |
| flashinfer mnnvl AR | 117.6 | 2.5% | 5.2 | 112.4 | 112.4 | 0.0 | 1.0 |
| idx cooperative_topk | 114.8 | 2.4% | 1.3 | 113.5 | 113.6 | 0.2 | 8.0 |
| cublas nvjet/splitK | 72.8 | 1.5% | 15.0 | 57.8 | 154.9 | 97.1 | 11.0 |
| other | 63.0 | 1.3% | 7.3 | 55.8 | 122.2 | 66.4 | 20.5 |
| mhc pre_big_fuse (tilelang) | 59.8 | 1.2% | 25.4 | 34.4 | 542.8 | 508.4 | 5.7 |
| attn CuPrep3 | 57.3 | 1.2% | 0.0 | 57.3 | 58.7 | 1.4 | 8.0 |
| nccl | 46.7 | 1.0% | 6.3 | 40.4 | 430.7 | 390.3 | 0.4 |
| attn QRope | 43.7 | 0.9% | 0.0 | 43.7 | 393.6 | 349.9 | 31.7 |
| attn UnionBuild | 30.5 | 0.6% | 2.8 | 27.7 | 36.4 | 8.7 | 6.0 |
| mhc hc_prenorm tf32 (deep_gemm) | 28.5 | 0.6% | 1.0 | 27.6 | 671.7 | 644.1 | 3.4 |
| humming | 25.9 | 0.5% | 0.7 | 25.2 | 59.6 | 34.3 | 3.7 |
| dense DenseFp8Gemm grid=100 cluster=2 | 0.1 | 0.0% | 0.0 | 0.1 | 32.8 | 32.7 | 0.0 |

## device 2: target-verify replay (798 kernels), 299 replays, span median 4502.0 us (min 4434.3, max 9821.7); kernel busy sum 8969.6 us

| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe LowBatchMoE | 1583.4 | 33.0% | 0.0 | 1583.4 | 1741.0 | 157.6 | 36.9 |
| mhc Lamport AR | 393.2 | 8.2% | 5.1 | 388.1 | 398.2 | 10.1 | 79.5 |
| attn SmallDecode (MLA) | 314.0 | 6.6% | 0.0 | 314.0 | 630.6 | 316.6 | 39.9 |
| idx IdxSelect2 | 236.9 | 4.9% | 0.0 | 236.9 | 259.7 | 22.8 | 1.0 |
| dense DenseFp8Gemm grid=112 cluster=8 | 230.8 | 4.8% | 6.7 | 224.1 | 308.8 | 84.8 | 34.9 |
| dense DenseFp8Gemm grid=128 cluster=8 | 221.2 | 4.6% | 0.0 | 221.2 | 624.8 | 403.6 | 39.9 |
| dense DenseFp8Gemm grid=160 cluster=8 | 219.8 | 4.6% | 0.0 | 219.8 | 450.6 | 230.8 | 39.9 |
| idx IdxLogits | 183.5 | 3.8% | 3.0 | 180.4 | 180.8 | 0.4 | 8.0 |
| attn CombineInvRope | 177.7 | 3.7% | 0.0 | 177.7 | 569.8 | 392.1 | 39.9 |
| dense DenseFp8Gemm grid=128 cluster=4 | 154.7 | 3.2% | 0.5 | 154.2 | 447.3 | 293.1 | 31.8 |
| mhc QuadFinalizePublish | 145.5 | 3.0% | 77.5 | 67.9 | 68.7 | 0.8 | 39.6 |
| linear LLBf16SplitK | 137.8 | 2.9% | 0.0 | 137.8 | 200.5 | 62.7 | 36.9 |
| attn QkvNorm | 135.5 | 2.8% | 0.0 | 135.5 | 361.9 | 226.4 | 34.7 |
| flashinfer mnnvl AR | 117.5 | 2.5% | 5.2 | 112.4 | 112.4 | 0.0 | 1.0 |
| idx cooperative_topk | 114.8 | 2.4% | 1.3 | 113.5 | 113.6 | 0.2 | 8.0 |
| cublas nvjet/splitK | 75.8 | 1.6% | 15.6 | 60.3 | 154.4 | 94.2 | 11.4 |
| other | 63.3 | 1.3% | 7.3 | 55.9 | 122.2 | 66.2 | 20.5 |
| mhc pre_big_fuse (tilelang) | 59.4 | 1.2% | 24.6 | 34.8 | 543.2 | 508.4 | 5.7 |
| attn CuPrep3 | 57.5 | 1.2% | 0.0 | 57.4 | 58.9 | 1.4 | 8.0 |
| attn QRope | 43.6 | 0.9% | 0.0 | 43.6 | 393.3 | 349.7 | 31.6 |
| nccl | 42.1 | 0.9% | 6.2 | 35.9 | 431.7 | 395.8 | 0.4 |
| attn UnionBuild | 30.8 | 0.6% | 2.8 | 28.0 | 36.4 | 8.4 | 6.0 |
| mhc hc_prenorm tf32 (deep_gemm) | 28.8 | 0.6% | 1.1 | 27.8 | 668.8 | 641.0 | 3.4 |
| humming | 25.8 | 0.5% | 0.7 | 25.1 | 59.4 | 34.3 | 3.7 |
| dense DenseFp8Gemm grid=100 cluster=2 | 0.1 | 0.0% | 0.0 | 0.1 | 32.5 | 32.4 | 0.0 |

## device 3: target-verify replay (798 kernels), 299 replays, span median 4507.4 us (min 4443.0, max 9829.2); kernel busy sum 8985.0 us

| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe LowBatchMoE | 1574.1 | 32.8% | 0.0 | 1574.1 | 1740.5 | 166.3 | 36.9 |
| mhc Lamport AR | 399.6 | 8.3% | 5.0 | 394.6 | 404.8 | 10.2 | 79.4 |
| attn SmallDecode (MLA) | 324.7 | 6.8% | 0.0 | 324.7 | 644.2 | 319.4 | 39.9 |
| idx IdxSelect2 | 234.6 | 4.9% | 0.0 | 234.6 | 257.1 | 22.6 | 1.0 |
| dense DenseFp8Gemm grid=112 cluster=8 | 227.1 | 4.7% | 6.8 | 220.3 | 307.4 | 87.1 | 34.9 |
| dense DenseFp8Gemm grid=128 cluster=8 | 221.8 | 4.6% | 0.0 | 221.8 | 635.0 | 413.3 | 39.8 |
| dense DenseFp8Gemm grid=160 cluster=8 | 218.9 | 4.6% | 0.0 | 218.9 | 454.4 | 235.5 | 39.8 |
| idx IdxLogits | 182.5 | 3.8% | 3.0 | 179.5 | 180.0 | 0.5 | 8.0 |
| attn CombineInvRope | 177.3 | 3.7% | 0.0 | 177.3 | 578.9 | 401.6 | 39.9 |
| dense DenseFp8Gemm grid=128 cluster=4 | 154.4 | 3.2% | 0.3 | 154.1 | 448.4 | 294.2 | 31.9 |
| mhc QuadFinalizePublish | 144.2 | 3.0% | 77.1 | 67.2 | 68.0 | 0.9 | 39.6 |
| attn QkvNorm | 136.9 | 2.9% | 0.0 | 136.9 | 360.8 | 223.9 | 34.7 |
| linear LLBf16SplitK | 126.5 | 2.6% | 0.0 | 126.5 | 187.5 | 61.0 | 36.9 |
| flashinfer mnnvl AR | 122.4 | 2.5% | 5.0 | 117.3 | 117.3 | 0.0 | 1.0 |
| idx cooperative_topk | 114.6 | 2.4% | 1.3 | 113.2 | 113.5 | 0.3 | 8.0 |
| cublas nvjet/splitK | 77.2 | 1.6% | 15.7 | 61.5 | 155.4 | 93.9 | 11.4 |
| other | 62.3 | 1.3% | 7.1 | 55.2 | 123.2 | 68.0 | 20.3 |
| mhc pre_big_fuse (tilelang) | 59.4 | 1.2% | 25.5 | 33.9 | 545.6 | 511.7 | 5.4 |
| attn CuPrep3 | 55.5 | 1.2% | 0.0 | 55.4 | 56.9 | 1.5 | 8.0 |
| nccl | 53.8 | 1.1% | 6.9 | 46.9 | 431.2 | 384.3 | 0.4 |
| attn QRope | 44.6 | 0.9% | 0.0 | 44.6 | 394.3 | 349.7 | 31.7 |
| attn UnionBuild | 34.1 | 0.7% | 2.8 | 31.2 | 37.0 | 5.8 | 6.6 |
| mhc hc_prenorm tf32 (deep_gemm) | 27.1 | 0.6% | 1.0 | 26.1 | 652.1 | 626.0 | 3.3 |
| humming | 24.7 | 0.5% | 0.6 | 24.1 | 59.3 | 35.2 | 3.5 |
| dense DenseFp8Gemm grid=100 cluster=2 | 0.2 | 0.0% | 0.0 | 0.2 | 32.2 | 32.1 | 0.0 |

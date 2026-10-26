# The eight-card parallel strategy for V4.1 MPK, with the numbers we measured

Written 2026-10-27, after the single-card path passed on an H200 (`deterministic: true`, 105.09 tok/s decode,
ITL p50 9.515 ms, TTFT 19,335.6 ms, peak HBM 62.83 GB, weights w4a8). Every number below is either measured or
derived from a measurement in this repository; where it is derived, the derivation is printed.

## 1. Why the design target from `8card-design.md` no longer holds

That document assumed a collective round of 1.92 µs and therefore predicted 1.52 ms per token. The measured value on
8×H200 with NV18 all-to-all is **34.68 µs** for 10,240 B (`docs/reports/alpha-measured-8xh200.md`), 18× the assumption.

```
81 collectives/token x 34.68 us = 2.80908 ms/token      # the communication floor for the release split
170 collectives/token x 34.68 us = 5.8956 ms/token      # strict ownership, the variant that saves 0.945 GB/card
```

The objective function for this model is therefore **collective count × alpha**, not bytes moved. Bytes stopped
mattering between 2.5 KB and 40 KB: 32.67 µs at 2,560 B, 34.68 µs at 10,240 B, 35.70 µs at 40,960 B.

## 2. The split

| Part | Strategy | Reason, with the number |
|---|---|---|
| Attention (QKV, O, index, sparse MLA) | **TP8** | One allreduce per `o_proj` per layer; 51 `linear_swapAB` ops in the single-card plan, so the allreduce count follows the layer count, not the batch |
| MoE experts (384 routed) | **EP8** | 384 / 8 = 48 experts per rank; experts are 8 layers per rank on the release shard, so the expert weights parallelize cleanly |
| Shared expert, router, norms, gate | Replicated | Their byte cost is small and replicating them removes collectives |
| KV cache | **Replicated, not ownership-sharded** | Strict ownership needs 170 collectives/token = 5.90 ms; replication needs 81 = 2.81 ms and frees 2.404 GB/card of duplicate weights for KV instead |
| Engram | **Dropped for this measurement** | `W4A8_DROP_ENGRAM=1` records the omission in the plan; wiring it needs `engram_nvshmem_get`, which is unimplemented |

## 3. Memory per card

```
stored bytes per card (release shard, strict ownership): 64,776,101,896 B = 60.33 GiB
mapped weight bytes per card:                            61,804,632,576 B = 57.56 GiB
H200 usable: 141 GB = 131.3 GiB  ->  70 GiB left for KV, activations, workspace
```

The single-card run peaked at 62.83 GB with the 8-layer fixture, so the release shard leaves comfortable headroom.

## 4. What the eight-card run must prove, in this order

1. **It runs at all**: `mpirun` over 8 ranks, plan built for world 8, 81 collectives reported by `check_tp_shards`.
2. **It is deterministic**: two consecutive greedy requests per rank return identical ids, as on one card.
3. **The floor is real**: measured ITL per step versus `81 × 34.68 µs = 2.80908 ms`. If ITL is below 2.81 ms, the
   collective count is wrong; if it is far above, compute dominates and the split needs revisiting.
4. **It scales sanely**: single-card ITL p50 was 9.515 ms for 8 layers. Eight cards hold 40 layers, so 5× the layers and
   1/8 the expert work per rank: expect the same order of magnitude, not 8× better.

## 5. The decision this document fixes

Replicated KV with TP8 attention and EP8 experts, 81 collectives per token, 64.78 GB of weights per card. Any proposal
that raises the collective count must beat 34.68 µs per collective to be worth considering, and nothing measured so far
does.

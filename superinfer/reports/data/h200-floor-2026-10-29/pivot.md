## Pivot: other hardware and splits

All numbers in this section are MODEL, by si-moe, from
`pivot.py tensors.tsv config.json floor_model.py` (output: `pivot.txt`).

`pivot.py` uses `floor_model.py`'s byte table, context reads and per-sublayer
window formulas unchanged. Its first configuration reproduces the 4×H200 base
exactly: STEP 2608.0 µs, bytes 2010.4, latency 1169.6, and 2922.5 at H 1.5 /
chain 15. Settings are those of the base: 156K context, D = 22 / 18, AL 3.51,
H 1.0, attention chain 12 µs.

| config | floor ms | binds | tok/s at AL 3.51 | at today's 3.83× | arithmetic |
| --- | ---: | --- | ---: | ---: | --- |
| 4×H200 TP4 (base) | 2.61 | bandwidth (2.01 vs 1.17 ms) | 1346 | 9.99 ms, 351/s | si-spec's table |
| 8×H200 TP8 | 2.15 | latency (1.36 vs 1.17 ms bytes) | 1631 | 8.24 ms, 426/s | split bytes /8; replicated bytes and KV unchanged; AR 4.93 µs at every boundary |
| 8×H200, attention TP4 on both halves, MoE TP4×EP2 | 2.24 | bandwidth (1.56 vs 1.26 ms) | 1564 | 8.59 ms, 408/s | routed bytes × E[max group]/D = 12.80/22 (target), 10.55/18 (draft); AR 4.93 µs at MoE boundaries only |
| 8×H200 TP8 + MoE EP8 (whole experts) | 2.64 | bandwidth (1.66 vs 1.36 ms) | 1329 | 10.11 ms, 347/s | routed bytes = 5.22 (target) / 4.36 (draft) whole experts per rank |
| 4×B200 TP4 | 2.02 | bandwidth (1.21 vs 1.17 ms) | 1736 | 7.74 ms, 453/s | BW 0.842 × 8.0 = 6.735 TB/s; AR and H as H200 |
| 8×B200 TP8 | 1.83 | latency (1.36 vs 0.70 ms bytes) | 1917 | 7.01 ms, 501/s | 6.735 TB/s, AR 4.93 µs |

How to read the columns:
- "binds" compares the step's bytes-only floor (all bytes at BW) with its
  latency-only floor (dependent all-reduces and hand-offs). The step floor itself
  takes the max per window and then adds the boundaries, so it is above both.
- "at today's 3.83×" is a what-if: the floor × 3.83, which is 6c's 9986.8 µs
  step over the base floor. It shows what each setup gives if the kernels stay
  as far from their floors as they are today.
- At H 1.5 / chain 15 (si-attn's high end), every setup becomes latency-bound
  except the base, and the floors rise by 0.31–0.33 ms (`pivot.txt`).

**Findings**

1. Every setup's floor is below 5 ms. The best one, 8×B200 TP8, floors 30% below
   4×H200: 1.83 vs 2.61 ms.
2. No hardware or split change reaches 5 ms at today's efficiency: the best
   what-if is 7.01 ms (501 tok/s). The 3.83× implementation gap is the problem,
   not the hardware. A pivot buys at most a 1.43× lower floor (2.61 / 1.83).
3. Going wider makes latency bind:
   - TP8 halves the split bytes, but its 8-rank all-reduce (4.93 vs 2.82 µs over
     87 boundaries) and the unchanged hand-off chain make latency the binding
     floor.
   - The replicated bytes don't shrink: router gates, mHC, wq_a/wkv, indexer and
     compressor weights, and KV.
4. EP is worse than TP at batch 1, because experts land on groups unevenly:
   - With D = 22 uniform over 384 experts, the busiest of 2 groups holds 12.80
     experts, not 11. The busiest of 8 holds 5.22 whole experts (each 4×
     a TP4 shard), against 22/8 = 2.75.
   - Real routing is skewed, so this is a lower bound on the penalty.
   - At batch 1 every rank already holds all 6 rows, so EP needs no token
     dispatch. Its combine is an 8-rank all-reduce, and no all-to-all is
     modeled.

**Inputs, by label**

MEASURED:
- 4-rank one-shot AR, 2.82 µs at rows 6 (si-spec's base) and 2.597 µs at rows 1
  (#445, run8/pull/j1c).
- 8-rank NVLS AR, 4.54 µs at 1 × 5120 BF16 (run 8, 8×H200).
- H200 achieved bandwidth 4.041 TB/s = 0.842 × 4.8 (head GEMV, step.txt).

MODEL:
- 8-rank AR at rows 6 = 4.54 × 2.82 / 2.597 = 4.93 µs.
- B200 bandwidth = 0.842 × 8.0 TB/s datasheet.
- B200 AR and hand-off assumed equal to H200 (NVLink 5 latency not measured).
- E[max] for EP2 is exact (hypergeometric). For EP8, seeded Monte Carlo with
  200k samples, uniform routing.
- The draft's 3 layers use 128 experts (`mtp.*.ffn.gate.weight [128, 5120]`).

**Not verified**
- TP8 attention means 8 query heads per rank. Whether FlashMLA's sparse decode
  supports that is not checked; 4×H200 runs 16.
- The B200 numbers assume our H200 achieved-to-datasheet ratio and H200's
  latencies carry over.
- None of these setups has been run. The 8×H200 node from run 8 only measured
  the all-reduce.

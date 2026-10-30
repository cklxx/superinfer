# Layer 20, the candidate source, in the layer launch

**Status (2026-10-30): parked.** The 24 µs S2+S3 MODEL at 156K is withdrawn. MEASURED on H200: 227 µs for the first dense kernel, and 108.8 µs for the rewrite, which spends 76.4 µs in S2 and about 32 µs in S3. See INDEXER_LAYERS.md §8.

This is the plan for running DeepSeek V4.1's layer 20 as one launch at decode, M = 6, on H200 at TP4. Layer 20 is the compressed-KV source and the indexer candidate source. It is the last attention layer type that the one-launch kernel does not cover yet (DESIGN.md §4.5 step 3).

## 1. What vLLM runs on layer 20 today, and what it costs

MEASURED in serving: 6c, about 156K context, window 40 of `../../reports/data/h200-floor-2026-10-29/window_kernels.6c.txt`, nsys medians. The window totals **280.7 µs** per step. Layer 24 (window 48) costs 195.5 µs, and the regular one-launch layer (window 46) 63.6 µs.

| Work | Kernels | µs |
| --- | --- | --- |
| Top 2048 blocks per row | `_block_scores_kernel` 5.47, then `torch.topk`: `radixSortKVInPlace` 21.89, `computeDigitCumSum` ×4 15.62, `computeBlockDigitCounts` ×4 13.41, `computeBlockwiseWithinKCounts` ×4 11.29, `gatherTopK` 6.43, `DeviceScanByKey*` 8.26, `computeBlockwiseKthCounts` 1.98, `_store_candidates_kernel` 0.93, `fill` 0.83 | 86.1 |
| Dense logits over all L positions | `sm90_fp8_paged_mqa_logits` | 50.21 |
| MLA through wo_b | `back_half_kernel` | 35.74 |
| fused_wqa_wkv, wq_b, index wq_b | `humming` ×3 | 37.19 |
| Top 512 positions per row | `cooperative_topk_cs8` | 20.90 |
| Compressor and weights_proj GEMMs | `nvjet` ×3, `splitKreduce` ×2 | 18.72 |
| Compressor norm and the three inserts | `_fused_save_compress_norm` 3.42, `_rope_quant_insert` 2.53, `_indexer_k_norm_rope_quant_store` 2.46, `fusedDeepseekV4QNormRopeKVRopeQuantInsert` 2.98 | 11.39 |
| Boundary (all-reduce and mHC) | `oneshotAllreduceFusion`, `mhc_*` ×2 | 16.26 |
| Other small kernels | | 4.2 |

vLLM's semantics on this layer (`sparse_attn_indexer.py:837-875`, `candidate_blocks.py`):

- The logits cover every causal compressed position. Ratio 1 means one position per token, so about 156K.
- The top 512 is taken over all positions, with **no** candidate mask.
- The candidates are the top 2048 blocks of 8 positions, ranked by block score:
    - the block score is the NaN-propagating max of the block's in-bounds logits;
    - the row's newest block is pinned to +inf;
    - −inf scores are stored as −1.
- Layers 24–36 read the candidates as a set.

## 2. The launch on layer 20

The front half, MLA, combine, wo_a and wo_b stay as they are today. The index-Q path stays as on layers 24–36: index wq_b tiles, weights_proj, RoPE and FP8 quant. Layer 20 adds four stages.

**S1. This step's producers.** These are per token, on CTAs with no wq_b tiles. Spreading them over T CTAs avoids the single-CTA SWA insert's 4.5 µs (LATENCY.md §4).

- The compressor projection is `fused_wkv_wgate`, bf16 [512, 5120], unquantized and replicated (`compressor.py:223-231`). Its output is fp32. It runs as 32 bf16 tiles of 16 × 5120 beside fused_wqa_wkv's 112 tiles. Packing is exact, since there is no conversion.
- The compressed-KV insert at ratio 1: RMSNorm, then RoPE, then the 656 B FP8 record. This is the same record format as the SWA insert.
- The index K: wk (bf16 [128, 512]) on the latent, then k_norm, RoPE, and the 132 B FP8 record. This is the `_indexer_k_norm_rope_quant_store` arithmetic, checked bitwise against vLLM's op the way the index-Q quant is.

**S2. Dense logits.** Each CTA takes a contiguous range of positions and loads each 132 B K record once for all T rows. That gives an A operand of 192 rows (32 heads × 6 rows) against B = 8 positions per mma, with exact e4m3 → f16 sums as in `indexer.cu`. Logits go to an L2-resident fp32 workspace: 6 × 156K × 4 B = 3.7 MB.

MODEL at L = 156K:

| Bound | Arithmetic | µs |
| --- | --- | --- |
| K bytes | 156K × 132 B = 20.6 MB, at 4.8 TB/s | 4.3 |
| f16 math | 2 × 156K × 6 × 4096 = 7.7 GFLOP: at 989 TFLOPS peak / at 60% of peak | 7.8 / 13 |
| FP8 mma, DeepGEMM's numerics (truncating sums) | same FLOPs at the FP8 rate | 3.9 / 6.5 |

So S2 is bounded by math. FP8 is the fallback only if f16 does not fit the budget.

**S3. Both selections, grid-wide, sharing passes.** This is a radix select with digits of 12, 10 and 10 bits, run for the top 512 positions and the top 2048 blocks of every row.

Per pass:

- each CTA builds shared-memory histograms over its range, with warp-aggregated atomics, so they are cheap even though a row's logits share their top bits;
- it then adds only its non-empty bins to global [row][kind][4096] histograms;
- grid hand-off; one CTA per (row, kind) picks the digit; hand-off.

Compaction: a per-CTA count, a cross-CTA scan in CTA order, then the writes. That keeps the output deterministic for graph replay, with ties at the threshold taken in position order.

MODEL: 3 passes × (0.5 local + 1 hand-off + 0.5 digit + 1 hand-off), plus 2 for compaction, is about 11 µs. Against that, vLLM spends 86.1 + 20.9 = 107 µs.

**S4.** Only the compressed MLA tasks wait on S3's per-row counter, as on layers 24–36. The SWA tasks run as soon as Q is ready.

**Roll-up (MODEL).**

| Part | µs |
| --- | --- |
| Today's one-launch layer (MEASURED, window 46 kernel) | 48.6 |
| Index-Q tiles (256 tiles, about 2 per CTA at 0.10 µs per group step) | 1.2 |
| Compressor tiles (12 CTAs need a second F1-sized tile) | 2.2 |
| S1 | 1 |
| S2 | 13 |
| S3 | 11 |
| Layer 20 kernel | about 77 |

- Against vLLM's 280.7 − 16.3 (boundary) = 264 µs of attention work, that is about **−187 µs per step** on this one layer.
- If S2 runs at FP8, S2 drops to about 6.5 µs: −194 µs.

## 2b. The same stages on all eight indexer layers

S2 and S3 are not specific to layer 20.

- Layers 2, 8 and 14 (ratio-2 sources, no candidates) score all L/2 positions densely and take a top 512 over them.
- Layers 24–36 score the 16,384 candidate positions and take a top 512.

So S3 is one radix-select routine over a row's logits that are spread across n CTAs:

- with n = 132 it is the grid select of layers 2, 8, 14 and 20;
- with n = 1 it is the current single-CTA select of `indexer.cu` and the in-launch C1i path;
- the same code, with the same deterministic tie rule, serves #463.

MEASURED vLLM windows, one per layer type, from `window_kernels.6c.txt`. MODEL launch times, with the window's boundary (all-reduce and mHC, about 16.3 µs) added back:

| Type | Layers | vLLM window | MODEL window | Arithmetic | Δ per step |
| --- | --- | --- | --- | --- | --- |
| C2s (ratio-2 source) | 2, 8, 14 | 171.6 | ≈ 87 | 48.6 + 1.2 index Q + 2.2 compressor (64 bf16 tiles, gated) + 1 ring/inserts + 6.5 S2 at L/2 + 11 S3 (top 512 only, same passes) + 16.3 | 3 × −85 = −254 |
| C1s (candidate source) | 20 | 280.7 | ≈ 93 | §2 roll-up 77 + 16.3 | −187 |
| C1i (candidate consumer) | 24, 28, 32, 36 | 195.5 | ≈ 68 | 48.6 + 1.2 index Q + 1.4 S2 on 16,384 positions (0.81 GFLOP at 60% of f16 peak) + 1 single-CTA select + 16.3 | 4 × −127 = −508 |
| All 8 | | 1577.5 | ≈ 627 | | **−950** |

- −950 µs is about 9.9% of a 9.6 ms step. Layer 20 alone (−187) is about 1.9%, so the case rests on S2 and S3 carrying to every indexer layer. That is why S3 is built once.
- The C1i row is the one H200 can check soonest: job 14 measures the C1i launch after the select fix, at 4K (14b) and 300K (14c). If its window comes out far above about 68, the C2s and C1s rows inherit the same error.
- si-spec's floor for these 8 layers is 168 µs/step (`h200-floor-2026-10-29.md`).

## 3. Steps, each behind the flag and checked before the next

1. **S1 producers, with the dense path left to vLLM.** `check_back_half.py --source` checks:
   - the compressed record, bytes equal to vLLM's `_fused_save_compress_norm` + `_rope_quant_insert` on the same input;
   - the index-K record, bytes equal to `_indexer_k_norm_rope_quant_store`.
2. **S2.** Logits within 1e-5 × the row max of an fp64 reference, up to L = 300K, synthetic, as `check_indexer.py` does.
3. **S3.**
   - The selected positions and blocks are exact sets against a CPU reference of vLLM's rules: NaN max, newest block pinned, −inf → −1.
   - The output is identical over graph replays.
   - Mutant: unpin the newest block.
4. **The layer.** The attention harness at 4K and 300K on layer 20. The topk deficit and the candidate-set Jaccard on layer 20 are compared against vLLM's run-to-run floor.
5. **End to end.** tok/s on the pinned setup, compared with and without the flag.

## 4. Risks

- **Exactness.** vLLM's logits are DeepGEMM FP8, which truncates its sums (`fp8-mma` note in `indexer.cu`). Exact f16 logits will disagree with vLLM at the boundary of both selections. The yardstick is vLLM's own set difference run to run, not equality.
- **Workspace.** It is sized to the longest causal length, `max_model_len` positions × 6 rows × 4 B. That is 24 MB at 1M, allocated once.
- **Hand-offs.** S3 adds about 6 grid-wide hand-offs. Their cost (1 µs each, MODEL) is the largest uncertainty in S3.

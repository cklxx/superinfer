# attn_layer — one SM90 megakernel for a DeepSeek V4.1 attention layer

Goal 3: the whole attention of a decoder layer, including compressor and
lightning indexer, as one persistent launch per layer on H200 (SM90), TP4,
decode steps (DSpark k=5 verify, M = 6 rows at c1). Base: vLLM v0.32.0 as
imported in `main` (62c3b60f). All `file:line` below are in this tree.

Numbers are MEASURED (with source) or MODEL (with the arithmetic). The 4.8 TB/s
HBM and 1979 TFLOPS dense FP8 used in MODEL lines are H200 spec peaks, not
measured; achieved bandwidth will be lower.

## 1. Boundary (agreed with si-moe, 2026-10-29)

- **Phase 1 (both flags default off, independent):** the kernel replaces
  `DeepseekV4Attention.forward` (`vllm/models/deepseek_v41/attention.py:659`)
  for decode. In: `x` bf16 [M, 5120], the attention-seam output (already
  `attn_norm`'d, `nvidia/model.py:565-584`), and `positions`. Out: the
  **TP-reduced** bf16 [M, 5120], exactly what `wo_b` + its module all-reduce
  return today. The TileLang FFN seam (`nvidia/model.py:599-617`) and si-moe's
  MoE stay as they are.
- **Phase 2 (deferred, needs a shared review of the peer-buffer epoch/lifetime
  ABI):** attention stops after publishing its **unreduced** bf16 `wo_b`
  partial [M, 5120] into a symmetric peer buffer. si-moe's layer kernel owns
  the rank-order fp32 reduce → bf16, the FFN mHC seam, the MoE and the MoE
  reduce (the split AMD mono uses in K2, `amd/mono/README.md:40-48`).
- Not in scope: the mHC seams, Engram (it sits in the seam,
  `nvidia/model.py:531-561`), prefill, mixed / PIECEWISE batches (stock path),
  the DSpark draft layers 40-42.

## 2. What runs today on H200 (decode, M = 6)

### 2.1 Execution context

- Model runner V2 (`serve.log:41`), compilation mode NONE, FULL_AND_PIECEWISE.
  A uniform 1 × 6 verify batch replays one **FULL** `torch.cuda.CUDAGraph`
  (`v1/worker/gpu/cudagraph_utils.py:316-338, 484-497`; 8 FULL sizes captured,
  `serve.log:504`). `@eager_break_during_capture` on
  `_sparse_indexer_and_attn` (`attention.py:985`) only breaks PIECEWISE
  captures (`compilation/breakable_cudagraph.py:103-118`), so at decode
  **the indexer and FlashMLA are inside the graph; no CPU work between
  kernels.** What we can win is kernel boundaries, serialization and bytes,
  not launch overhead.
- The short-context indexer branch (`attention.py:1482-1504`) is never
  captured (it requires a non-capturing stream), so the graph always runs the
  full logits path, even at 4K.
- Aux streams are live inside the FULL graph (graph branches):
  `aux_stream_list[0..2]` (`nvidia/model.py:694`); fan-out in
  `_run_parallel_input_projections` (`attention.py:932-983`, enabled for
  M ≤ 1024) and `maybe_execute_in_parallel` (`attention.py:871-900`).
- SM100-only paths that do **not** run on H200: mega attention
  (`nvidia/model.py:233-243`), fused WO-A (`nvidia/ops/o_proj.py:30-45`), the
  mHC overlap / CuTe all-reduce+mHC (`nvidia/ops/mhc.py:44-56`,
  `nvidia/model.py:696-699`), the 528 B MXFP8 KV record
  (`attention.py:122-129`), the fused RMSNorm+query quant
  (`common/ops/query_quant.py:135-151`).
- Attention class on SM90: `DeepseekV4FlashMLAAttention`
  (`nvidia/model.py:243`, `nvidia/flashmla.py:50`); indexer class: base
  `DeepseekV4Indexer` with `SparseAttnIndexer` (`indexer_sparse_logits`
  defaults False, `attention.py:1359-1398`).

### 2.2 Layer types (from `/data/tmp/ix/config.json`)

| Type | Layers | # | Compressor | Indexer | Compressed KV from | top-k from |
| --- | --- | --- | --- | --- | --- | --- |
| W  window only | 0, 1 | 2 | – | – | – | – |
| C2s ratio 2, kv + index source | 2, 8, 14 | 3 | ratio 2 (gated pool, state ring) | yes, owns K | self | self |
| C2 ratio 2 consumer | 3-7, 9-13, 15-19 | 15 | – | – | 2 / 8 / 14 | 2 / 8 / 14 |
| C1s ratio 1, kv + index + candidate source | 20 | 1 | ratio 1 (no gate) | yes, owns K, writes candidates | self | self |
| C1i ratio 1, index source | 24, 28, 32, 36 | 4 | – | yes, layer 20's K, reads candidates | 20 | self |
| C1 ratio 1 consumer | 21-23, 25-27, 29-31, 33-35, 37-39 | 15 | – | – | 20 | latest index source |

- Rule: `kv_source = max(kv_source_layer_ids ≤ l)`, `index_source =
  max(index_source_layer_ids ≤ l)` (`attention.py:343-348`); K ownership and
  candidates at `attention.py:437-481`.
- Engram is at layers **1 and 14** only (`engram_layer_ids`), not 1/2/8/14 as
  the brief reads the AMD README; it changes the seam, not the attention
  module. Layer 0 has the embedding-broadcast seam; layers 37-39 feed the
  DSpark aux capture at their seam. Draft layers 40-42 are ratio 0.
- 32 of 40 layers (W, C2, C1) run no compressor and no indexer.

### 2.3 Kernels per layer, in graph order

`[d]` default stream, `[a0]` / `[a1]` aux streams. Humming = MXFP8 linear via
`HummingMxfp8LinearKernel` (Humming outranks Marlin only on SM90,
`quantization/utils/humming/priority.py`; `kernels/linear/__init__.py:552-561`):
one `humming_gemm` kernel, W8A16 on SM90 (§2.5), no input-quant kernel.

**All types (the base chain):**

| # | Kernel | Launch site | In → out (M = 6, per rank) |
| --- | --- | --- | --- |
| 1 | Humming `fused_wqa_wkv` (replicated, `disable_tp`) | `attention.py:920` | bf16 [6,5120] → bf16 [6,1792] |
| 2 | Triton `fused_q_kv_rmsnorm` | `attention.py:795` | → `qr` bf16 [6,1280], `kv` bf16 [6,512] |
| 3 | Humming `wq_b` (column parallel) | `attention.py:930` | [6,1280] → bf16 [6,8192] = [6,16,512] |
| 4 | `fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel<bf16,64,..>` | `attention.py:1072`, `csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu:477` | Q GPT-J RoPE on dims 448-511, padded to 64 heads (48 zero) → bf16 [6,64,512]; writes the 584 B SWA record |
| 5 | Triton `compute_global_topk_indices_and_lens` (ratio > 0) | `nvidia/flashmla.py:188` | local top-512 → global slots + lens |
| 6-7 | FlashMLA SM90 sparse decode `splitkv_mla` (V4 format, h_q 64) + combine; the tile planner runs on the first layer of each type per step | `nvidia/flashmla.py:230`; `kdeps/src/FlashMLA` `csrc/api/sparse_decode.cpp:55-86` | 128 window keys (+ 512 compressed) → bf16 [6,64,512]; `num_sm_parts = 132 / 6` |
| 8 | Triton `FusedInvRopeFP8QuantKernel` (`quantize=False`) | `deepseek_v4/nvidia/ops/o_proj.py:66` | heads 0-15 → bf16 [2,6,4096] |
| 9 | cuBLAS `torch.bmm`, `wo_a` **dequantized to BF16 at load** (`EmulationMxfp8LinearKernel`, `serve.log:143`; `mxfp8/emulation.py:47-49`) | `deepseek_v4/nvidia/ops/o_proj.py:98` | [2,6,4096] × [2,4096,1024] → bf16 [6,2048] |
| 10 | Humming `wo_b` (row parallel) | `attention.py:746` | [6,2048] → bf16 [6,5120] partial |
| 11 | TP all-reduce (`RowParallelLinear`, `layers/linear.py:1780`), FlashInfer `allreduce_fusion` plain AR, mnnvl (`cuda_communicator.py:392-396`, `serve.log:38,310`) | | → reduced bf16 [6,5120] |

W layers: 10 kernels (no #5). C2 / C1 consumers: 11. Both plus the planner.

**Added on kv-source layers (2, 8, 14, 20)**, compressor (`compressor.py`):
`[a0]` cuBLAS `torch.mm` bf16 → fp32 `kv_score` [6,1024] (ratio 2) / [6,512]
(ratio 1) (`attention.py:954`); `[a0]` Triton `_fused_save_compress_norm`
→ bf16 latent [6,512], ratio 2 also updates the fp32 state ring
(`common/ops/fused_compress_quant_cache.py:94`); `[a0]` Triton
`_rope_quant_insert` → 584 B compressed record
(`fused_compress_quant_cache.py:255`), overlapped with the indexer on `[d]`.

**Added on index-source layers (2, 8, 14, 20, 24, 28, 32, 36)**, indexer
(`attention.py:1405-1525`, `layers/sparse_attn_indexer.py`):

| Kernel | Site | Notes |
| --- | --- | --- |
| `[a1]` `weights_proj` bf16 `F.linear` [6,5120] → [6,32] | `attention.py:968` | replicated |
| owns K only: `wk` bf16 `F.linear` [6,512] → [6,128]; Triton `_indexer_k_norm_rope_quant_store` | `attention.py:1426`, `common/ops/indexer_k_store.py:95` | writes rows with `(pos+1) % ratio == 0` |
| Humming indexer `wq_b` (replicated) [6,1280] → [6,4096] | `attention.py:1521` | |
| `fused_indexer_q_rope_quant`: CuteDSL `IndexerQFp8Kernel` if cutlass DSL imports, else Triton | `deepseek_v4/common/ops/fused_indexer_q.py:676-717` | → q e4m3 [6,32,128], weights fp32 [6,32] |
| fill `topk_indices_buffer[:6] = -1` | `layers/sparse_attn_indexer.py:566` | |
| DeepGEMM `fp8_fp4_paged_mqa_logits`, `clean_logits=False` | `sparse_attn_indexer.py:825` | → fp32 logits **[6, 1,048,576 / ratio]** (`max_model_len` is 1,048,576, `serve.log:7`) |
| layer 20: Triton `_block_scores` → `torch.topk(2048)` over 131,072 blocks a row → Triton `_store_candidates` | `sparse_attn_indexer.py:847`, `kernels/attention/dsa/candidate_blocks.py:14-190` | grid and `torch.topk` scale with `max_model_len`, not the context |
| layers 24-36: `_candidate_flags` → `_mask_candidates` (−inf over the full width) | `sparse_attn_indexer.py:857`, `candidate_blocks.py:192` | logits are still computed for every position first |
| `torch.ops._C.cooperative_topk` (8-CTA clusters, uses per-row lengths) | `layers/indexer_topk.py:318`, `csrc/cooperative_topk.cu:55-63` | → `topk_indices_buffer[:6,:512]` |

MEASURED (H200 profile, `/data/tmp/ix/node2/prof/target_seq.tsv`; kernels from
the seam to the all-reduce, planner included): layer 20 47 (its
`torch.topk(2048)` alone is 19 radix-select kernels, positions 650-668), C2s
25, C1i 21, C2 / C1 12, W 11. Per-step metadata
(outside the layers, on GPU): SWA indices/lens (`v1/attention/backends/mla/
sparse_swa.py:620-670`), compressed slot mapping (`sparse_mla.py:194-205`),
indexer decode metadata + DeepGEMM `get_paged_mqa_logits_metadata`
(`v1/attention/backends/mla/indexer.py:1414-1780`). We reuse these buffers.

### 2.4 Data formats

- **SWA and compressed KV record, V4 `fp8_ds_mla`** (SM90; the 528 B V4.1
  record is SM100-only, `attention.py:122-129`): per token 448 NoPE dims as
  e4m3 and 64 RoPE dims as bf16 (576 data bytes), then 7 UE8M0 scales (one per
  64 NoPE dims) and 1 pad byte, **584 B** in all. Within a page the data rows come first
  (`bs × 576`) and the scale rows follow (`bs × 8`)
  (`csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu:31-37, 390-445`).
  SWA cache: 32 tokens a block (`attention.py:564`). Compressed cache: 64-token
  KV blocks, `64 / ratio` states a page.
- **Indexer K cache, FP8:** 132 B per compressed position, 128 e4m3 + 4 B fp32
  power-of-two scale (`attention.py:98-100`); segregated in a page: values,
  then scales at `page + bs·128 + pos·4` (`indexer_k_store.py:192-208`); shares
  the physical block of the main KV, 576 B alignment.
- **`topk_indices_buffer`** int32 [4096, 512], one for all layers
  (`nvidia/model.py:704`): request-local compressed positions, −1 padded;
  written by each index source, read by every compressed layer until the next
  one. **`candidate_block_buffer`** int32 [4096, 2048]: request-local 8-position
  blocks, written by 20, read by 24-36.
- **Compressor state ring** (ratio 2): fp32 [kv | score] rows of the open group,
  `block_size = max(8, pow2 ≥ k + 2)` (`compressor.py:136-167`).

### 2.5 Numerics we must reproduce

- Humming's MXFP8 linears are **W8A16 on SM90**: below SM120,
  `check_and_fallback_input_schema` returns the bf16 input schema for
  group-scaled FP8 (`quantization/utils/humming/schema.py:345-354`), so the
  activation stays bf16 and only the weight is dequantized (`e4m3 · 2^e` is
  exact in bf16). MEASURED with vLLM's `HummingMxfp8LinearKernel` on `wo_b`
  shapes (local 4070, SM89, same branch; `check_back_half.py --humming` and a
  sweep over M = 1-64): 2.4e-3 rel from the bf16 W8A16 product, 2.7e-2 from
  the MXFP8-activation product. Weights: e4m3 [N, K] with e8m0 [N, K/32]
  (checkpoint 32 × 32 blocks expanded row-wise,
  `quantization/modelopt.py:2279-2326`).
- `wo_a`: the bf16 weight is exactly `e4m3 · 2^e` (exact in bf16), the
  activation stays bf16 → we can read the FP8 weight and dequantize in
  registers with the same products; only the accumulation order differs.
- Norms fp32 with `eps = 1e-20`; RoPE from vLLM's `cos_sin_cache` tensors
  (main θ, and the compress-rope θ = 160000 YaRN table for compressed rows and
  indexer K at `(pos // ratio) · ratio`); Q pad heads are zero.
- Indexer Q: GPT-J RoPE on dims 64-127, bf16 round trip, scale `2^ceil(log2(
  max(amax, 1e-4) / 448))`, weights `w · q_scale · 128^-0.5 · 32^-0.5`
  (CuteDSL folds the constants to exactly 0.015625, Triton multiplies twice:
  last-bit differences, so which path runs in the image must be checked).
- Logits `Σ_h w[h] · ReLU(q_h · k · k_scale)`; candidates: 8-column block max
  with NaN propagation, each row's newest block forced to +inf, `torch.topk`
  tie order, edge-column rule (`candidate_blocks.py:14-79, 132-133`).
- Attention: softmax with the attention sink, scale `512^-0.5`.

## 3. MODEL byte floors per rank

Per layer, base chain (FP8 values + e8m0 scales = N·K + N·K/32 bytes):
`fused_wqa_wkv` 1792·5120 → 9,461,760 B; `wq_b` 8192·1280 → 10,813,440 B;
`wo_b` 5120·2048 → 10,813,440 B; `wo_a` as vLLM reads it (bf16)
2·1024·4096·2 = 16,777,216 B, as FP8 + scales 8,650,752 B.

- vLLM: 47,865,856 B → **9.97 µs** at 4.8 TB/s. Ours with FP8 `wo_a`:
  39,739,392 B → **8.28 µs**. Over 40 layers the `wo_a` change alone is
  40 × 8,126,464 B = 325 MB a forward → 68 µs at 4.8 TB/s.
- kv-source extra: compressor bf16 1024·5120·2 = 10,485,760 B (ratio 2),
  5,242,880 B (layer 20). index-source extra: indexer `wq_b` 5,406,720 B +
  `weights_proj` 327,680 B.
- Indexer K read at the AgentX p50 context 308,930 tokens (132 B a position):
  ratio 2 154,465 → 20.4 MB (4.2 µs); ratio 1 308,930 → 40.8 MB (8.5 µs).
  vLLM reads the full context on all 8 index layers on **every** rank:
  3 · 20.4 + 5 · 40.8 = 265 MB a forward → 55 µs. Layer 20's logits FLOPs:
  308,930 · 32 · 128 · 6 · 2 = 15.2 GFLOP → 7.7 µs at 1979 TFLOPS.
- Sparse MLA KV read: ≤ 6 rows × 640 keys × 584 B = 2.2 MB a layer (≤ 0.5 µs).
- Logits materialization (fp32 [6, len]): 7.4 MB written at 308,930 on ratio-1
  layers, then read by top-k (and masked in place on 24-36).

**What vLLM's per-layer attention time actually is, we do not know yet**: it
needs the baseline nsys profile (§7). The floors above say the base chain is
bound by dependent small kernels, not bytes: about 47.9 MB, ~10 µs of
streaming, split over 14 kernels and an all-reduce.

## 4. The SM90 megakernel

### 4.1 Execution model

- One **persistent launch a layer**, 132 CTAs (one an SM, all resident), the
  AMD mono task-table model (`amd/mono/README.md:53-69`): a stage is a task
  table, CTA `b` runs tasks `b, b+132, ...`; consumers wait only on earlier
  stages (no deadlock while the grid is resident); device-scope flags tagged
  with a step epoch, so no clearing and no host hook; every argument a fixed
  device pointer (vLLM's cache tensors and persistent metadata buffers), so the
  launch is FULL-graph safe.
- A task issues its **weight loads before it polls its activations** (TMA bulk
  copies into shared memory). With 132 × 227 KB of shared memory (~30 MB), the
  `wo_a` + `wo_b` weights (19.5 MB FP8) can be resident in SMEM before the
  attention output exists; `wq_b` streams while `fused_wqa_wkv` is computing.
  The target is an HBM queue that never drains from launch to the reduce.
  Exception, MEASURED (back half, H200, cold L2): a CTA with dependent-load
  work (the MLA's key indices) issues its weight copies after it; issued at
  launch they slow those loads by 0.6-2.6 µs and the launch by 0.3-2.4 µs.
- Programmatic dependent launch: the kernel starts its weight prefetch while
  the TileLang seam kernel drains, and calls `griddepcontrol.wait` before
  reading `x`.
- GEMVs: weights as the M operand (swap A/B), M = 6 padded to N = 8,
  W8A16 as Humming runs them (§2.5): e4m3 → bf16 in registers, two
  `mma.sync` m16n8k16 bf16 a 32-group, then `acc += s_w · partial` in fp32.
  The products are exact; only the summation order differs.
- The 16 local heads are not padded to 64 (FlashMLA SM90 pads to h_q = 64,
  `nvidia/flashmla.py:67-74`).

### 4.2 Stages (one launch; `∥` = same stage, independent tasks)

| Stage | Work | Types |
| --- | --- | --- |
| S0 | prefetch weight tiles; every CTA stages the bf16 `x` [6,5120] in SMEM (W8A16, no quant) | all |
| S1 | `fused_wqa_wkv` 1792 rows ∥ compressor `wkv_wgate` (bf16, fp32 out) ∥ `weights_proj` 32 rows | all / kv-src / idx-src |
| S2 | each consumer CTA recomputes q/kv RMSNorm from the 1792 published values; one task writes the SWA record; one task runs compressor save/pool/norm + RoPE + 584 B insert, and (owns K) `wk` + K norm/RoPE/quant + 132 B store | all / kv-src |
| S3 | `wq_b` 8192 rows → Q RoPE ∥ indexer `wq_b` 4096 rows → index Q RoPE + FP8 + weights | all / idx-src |
| S4 | indexer logits + top-512 (§4.3) | idx-src |
| S5 | sparse MLA: tasks = (row, key split) over 128 window + 512 compressed keys from the two 584 B caches, 16 heads, sink, then split combine + inverse RoPE | all |
| S6 | `wo_a` 2048 rows → bf16 z → `wo_b` 5120 rows → bf16 partial, both W8A16 (FP8 weights dequantized in registers) | all |
| S7 | TP4 reduce (§4.4) | all |

Critical path: S0 → S1 (9.5 MB) → S2 → S3 (10.8 MB; the indexer `wq_b` runs
beside it) → [S4] → S5 → S6 (19.5 MB, pre-staged) → S7. On the 32 W / C2 / C1
layers S5 depends only on S3 and the KV insert: their top-k came from an
earlier layer, and its global-slot conversion moves into S0 because it does
not depend on `x`. On the 8 index-source layers **S4 is on the critical path**
between S3 and S5. At 4K it is small (≤ 0.6 MB of K). At 300K it is the
longest branch of the layer: layer 20 alone is 40.8 MB of K and 15 GFLOP.

### 4.3 The indexer stage

- Logits: A = index Q, 6 rows × 32 heads = 192 × 128 e4m3 (three m64 tiles),
  B = K tiles of 128 positions from the paged 132 B cache via TMA; fp32
  accumulate, `× k_scale`, ReLU, `Σ_h w[h]` in registers → 6 × 128 logits per
  tile, **never written to HBM**.
- Top-512 in the kernel: `topk_select.cuh`, a radix select on the fp32 bit
  patterns, 4 passes of 8 bits over all rows at once. Each pass adds every
  CTA's histogram to a global one, then one grid-wide hand-off, and every CTA
  picks the digit from the sum. Compaction scans per-CTA counts after a fifth
  hand-off; ties at the threshold are taken in position order. With one CTA it
  is the select of `indexer.cu` and the C1i launch. Replaces the `-1` fill, the fp32 logits
  tensor (allocated 6 × 1,048,576 / ratio), the cooperative top-k and, on the
  index layer itself, the global-slot kernel.
- Layer 20: the 8-column block max (NaN-propagating, newest block = +inf) and
  the top-2048 blocks come out of the same pass, over the context only,
  not over 131,072 blocks of `max_model_len`.
- Layers 24-36: logits only on the candidate blocks
  (2048 · 8 = 16,384 positions → 2.2 MB of K, vs 40.8 MB at 308,930). Exact:
  vLLM computes the same logits and then sets every non-candidate to −inf
  before its top-k (we replicate the edge-column rule,
  `candidate_blocks.py:132-133`).
- TP split (second step, after single-rank parity): the 4 ranks each score a
  quarter of the positions and push their local top-512 (score, index),
  6 × 512 × 8 B = 24.6 KB, to every peer; each rank merges 4 × 512 → 512. The
  top-k of a union of shard top-k sets is the global top-k, so this is exact
  apart from ties. MODEL: layer 20 at 308,930 goes from 40.8 MB / 15.2 GFLOP
  to a quarter of each a rank. It is worth it only at long context, so it is
  gated on `len // ratio`.
- Ties and stale columns: vLLM's set at the boundary depends on DeepGEMM's
  accumulation order, which we do not match bit for bit. The harness compares
  top-k sets and reports the logit gap at rank 512 (§6). A set mismatch at a
  boundary with gap ≈ 0 is not a bug.

### 4.4 The TP reduce

- Step 1: the kernel writes the bf16 partial and vLLM's existing
  `tensor_model_parallel_all_reduce` runs after it, the same reduce as
  baseline, so only our partial differs.
- Step 2: in-kernel: system-scope stores of (value, tag) pairs to every peer's
  symmetric buffer, rank-order fp32 sum → bf16 (the AMD mono reduce,
  `amd/mono/README.md:65-69, 85-86`). FlashInfer's mnnvl reduce order is not
  rank order, so outputs move by bf16 rounding; tolerance, not bits.
- Phase 2: stop after the push; si-moe's kernel owns the reduce (§1).

### 4.5 Order of work for deliverable 3

1. **Back half on all 40 layers:** S5-S7 (MLA + combine + inverse RoPE +
   `wo_a` FP8 + `wo_b`), consuming vLLM's Q, caches and top-k buffer. This
   replaces kernels 5-10 everywhere and carries the `wo_a` byte cut
   (`back_half.cu`, `check_back_half.py`).
2. **Front half:** S0-S3 in the same launch: kernels 1-4 and the compressor.
3. **Indexer** S4 for the 8 index-source layers, single rank, then the TP
   split. First (`indexer.cu`, SUPERINFER_ATTN_INDEXER=1): the candidate
   consumers 24-36 as a launch of their own, logits on the candidate blocks
   only (exact f16 mma sums) and the top-512 in the same launch. Second
   (SUPERINFER_ATTN_LAYER=1 with SUPERINFER_ATTN_INDEXER=1): the same
   layers as one launch with their front half (`back_half.cu`
   `idx_stage`). The index-Q `wq_b` tiles join the `wq_b` loop,
   `weights_proj` runs on four CTAs without MLA tasks, and index-Q RoPE and
   the FP8 quant are vLLM's `IndexerQFp8Kernel` arithmetic. Each row's last
   scoring CTA selects its top 512, and its compressed MLA keys wait on that
   row's counter. Layer 20 (candidate source) and 2, 8, 14 (ratio-2
   compressors) are next.
4. In-kernel reduce (§4.4 step 2), then the phase-2 hand-off with si-moe.

Each step is a flag value (default off), validated per layer type against
vLLM's module by the deliverable-2 harness before the next.

### 4.6 Upstream prior art: the GB300 specialized decode

vllm#61868 (merged 2026-10-21, after v0.32.0, so not in the pinned image),
with #63921 and #64364 stacked on it (open), adds a
`decode_backend: latency_specialized` executor. It is **GB300 (SM103) only**
(`specialized_decode/__init__.py:90`): tcgen05 CuTe DSL kernels, FlashInfer
TRT-LLM-gen, `FLASHINFER_MLA_SPARSE_DSV41` with plain 512 B FP8 KV rows and an
MXFP4 indexer with sparse logits. None of it runs on H200, and its KV and
indexer formats are not our baseline's. Sources read from `refs/pull/64364/head`
(5ea6ad6), `vllm/models/deepseek_v41/nvidia/specialized_decode/`. The parts that
carry over to SM90 as designs:

- Reported per-layer attention-half medians on GB300 (#64364 body, their nsys,
  not ours): plain layers 31.4 → 27.1 µs, indexer layers 63.0 → 50.4 µs; SGLang's
  megakernel 26.2-26.4 and 54.8-55.1 µs. Before #61868 a plain layer's
  attention was about 50 µs. These give the scale of the target on Blackwell.
- Sparse MLA (`attention/sparse_mla_cute.py`): a thread-block cluster per
  token, one CTA per 128 columns (5 CTAs at 640), chunk softmax, then (m, l)
  exchanged and partial O merged over distributed shared memory. SM90 has
  clusters and DSMEM, so this maps onto S5 with wgmma in place of tcgen05; it
  replaces FlashMLA's split-KV + combine pair.
- One sparse-index table per index source, reused by the following layers
  (−207 µs a step on GB300; our S0 conversion), and MLA reading request-local
  top-k directly on index layers (`LOCAL_SPARSE_MLA`).
- Candidate blocks selected over the valid columns only (−86 µs), and sparse
  logits on the candidate consumers (`indexer_sparse_logits`), as in §4.3.
- Top-k from BF16 logits on clusters (`decode_topk_cute.py`, 16 CTAs a row for
  layer 20's 1M-wide rows) and a vendored SGLang DeepSelect top-k. Their
  `VLLM_SD_SGL_TOPK` is not bitwise; ours must keep FP32 logits, which our
  baseline's top-k uses.
- Dense indexer rows sharded over the TP ranks from 12 rows. At c1 (6 rows)
  they keep every rank on every row; §4.3's position split is what covers c1.
- Q RoPE + FP8 inside the attention kernel and the KV write inside the q/kv
  norm kernel (`FUSED_Q_ROPE`, `NORM_KV_INSERT`), PDL triggers so `wq_b` and
  `wo_b` load weights before their wait, and L2 prefetch of a follower
  layer's KV rows: all match S2-S6 and the prefetch rule of §4.1.
- Their GB300 host loop was busy 4.95 of a 5.37 ms step, about 2.2 ms of it
  building attention metadata, until they recorded the metadata builds in CUDA
  graphs. On H200 the verify step is about 11.1 ms (MODEL: 3.51 × 3.17 ms
  ITL, common brief); whether the host bounds our step has to be read off the
  baseline profile.

## 5. Risks

- FlashMLA's SM90 split-KV kernel and its combine are tuned code; a
  hand-written 16-head sparse decode has to match it at 640 keys. It is a small
  part of the bytes, though, so the risk is latency, not bandwidth.
- Radix top-k across 132 CTAs needs five grid-wide waits inside the critical
  path of 8 layers.
- The SMEM-resident `wo_a` / `wo_b` plan needs ~19.5 MB of SMEM staging per
  layer. That competes with the S5 working set; fall back to L2
  prefetch (`cp.async.bulk.prefetch.L2`) if occupancy suffers.
- One launch per layer still leaves the seam and MoE launches between layers;
  the cross-layer weight prefetch belongs with the phase-2 hand-off.

## 6. Validation (deliverable 2, `superinfer/bench/attn_layer_check.py`)

TP4 in the pinned image, real checkpoint weights, a real KV / indexer state
built by prefilling a 4K and a ~300K (AgentX p50 308,930) prompt through vLLM,
then one M = 6 decode step per layer type (W, C2s, C2, C1s, C1i, C1).
Reference: vLLM's own `DeepseekV4Attention.forward` on the same inputs and
cache state (cache restored between runs). Compared:

- output [6, 5120] max / mean abs and rel error;
- the KV, compressed, indexer-K and compressor-state bytes written,
  **bit-exact**;
- the top-512 sets (exact match rate, logit gap at rank 512) and the
  candidate block sets;
- µs per layer, cold L2 (96 MB memset before each timed launch), ≥ 100 samples,
  vs the stock module's kernels in the same graph.

## 7. Not verified / open

- vLLM's per-layer attention µs on H200: needs the coordinator's baseline nsys
  profile (requested). Every speedup claim waits on it.
- Whether the image has the CuTe DSL (decides CuteDSL vs Triton indexer Q and
  their 0.015625 rounding difference); the image rootfs is not extracted here.
- Humming's GEMM kernel names and its accumulation order (JIT, not read).
- Whether `torch.bmm` into the strided `out=` view adds a copy kernel.
- The all-reduce backend chosen at runtime for [6, 5120] bf16 (FlashInfer is
  first in the dispatch list, `serve.log:38`; not traced on the node).
- vLLM's top-k output for rows with fewer than 512 finite scores (−1 vs
  arbitrary indices).
- All MODEL numbers use spec peaks; none is measured.

# TOX: the small toxic kernels in a DeepSeek-V4.1 decode step

Brief: `docs/brief-tox.md`. Branch `tox`, cut from `1d2c16b`. Tool: `bench/toxicity.py` (+ `bench/tox/`).
Artifacts: `artifacts/toxicity/`.

## Verdict

I counted every kernel one SM90 decode step launches. There are **4,137 launches per step at decode-b1**
(40 layers, the SM90 kernel profile), and they are not the kernels anyone would guess.

1. **`torch_sparse_decode` is the worst offender: 2,478 of the 4,137 launches (60%).** The SM90 profile's
   captured decode runs attention as a chain of 42–63 eager torch ops per layer
   (`attention_backend.py:87`). FlashInfer can't take over inside a CUDA graph because it plans on the host
   (`attention_backend.py:331`). Projected to H200 that chain is 1.59 of 6.22 ms per step (26%). Measured on
   the SM89 box it is 5.6 of 35.6 ms (16%).
2. **Layer 20's indexer reads all of `max_model_len` on every step.** C1 index pages are 128 tokens, and the
   SM90 paged DeepGEMM kernel requires 64. So `decode_index` falls back to `torch_candidate_mqa_logits` over
   every block-table page, not over the live context. That costs 0.33 GB per step at `max_model_len`
   128K, 2.6 GB at 1M, and 10.5 GB at decode-b32. Measured here: 6.1 ms of 41 ms per step at 1M.
3. **The mHC chain is the biggest purely-small fusion target.** It runs 7 kernels per sub-layer (559 per
   step). Three of them (`reduce_rmsnorm`, `split_mixes`, `sinkhorn`) move under 200 KB per step between
   them, so all they cost is launches. `mega_mhc` fuses the whole chain, but only on SM100. The in-tree
   `mhc_pre_big_fuse` covers only `hc_shifted=False`, and V4.1 defaults to `hc_shifted=True`.
4. **On H200, kernel count is the cost.** The step moves 18.1 GB, which is 3.8 ms at HBM peak. Its 4,137
   launches at the measured graph floor (0.60 µs) add 2.5 ms. Eager (no graph) launches cost 10.7 µs each
   on this box: the eager step is 68 ms against 35.6 ms graphed.
5. **What is already fused shouldn't be fused again.** RMSNorm and FP8 cast are already one kernel
   (`norm.py:65`, used at `hc.py:361` and `attn.py:463`). So are KV norm+rope+cast+store (`fused_transform.py`)
   and swiglu+cast. OPTFUSE's candidate (a) is therefore already done on V4.1's decode path. The only
   remaining fusion for that norm is folding it into the mHC post, which is target C below.

## Method: what is measured and what is bounded

`bench/tox/model.py` holds the decode graph, read from the source. Each op records its call site as an
anchor string, resolved to `file:line` at run time and tested to resolve (`test_every_call_site_resolves_to_its_anchor`).
It also records the layers it runs in, launches per call, first-order bytes per call, and any in-tree fused
equivalent. Layer topology comes from the real checkpoint config
(`tests/server/models/checkpoints/deepseek_v4_1/config.json`). Role selections come from
`deepinfer.platform.build_profile("sm90", ...)`, and the run fails if the kernel table drifts from what the
graph encodes.

`bench/tox/device.py` runs one full 40-layer step on the local GPU at the real shapes:

| op class | how it runs here | what that measures |
|---|---|---|
| torch fallbacks (`torch_sparse_decode`, `torch_candidate_mqa_logits`, `non_mx_index_query`, the eager casts) | **the in-tree code itself**, loaded from the deepinfer source with `ast` (no vendor imports, no copy) | real kernels, real launch counts, real bytes |
| GEMMs (DeepGEMM dense/grouped/einsum, BF16 gate/lm head) | one cuBLAS call at the op's (n, k, rows); FP8 via `torch._scaled_mm`; grouped/batched = one call over the stacked weights | the bytes and the single launch, not DeepGEMM's efficiency |
| TileLang / tile_kernels / DeepEP small kernels | one Triton launch moving the op's bytes | the launch plus the bytes, not the kernel's math (Sinkhorn's 20 serial iterations are not reproduced) |
| `deep_select.topk` | `torch.topk` over the live width | a stand-in; torch.topk is slower than a dedicated kernel |

Per op it reports:

- **launches**: from the source (vendor kernels: one per call) or **measured** for torch fallbacks, marked `(m)`.
- **ms/step here**: **measured on SM89**. Activation-sized programs are replayed back to back from a CUDA
  graph. Weight- and KV-reading programs are profiled after a read-only L2 flush and charged their launches
  at the measured graph floor. The per-op sum checks against one captured step: 37.4 vs 35.6 ms at decode-b1,
  96.5 vs 95.9 at b1-q6, 231.8 vs 232.0 at b32.
- **launch ms (x3.4us)**: the brief's estimate, launches × 3.4 µs. **Bound** (eager).
- **est ms (eager bound)**: launch estimate + bytes / H200 HBM peak (4.8 TB/s). **Bound.**
- **proj ms (graph)**: bytes / 4.8 TB/s + launches × the empty-kernel graph floor **measured** here (0.59 µs).
  A **projection**: it assumes H200's graph floor is no worse than SM89's.
- **graph**: whether the op's program survives `torch.cuda.graph` capture, **measured** by capturing each
  distinct program alone. All 59 do. The one path that can't be captured, FlashInfer's host-side plan, is
  kept out of capture by the code itself (`attention_backend.py:331`). It never runs in captured decode, so
  it has no row.

Measured on this box: device NVIDIA GeForce RTX 4070 Ti SUPER (sm89, 66 SMs, 48 MB L2), driver 615.71.09,
CUDA 12.8, torch 2.10.0+cu128, triton 3.6.0. The empty-kernel floor is 10.7 µs eager and 0.59 µs graph.

Not modelled:
- the sampler and per-step metadata preparation, which run outside the model forward;
- MTP/DFlash draft layers. `DEEPINFER_USE_NEXTN_DECODE` defaults to 5, which makes the main model verify 6
  tokens; `decode-b1-q6` covers that token count, not the draft layers;
- DeepEP and Engram cross-rank latency (one launch is a lower bound);
- routing skew. Routed experts touched per EP rank use the expected distinct count for uniform picks: 6 at
  b1, 26 at b1-q6, 47 at b32, out of 48.

## Candidates from the source

Every op that runs per decode token on the SM90 profile, in execution order. Launches are per call. "Fused
equivalent" names an in-tree kernel that already covers the op, and on which platform. The brief's list
maps as follows:

- **Norms:** `norm.sublayer`, `attn.q_a_norm`, `step.output_norm`, and the norms inside the
  `*_store`/`*_norm_rope` kernels.
- **RoPE:** `attn.q_b_norm_rope`, `attn.rope_conj`, `index.q_rope_cast`, and the KV stores.
- **Casts:** `attn.index_weights_cast`, `index.non_mx_query`, `index.psum_to_bf16`.
- **Quantization:** `attn.context_cast`, `attn.out_cast`, the `swiglu_*_cast` kernels, `index.kproj`.
- **Top-k:** `index.topk`, `index.block_topk`, `moe.topk_gate`.
- **Indexer remap:** `index.restore_candidates`, `index.convert_kv_index`.
- **KV insert:** `attn.kv_swa_store`, `compress.store`, `index.k_store`.
- **Residual adds:** there is no separate add. With mHC on, the residual is merged inside `mhc.post`.
- **`situ_and_mul`, `causal_conv1d`, `kpool_compress`:** not in the V4.1 decode path. They belong to
  Kimi-K3 and GLM-5.3, which have no kernel in this tree, so `--family` refuses them.

| op | callee | call site | layers (calls/step) | launches/call | fused equivalent in tree |
|---|---|---|---|---|---|
| `step.embed` | embed_tokens | `deepinfer/model_executor/models/deepseek.py:162` | once/step | 1 | none |
| `step.engram_hash` | tile_kernels.engram.engram_hash | `deepinfer/model_executor/models/deepseek.py:180` | once/step | 1 | none |
| `step.engram_fetch` | engram_runtime.fetch (DeepEP engram gather) | `deepinfer/model_executor/models/deepseek.py:188` | once/step | 1 | none |
| `step.expand_to_mhc` | tile_kernels.mhc.expand_to_mhc_fwd | `deepinfer/model_executor/models/v4_modules/hc.py:208` | once/step | 1 | deep_gemm.mega_mhc (deepinfer/model_executor/models/v4_modules/hc.py:272, SM100-only) fuses post+pre+norm+cast |
| `step.paged_logits_meta` | deep_gemm.get_paged_mqa_logits_metadata | `deepinfer/model_executor/models/v4_modules/index_attn.py:482` | once/step | 1 | none |
| `mhc.post` | tile_kernels.mhc.mhc_post_fwd | `deepinfer/model_executor/models/v4_modules/hc.py:224` | all 40 (79/step) | 1 | deep_gemm.mega_mhc (deepinfer/model_executor/models/v4_modules/hc.py:272, SM100-only) fuses post+pre+norm+cast |
| `mhc.apply_mix` | tile_kernels.mhc.mhc_pre_apply_mix_fwd | `deepinfer/model_executor/models/v4_modules/hc.py:345` | all 40 (80/step) | 1 | deep_gemm.mega_mhc (deepinfer/model_executor/models/v4_modules/hc.py:272, SM100-only) fuses post+pre+norm+cast |
| `mhc.prenorm_gemm` | deep_gemm.tf32_hc_prenorm_gemm | `deepinfer/model_executor/models/v4_modules/mhc_ops.py:113` | all 40 (80/step) | 1 | deep_gemm.mega_mhc (deepinfer/model_executor/models/v4_modules/hc.py:272, SM100-only) fuses post+pre+norm+cast |
| `mhc.reduce_rmsnorm` | tile_kernels.mhc.mhc_reduce_partials_and_rmsnorm_fwd | `deepinfer/model_executor/models/v4_modules/mhc_ops.py:138` | all 40 (80/step) | 1 | deep_gemm.mega_mhc (deepinfer/model_executor/models/v4_modules/hc.py:272, SM100-only) fuses post+pre+norm+cast; tile_kernels mhc_pre_big_fuse (deepinfer/model_executor/models/v4_modules/mhc_modeling.py:121) fuses reduce+split+sinkhorn+apply, hc_shifted=False only |
| `mhc.split_mixes` | tile_kernels.mhc.mhc_pre_split_mixes_fwd | `deepinfer/model_executor/models/v4_modules/hc.py:352` | all 40 (80/step) | 1 | deep_gemm.mega_mhc (deepinfer/model_executor/models/v4_modules/hc.py:272, SM100-only) fuses post+pre+norm+cast; mhc_pre_big_fuse (deepinfer/model_executor/models/v4_modules/mhc_modeling.py:121), hc_shifted=False only |
| `mhc.sinkhorn` | tile_kernels.mhc.mhc_sinkhorn_fwd | `deepinfer/model_executor/models/v4_modules/hc.py:360` | all 40 (80/step) | 1 | deep_gemm.mega_mhc (deepinfer/model_executor/models/v4_modules/hc.py:272, SM100-only) fuses post+pre+norm+cast; mhc_pre_big_fuse (deepinfer/model_executor/models/v4_modules/mhc_modeling.py:121), hc_shifted=False only |
| `norm.sublayer` | norm.norm_tl (RMSNorm + FP8 cast, return_bf16) | `deepinfer/model_executor/models/v4_modules/hc.py:361` | all 40 (80/step) | 1 | deep_gemm.mega_mhc (deepinfer/model_executor/models/v4_modules/hc.py:272, SM100-only) fuses post+pre+norm+cast |
| `engram.kv_proj` | fused_kv_projection (FP8 GEMM) | `deepinfer/model_executor/models/v4_modules/engram.py:150` | 1,14 | 1 | none |
| `engram.gate` | tile_kernels.engram.engram_gate_fwd | `deepinfer/model_executor/models/v4_modules/engram.py:152` | 1,14 | 1 | none |
| `attn.current_hidden_proj` | current_hidden_proj (BF16 GEMM, FP32 out on C2) | `deepinfer/model_executor/models/v4_modules/attn.py:498` | 2,8,14,20,24,28,32,36 | 1 | none |
| `attn.shared_hidden_kv_proj` | shared_hidden_kv_proj (BF16 GEMM) | `deepinfer/model_executor/models/v4_modules/attn.py:785` | 20 | 1 | none |
| `attn.index_weights_cast` | index_weights.bfloat16() | `deepinfer/model_executor/models/v4_modules/attn.py:511` | 2,8,14 | 1 | none |
| `attn.q_a_kv_swa_proj` | q_a_kv_swa_proj (FP8 GEMM) | `deepinfer/model_executor/models/v4_modules/attn.py:399` | all 40 | 1 | none |
| `attn.kv_swa_store` | fused_norm_rope_hadamard_cast_store_kvcache (SWA KV) | `deepinfer/model_executor/models/v4_modules/attn.py:438` | all 40 | 1 | already fused: norm+rope+cast+store |
| `attn.q_a_norm` | norm.norm_tl (q_a RMSNorm + FP8 cast) | `deepinfer/model_executor/models/v4_modules/attn.py:463` | all 40 | 1 | none |
| `attn.q_b_proj` | q_b_proj (FP8 GEMM) | `deepinfer/model_executor/models/v4_modules/attn.py:463` | all 40 | 1 | none |
| `attn.q_b_norm_rope` | fused_norm_rope_hadamard_cast_store_kvcache (q norm+rope) | `deepinfer/model_executor/models/v4_modules/attn.py:161` | all 40 | 1 | fused_norm_rope_attn_rope_cast.decode (deepinfer/model_executor/layers/attention_backend.py:346, SM100-only) absorbs it into attention |
| `compress.decode` | compress_and_update_state_decode | `deepinfer/model_executor/models/v4_modules/compress.py:111` | 2,8,14 | 1 | none |
| `compress.store` | fused_norm_rope_hadamard_cast_store_kvcache (compressed KV) | `deepinfer/model_executor/models/v4_modules/compress.py:148` | 2,8,14,20 | 1 | already fused: norm+rope+cast+store |
| `index.q_rope_cast` | fused_norm_rope_hadamard_cast_store_kvcache (index q rope+cast) | `deepinfer/model_executor/models/v4_modules/index_attn.py:245` | 2,8,14,20,24,28,32,36 | 1 | none |
| `index.non_mx_query` | non_mx_index_query: weights.float() * q_scale | `deepinfer/model_executor/models/v4_modules/index_attn.py:58` | 2,8,14,20,24,28,32,36 | 2 | none |
| `index.kproj` | KProject.linear (per_token_cast + FP8 GEMM) | `deepinfer/model_executor/models/v4_modules/index_attn.py:222` | 2,8,14,20 | 2 | none |
| `index.k_store` | fused_norm_rope_hadamard_cast_store_kvcache (index K) | `deepinfer/model_executor/models/v4_modules/index_attn.py:224` | 2,8,14,20 | 1 | already fused: norm+rope+cast+store |
| `index.candidate_init` | torch.full(block_candidate_idxs, -1) | `deepinfer/model_executor/models/v4_modules/index_attn.py:677` | 20 | 1 | none |
| `index.paged_logits` | deep_gemm.fp8_fp4_paged_mqa_logits | `deepinfer/model_executor/models/v4_modules/index_attn.py:544` | 2,8,14 | 1 | none |
| `index.torch_logits_dense` | torch_candidate_mqa_logits (all block-table pages) | `deepinfer/model_executor/models/v4_modules/index_attn.py:533` | 20 | 31 (torch, measured) | none |
| `index.torch_logits_candidate` | torch_candidate_mqa_logits (candidate blocks) | `deepinfer/model_executor/models/v4_modules/index_attn.py:533` | 24,28,32,36 | 31 (torch, measured) | none |
| `index.psum_to_bf16` | p_sum.to(torch.bfloat16) | `deepinfer/model_executor/models/v4_modules/index_attn.py:293` | 20 | 1 | none |
| `index.candidate_block_max` | candidate_block_max | `deepinfer/model_executor/models/v4_modules/index_attn.py:293` | 20 | 1 | none |
| `index.block_topk` | deep_select.topk (candidate blocks) | `deepinfer/model_executor/models/v4_modules/index_attn.py:294` | 20 | 1 | none |
| `index.topk` | deep_select.topk | `deepinfer/model_executor/models/v4_modules/index_attn.py:604` | 2,8,14,20,24,28,32,36 | 1 | none |
| `index.restore_candidates` | restore_candidate_indices_inplace | `deepinfer/model_executor/models/v4_modules/index_attn.py:615` | 24,28,32,36 | 1 | none |
| `index.convert_kv_index` | convert_kv_index | `deepinfer/model_executor/models/v4_modules/index_attn.py:618` | 2,8,14,20,24,28,32,36 | 1 | none |
| `attn.torch_sparse_decode` | torch_sparse_decode | `deepinfer/model_executor/layers/attention_backend.py:87` | all 40 | 42 (torch, measured) | fused_norm_rope_attn_rope_cast.decode (deepinfer/model_executor/layers/attention_backend.py:346, SM100-only); flashinfer_sparse_decode is eager-only |
| `attn.rope_conj` | apply_rotary (conjugate, in place) | `deepinfer/model_executor/models/v4_modules/attn.py:193` | all 40 | 1 | fused_norm_rope_attn_rope_cast.decode (deepinfer/model_executor/layers/attention_backend.py:346, SM100-only) |
| `attn.context_cast` | tile_kernels.quant.per_token_cast (context) | `deepinfer/model_executor/models/v4_modules/attn.py:200` | all 40 | 1 | fused_norm_rope_attn_rope_cast.decode (deepinfer/model_executor/layers/attention_backend.py:346, SM100-only) emits FP8 directly |
| `attn.wv_einsum` | deep_gemm.fp8_einsum bhr,hdr->bhd | `deepinfer/model_executor/models/v4_modules/attn.py:219` | all 40 | 1 | none |
| `attn.out_cast` | tile_kernels.quant.per_token_cast (out_proj input) | `deepinfer/model_executor/layers/linear.py:150` | all 40 | 1 | fp8_einsum_fp8_out emits FP8 directly (SM100-only, kernels.toml absorb_einsum) |
| `attn.out_proj` | out_proj (FP8 GEMM) | `deepinfer/model_executor/models/v4_modules/attn.py:230` | all 40 | 1 | none |
| `moe.gate_gemm` | gate (BF16 GEMM, FP32 out) | `deepinfer/model_executor/models/v4_modules/mlp.py:403` | all 40 | 1 | deep_gemm.bf16_mega_gate (deepinfer/model_executor/models/v4_modules/mlp.py:401, SM100-only) |
| `moe.topk_gate` | tile_kernels.moe.moe_topk_gate | `deepinfer/model_executor/models/v4_modules/mlp.py:403` | all 40 | 1 | deep_gemm.bf16_mega_gate (deepinfer/model_executor/models/v4_modules/mlp.py:401, SM100-only) |
| `moe.dispatch` | DeepEP dispatch | `deepinfer/model_executor/models/v4_modules/mlp.py:472` | all 40 | 1 | fp8_fp4_mega_moe (deepinfer/model_executor/models/v4_modules/mlp.py:552, SM100-only) |
| `moe.up` | m_grouped_fp8_fp4_gemm_nt_contiguous (gate_up) | `deepinfer/model_executor/models/v4_modules/mlp.py:425` | all 40 | 1 | none |
| `moe.swiglu_cast` | swiglu_forward_and_per_token_cast (routed) | `deepinfer/model_executor/models/v4_modules/mlp.py:439` | all 40 | 1 | already fused: swiglu+weight+cast |
| `moe.down` | m_grouped_fp8_fp4_gemm_nt_contiguous (down) | `deepinfer/model_executor/models/v4_modules/mlp.py:452` | all 40 | 1 | none |
| `moe.shared_up` | shared_gate_up_proj (FP8 GEMM) | `deepinfer/model_executor/models/v4_modules/mlp.py:523` | all 40 | 1 | none |
| `moe.shared_swiglu_cast` | swiglu_forward_and_per_token_cast (shared) | `deepinfer/model_executor/models/v4_modules/mlp.py:524` | all 40 | 1 | already fused: swiglu+cast |
| `moe.shared_down` | shared_down_proj (FP8 GEMM) | `deepinfer/model_executor/models/v4_modules/mlp.py:529` | all 40 | 1 | none |
| `moe.combine` | DeepEP combine (+ shared as bias) | `deepinfer/model_executor/models/v4_modules/mlp.py:504` | all 40 | 1 | fp8_fp4_mega_moe (deepinfer/model_executor/models/v4_modules/mlp.py:552, SM100-only) |
| `step.candidate_compact_lens` | get_candidate_compact_lens | `deepinfer/model_executor/models/v4_modules/index_attn.py:320` | once/step | 1 | none |
| `step.final_post` | tile_kernels.mhc.mhc_post_fwd (final) | `deepinfer/model_executor/models/deepseek.py:227` | once/step | 1 | none |
| `step.final_apply_mix` | tile_kernels.mhc.mhc_pre_apply_mix_fwd (final) | `deepinfer/model_executor/models/deepseek.py:230` | once/step | 1 | none |
| `step.output_norm` | norm.norm_tl (output RMSNorm) | `deepinfer/model_executor/models/deepseek.py:239` | once/step | 1 | none |
| `step.lm_head` | lm head (BF16 GEMM) | `deepinfer/model_executor/models/v4_modules/heads.py:22` | once/step | 1 | none |

## Per-kernel table, decode-b1 (the acceptance run)

```
$ scripts/gate.sh && .venv/bin/python bench/toxicity.py --family deepseek_v4_1 --shape decode-b1
```

The table is ranked by `est ms (eager bound)`. `--sort proj|measured` re-ranks it. `[torch]` marks an eager
torch fallback, and `(m)` a launch count measured on the device.

| # | kernel | site | kind | calls | launches | ms/step here | share here | launch ms (x3.4us) | est ms (eager bound) | proj ms (graph) | bytes | graph |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | torch_sparse_decode [torch] | layers/attention_backend.py:87 | attention | 40 | 2478 (m) | 5.611 | 15.0% | 8.425 | 8.533 | 1.593 | 519.8 MB | ok |
| 2 | m_grouped_fp8_fp4_gemm_nt_contiguous (gate_up) | models/v4_modules/mlp.py:425 | gemm | 40 | 40 | 9.621 | 25.7% | 0.136 | 1.319 | 1.207 | 5.7 GB | ok |
| 3 | m_grouped_fp8_fp4_gemm_nt_contiguous (down) | models/v4_modules/mlp.py:452 | gemm | 40 | 40 | 4.802 | 12.8% | 0.136 | 0.729 | 0.617 | 2.8 GB | ok |
| 4 | q_b_proj (FP8 GEMM) | models/v4_modules/attn.py:463 | gemm | 40 | 40 | 3.017 | 8.1% | 0.136 | 0.495 | 0.383 | 1.7 GB | ok |
| 5 | out_proj (FP8 GEMM) | models/v4_modules/attn.py:230 | gemm | 40 | 40 | 2.944 | 7.9% | 0.136 | 0.486 | 0.374 | 1.7 GB | ok |
| 6 | torch_candidate_mqa_logits (candidate blocks) [torch] | models/v4_modules/index_attn.py:533 | indexer | 4 | 124 (m) | 0.444 | 1.2% | 0.422 | 0.456 | 0.109 | 164.4 MB | ok |
| 7 | deep_gemm.fp8_einsum bhr,hdr->bhd | models/v4_modules/attn.py:219 | gemm | 40 | 40 | 2.311 | 6.2% | 0.136 | 0.416 | 0.304 | 1.3 GB | ok |
| 8 | shared_gate_up_proj (FP8 GEMM) | models/v4_modules/mlp.py:523 | gemm | 40 | 40 | 1.674 | 4.5% | 0.136 | 0.333 | 0.221 | 944.5 MB | ok |
| 9 | deep_gemm.tf32_hc_prenorm_gemm | models/v4_modules/mhc_ops.py:113 | small | 80 | 80 | 0.301 | 0.8% | 0.272 | 0.305 | 0.081 | 160.7 MB | ok |
| 10 | lm head (BF16 GEMM) | models/v4_modules/heads.py:22 | gemm | 1 | 1 | 2.111 | 5.6% | 0.003 | 0.279 | 0.277 | 1.3 GB | ok |
| 11 | tile_kernels.mhc.mhc_pre_apply_mix_fwd | models/v4_modules/hc.py:345 | small | 80 | 80 | 0.074 | 0.2% | 0.272 | 0.273 | 0.049 | 4.1 MB | ok |
| 12 | norm.norm_tl (RMSNorm + FP8 cast, return_bf16) | models/v4_modules/hc.py:361 | small | 80 | 80 | 0.073 | 0.2% | 0.272 | 0.273 | 0.049 | 2.9 MB | ok |
| 13 | tile_kernels.mhc.mhc_reduce_partials_and_rmsnorm_fwd | models/v4_modules/mhc_ops.py:138 | small | 80 | 80 | 0.067 | 0.2% | 0.272 | 0.272 | 0.048 | 152.0 KB | ok |
| 14 | tile_kernels.mhc.mhc_pre_split_mixes_fwd | models/v4_modules/hc.py:352 | small | 80 | 80 | 0.065 | 0.2% | 0.272 | 0.272 | 0.048 | 30.7 KB | ok |
| 15 | tile_kernels.mhc.mhc_sinkhorn_fwd | models/v4_modules/hc.py:360 | small | 80 | 80 | 0.065 | 0.2% | 0.272 | 0.272 | 0.048 | 10.2 KB | ok |
| 16 | tile_kernels.mhc.mhc_post_fwd | models/v4_modules/hc.py:224 | small | 79 | 79 | 0.073 | 0.2% | 0.269 | 0.270 | 0.049 | 7.3 MB | ok |
| 17 | shared_down_proj (FP8 GEMM) | models/v4_modules/mlp.py:529 | gemm | 40 | 40 | 0.901 | 2.4% | 0.136 | 0.234 | 0.122 | 472.5 MB | ok |
| 18 | q_a_kv_swa_proj (FP8 GEMM) | models/v4_modules/attn.py:399 | gemm | 40 | 40 | 0.773 | 2.1% | 0.136 | 0.213 | 0.101 | 367.4 MB | ok |
| 19 | torch_candidate_mqa_logits (all block-table pages) [torch] | models/v4_modules/index_attn.py:533 | indexer | 1 | 31 (m) | 0.707 | 1.9% | 0.105 | 0.174 | 0.087 | 328.7 MB | ok |
| 20 | gate (BF16 GEMM, FP32 out) | models/v4_modules/mlp.py:403 | gemm | 40 | 40 | 0.477 | 1.3% | 0.136 | 0.169 | 0.057 | 157.8 MB | ok |
| 21 | fused_norm_rope_hadamard_cast_store_kvcache (q norm+rope) | models/v4_modules/attn.py:161 | small | 40 | 40 | 0.035 | 0.1% | 0.136 | 0.137 | 0.025 | 5.3 MB | ok |
| 22 | tile_kernels.quant.per_token_cast (context) | models/v4_modules/attn.py:200 | small | 40 | 40 | 0.035 | 0.1% | 0.136 | 0.137 | 0.025 | 4.0 MB | ok |
| 23 | DeepEP combine (+ shared as bias) | models/v4_modules/mlp.py:504 | comm | 40 | 40 | 0.035 | 0.1% | 0.136 | 0.137 | 0.025 | 3.3 MB | ok |
| 24 | swiglu_forward_and_per_token_cast (routed) | models/v4_modules/mlp.py:439 | small | 40 | 40 | 0.037 | 0.1% | 0.136 | 0.137 | 0.025 | 2.8 MB | ok |
| 25 | DeepEP dispatch | models/v4_modules/mlp.py:472 | comm | 40 | 40 | 0.037 | 0.1% | 0.136 | 0.136 | 0.024 | 1.3 MB | ok |
| 26 | tile_kernels.quant.per_token_cast (out_proj input) | layers/linear.py:150 | small | 40 | 40 | 0.035 | 0.1% | 0.136 | 0.136 | 0.024 | 993.3 KB | ok |
| 27 | apply_rotary (conjugate, in place) | models/v4_modules/attn.py:193 | small | 40 | 40 | 0.035 | 0.1% | 0.136 | 0.136 | 0.024 | 665.6 KB | ok |
| 28 | swiglu_forward_and_per_token_cast (shared) | models/v4_modules/mlp.py:524 | small | 40 | 40 | 0.037 | 0.1% | 0.136 | 0.136 | 0.024 | 463.7 KB | ok |
| 29 | norm.norm_tl (q_a RMSNorm + FP8 cast) | models/v4_modules/attn.py:463 | small | 40 | 40 | 0.036 | 0.1% | 0.136 | 0.136 | 0.024 | 257.6 KB | ok |
| 30 | tile_kernels.moe.moe_topk_gate | models/v4_modules/mlp.py:403 | small | 40 | 40 | 0.035 | 0.1% | 0.136 | 0.136 | 0.024 | 187.2 KB | ok |
| 31 | fused_norm_rope_hadamard_cast_store_kvcache (SWA KV) | models/v4_modules/attn.py:438 | small | 40 | 40 | 0.034 | 0.1% | 0.136 | 0.136 | 0.024 | 72.6 KB | ok |
| 32 | fused_kv_projection (FP8 GEMM) | models/v4_modules/engram.py:150 | gemm | 2 | 2 | 0.525 | 1.4% | 0.007 | 0.072 | 0.067 | 314.8 MB | ok |
| 33 | non_mx_index_query: weights.float() * q_scale [torch] | models/v4_modules/index_attn.py:58 | small | 8 | 16 (m) | 0.035 | 0.1% | 0.054 | 0.054 | 0.010 | 4.6 KB | ok |
| 34 | current_hidden_proj (BF16 GEMM, FP32 out on C2) | models/v4_modules/attn.py:498 | gemm | 8 | 8 | 0.106 | 0.3% | 0.027 | 0.034 | 0.012 | 34.2 MB | ok |
| 35 | KProject.linear (per_token_cast + FP8 GEMM) | models/v4_modules/index_attn.py:222 | small | 4 | 8 | 0.025 | 0.1% | 0.027 | 0.027 | 0.005 | 271.5 KB | ok |
| 36 | deep_select.topk | models/v4_modules/index_attn.py:604 | small | 8 | 8 | 0.186 | 0.5% | 0.027 | 0.027 | 0.005 | 229.4 KB | ok |
| 37 | fused_norm_rope_hadamard_cast_store_kvcache (index q rope+cast) | models/v4_modules/index_attn.py:245 | small | 8 | 8 | 0.007 | 0.0% | 0.027 | 0.027 | 0.005 | 99.3 KB | ok |
| 38 | convert_kv_index | models/v4_modules/index_attn.py:618 | small | 8 | 8 | 0.007 | 0.0% | 0.027 | 0.027 | 0.005 | 65.5 KB | ok |
| 39 | restore_candidate_indices_inplace | models/v4_modules/index_attn.py:615 | small | 4 | 4 | 0.003 | 0.0% | 0.014 | 0.014 | 0.002 | 49.2 KB | ok |
| 40 | fused_norm_rope_hadamard_cast_store_kvcache (compressed KV) | models/v4_modules/compress.py:148 | small | 4 | 4 | 0.003 | 0.0% | 0.014 | 0.014 | 0.002 | 13.4 KB | ok |
| 41 | fused_norm_rope_hadamard_cast_store_kvcache (index K) | models/v4_modules/index_attn.py:224 | small | 4 | 4 | 0.003 | 0.0% | 0.014 | 0.014 | 0.002 | 1.6 KB | ok |
| 42 | deep_gemm.fp8_fp4_paged_mqa_logits | models/v4_modules/index_attn.py:544 | indexer | 3 | 3 | 0.003 | 0.0% | 0.010 | 0.011 | 0.002 | 1.7 MB | ok |
| 43 | compress_and_update_state_decode | models/v4_modules/compress.py:111 | small | 3 | 3 | 0.003 | 0.0% | 0.010 | 0.010 | 0.002 | 67.6 KB | ok |
| 44 | index_weights.bfloat16() | models/v4_modules/attn.py:511 | small | 3 | 3 | 0.003 | 0.0% | 0.010 | 0.010 | 0.002 | 576 B | ok |
| 45 | tile_kernels.engram.engram_gate_fwd | models/v4_modules/engram.py:152 | small | 2 | 2 | 0.002 | 0.0% | 0.007 | 0.007 | 0.001 | 266.2 KB | ok |
| 46 | shared_hidden_kv_proj (BF16 GEMM) | models/v4_modules/attn.py:785 | gemm | 1 | 1 | 0.014 | 0.0% | 0.003 | 0.004 | 0.002 | 5.3 MB | ok |
| 47 | p_sum.to(torch.bfloat16) | models/v4_modules/index_attn.py:293 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.004 | 0.001 | 786.4 KB | ok |
| 48 | tile_kernels.mhc.mhc_post_fwd (final) | models/deepseek.py:227 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 92.2 KB | ok |
| 49 | tile_kernels.mhc.mhc_pre_apply_mix_fwd (final) | models/deepseek.py:230 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 51.2 KB | ok |
| 50 | tile_kernels.mhc.expand_to_mhc_fwd | models/v4_modules/hc.py:208 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 51.2 KB | ok |
| 51 | norm.norm_tl (output RMSNorm) | models/deepseek.py:239 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 30.7 KB | ok |
| 52 | engram_runtime.fetch (DeepEP engram gather) | models/deepseek.py:188 | comm | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 24.6 KB | ok |
| 53 | candidate_block_max | models/v4_modules/index_attn.py:293 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 22.5 KB | ok |
| 54 | embed_tokens | models/deepseek.py:162 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 20.5 KB | ok |
| 55 | deep_select.topk (candidate blocks) | models/v4_modules/index_attn.py:294 | small | 1 | 1 | 0.007 | 0.0% | 0.003 | 0.003 | 0.001 | 10.2 KB | ok |
| 56 | get_candidate_compact_lens | models/v4_modules/index_attn.py:320 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 8.2 KB | ok |
| 57 | torch.full(block_candidate_idxs, -1) | models/v4_modules/index_attn.py:677 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 8.2 KB | ok |
| 58 | deep_gemm.get_paged_mqa_logits_metadata | models/v4_modules/index_attn.py:482 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 4.2 KB | ok |
| 59 | tile_kernels.engram.engram_hash | models/deepseek.py:180 | small | 1 | 1 | 0.001 | 0.0% | 0.003 | 0.003 | 0.001 | 64 B | ok |

### By op class, three configurations

The other runs are in `artifacts/toxicity/`. `decode-b1-q6` and `context-128k` are omitted from this table;
both are near decode-b1 and appear in the target table below.

| config | class | calls | launches | measured here ms (share) | est eager-bound ms (share) | proj graph ms (share) |
|---|---|---|---|---|---|---|
| decode-b1, max 128K | gemm | 372 | 372 | 29.28 (78.2%) | 4.78 (27.1%) | 3.74 (60.2%) |
| decode-b1, max 128K | torch fallback (attention, indexer) | 45 | 2633 | 6.76 (18.1%) | 9.16 (51.9%) | 1.79 (28.7%) |
| decode-b1, max 128K | small | 987 | 999 | 1.33 (3.5%) | 3.44 (19.4%) | 0.64 (10.3%) |
| decode-b1, max 128K | comm | 81 | 81 | 0.07 (0.2%) | 0.28 (1.6%) | 0.05 (0.8%) |
| decode-b1, max 128K | indexer (DeepGEMM paged) | 3 | 3 | 0.00 (0.0%) | 0.01 (0.1%) | 0.00 (0.0%) |
| decode-b1, max 1M | gemm | 372 | 372 | 29.47 (68.4%) | 4.78 (26.3%) | 3.74 (56.1%) |
| decode-b1, max 1M | torch fallback (attention, indexer) | 45 | 2635 | 12.17 (28.3%) | 9.65 (53.1%) | 2.25 (33.7%) |
| decode-b1, max 1M | small | 987 | 999 | 1.34 (3.1%) | 3.44 (18.9%) | 0.63 (9.5%) |
| decode-b1, max 1M | comm | 81 | 81 | 0.07 (0.2%) | 0.28 (1.5%) | 0.05 (0.7%) |
| decode-b1, max 1M | indexer (DeepGEMM paged) | 3 | 3 | 0.00 (0.0%) | 0.01 (0.1%) | 0.00 (0.0%) |
| decode-b32, max 128K | gemm | 372 | 372 | 158.07 (68.2%) | 18.39 (39.0%) | 17.35 (61.6%) |
| decode-b32, max 128K | torch fallback (attention, indexer) | 45 | 5307 | 71.03 (30.6%) | 24.80 (52.6%) | 9.89 (35.1%) |
| decode-b32, max 128K | small | 987 | 999 | 2.48 (1.1%) | 3.65 (7.7%) | 0.85 (3.0%) |
| decode-b32, max 128K | comm | 81 | 81 | 0.21 (0.1%) | 0.31 (0.6%) | 0.08 (0.3%) |
| decode-b32, max 128K | indexer (DeepGEMM paged) | 3 | 3 | 0.05 (0.0%) | 0.02 (0.0%) | 0.01 (0.0%) |

## Ranking by cost

Every row above is ranked by a number. The ones worth acting on, ordered by the H200 graph projection
(decode is captured):

| rank | op | launches/step | bytes/step | proj H200 ms (graph) | est ms (eager bound) | measured here ms |
|---|---|---|---|---|---|---|
| 1 | `torch_sparse_decode` (attention core) | 2,478 | 520 MB | 1.59 | 8.53 | 5.61 |
| 2 | routed grouped GEMM gate_up + down | 80 | 8.5 GB | 1.82 | 2.05 | 14.42 |
| 3 | q_b / out / Wv / shared / q_a dense FP8 GEMMs | 240 | 6.5 GB | 1.50 | 2.18 | 11.62 |
| 4 | mHC chain (7 ops) | 559 | 175 MB | 0.37 | 1.94 | 0.72 |
| 5 | `torch_candidate_mqa_logits` ×5 (dense + candidate) | 155 | 493 MB | 0.20 | 0.63 | 1.15 |
| 6 | the other small kernels (rope, casts, stores, gate top-k, swiglu+cast, …) | 440 | 17 MB | 0.27 | 1.50 | 0.61 |

GEMMs are weight streaming and are not small kernels. They are listed so the shares above have their
denominator. Among small and fallback kernels the order is fixed by launch count, because bytes are tiny. The
exceptions are the two torch fallbacks, which are also byte-heavy: their intermediates are fp32
materialisations of FP8 records.

## Optimization targets: the top 5

Savings are per decode step. "After" is the fused version's bytes at HBM peak plus its launches at the graph
floor, computed by the same formulas as the table, from the artifacts. "Measured here" is the cost on SM89 of
what the fusion removes. The rank is the mean projected saving over three configurations: b1 at
`max_model_len` 128K, b1 at 1M, and b32 at 128K.

| # | target | fusion / elimination | launches/step | expected saving, H200 graph proj | eager bound | measured here (SM89) | risk |
|---|---|---|---|---|---|---|---|
| A | `torch_sparse_decode` (`attention_backend.py:87`, all 40 layers) | One graph-capturable Triton sparse-MLA decode kernel. It reads the 528 B V4.1 FP8 records (512 E4M3 + 16 UE8M0) directly, dequantises in registers, takes SWA + compressed caches with -1 padding and the attention sink, and writes bf16 context. It can take the output RoPE-conjugate + per-token FP8 cast as an epilogue (the SM100 `fused_norm_rope_attn_rope_cast` shape), which absorbs target E | 2,478 → 40 | **1.57 ms (25.2%)** b1; 1.55 ms (23.2%) at 1M; **6.11 ms (21.7%)** b32; 2.03 ms (15.2%) b1-q6 | 8.39 ms (47.5%) | ≈5.6 of 35.6 ms (15.6%) | **High.** It is an attention kernel: sink semantics (base-e LSE) and two caches. Numerics need a torch-reference test at the 528 B format. It must stay capturable, so no host plan: that is exactly why the FlashInfer adapter (ATTN) doesn't help captured decode. Needs CR-TOX-1 |
| B | layer-20 dense indexer `torch_candidate_mqa_logits` over the whole block table (`index_attn.py:533`) | Bound the scan by the device-side `klen` and keep shapes static. In practice the `decode_index` kernel IDXD is writing must accept page 128 and stop at `klen` on device. A host-side trim to live blocks would change shapes under CUDA graphs, and the 128-token index page (block-wide `[data \| scales]`, `cache_common.py:321`) can't be viewed as two 64-token pages for DeepGEMM's SM90 kernel | 31 → ≤31 | 0.06 ms (1.0%) at 128K; **0.54 ms (8.2%) at 1M**; **2.06 ms (7.3%) b32** | 0.06–2.06 ms | 0.66 ms (1.9%) at 128K; **6.05 ms (14.7%) at 1M** | Low for correctness: columns past `klen` are already masked to −inf. Medium for delivery: it depends on IDXD's kernel covering the dense, page-128 case. Needs CR-TOX-3 |
| D | candidate-consumer indexer `torch_candidate_mqa_logits` (layers 24, 28, 32, 36) | One Triton kernel doing gather + FP8×scale + dot + relu + head-weighted sum over the candidate tokens, writing the logits row once (the IDXC `candidate_index` kernel) | 124 → 4 | 0.10 ms (1.7%) b1; **1.31 ms (4.6%) b32**; 0.27 ms (2.0%) b1-q6 | 0.44 ms (2.5%) | 0.43 ms (1.2%) | Medium. Owned by IDXC; the risk is its numerics against the fp32 reference, and the −inf ordering topk relies on |
| C | the mHC chain for `hc_shifted=True`: `mhc.post`, `apply_mix`, `prenorm_gemm`, `reduce_rmsnorm`, `split_mixes`, `sinkhorn`, `norm.sublayer` (`hc.py:224,345,352,360,361`, `mhc_ops.py:113,138`) | 7 → 3 kernels per sub-layer. (1) **post + apply_mix + RMSNorm + FP8 cast** in one row-wise kernel: the mix it applies is the previous sub-layer's, already known, so the sub-layer input is ready right after the post. (2) The TF32 prenorm GEMM stays. (3) **reduce + split + sinkhorn** in one kernel, the `mhc_pre_big_fuse` epilogue minus its apply. It is only consumed by the next sub-layer's post, so it can overlap the sub-layer | 559 → 239 | 0.19 ms (3.1%) b1; 0.22 ms (0.8%) b32 | **1.09 ms (6.2%)** | 0.28 ms of removed kernels (0.8%) | Low–medium. tile_kernels is a pip package, so the fusion lives in `superinfer/kernels/fused/` (Triton) with a torch reference including Sinkhorn's 20 fp32 iterations. `mega_mhc` (SM100) is the semantic oracle. Needs CR-TOX-2 |
| E | output RoPE-conjugate + context per-token FP8 cast (`attn.py:193`, `attn.py:200`) | One kernel that rotates the last 64 dims of each head in registers and emits FP8 + scales (OPTFUSE candidate b). It is absorbed for free if A takes it as an epilogue | 80 → 40 | 0.024 ms (0.4%) | 0.14 ms (0.8%) | 0.035 ms (0.1%) | Low. It is element-wise; its only constraint is matching `per_token_cast`'s 128-granularity FP32 scale layout. Removes a 4 MB/step bf16 round trip |

The next candidates would each remove under 0.03 ms (projected):
- the MoE gate GEMM + `moe_topk_gate` into one kernel (80 → 40 launches; `bf16_mega_gate` does it on SM100);
- the indexer chain: `index_weights.bfloat16()` → `weights.float()` → `* q_scale` is an fp32→bf16→fp32 round
  trip (`attn.py:511`, `index_attn.py:58`). The scale could fold into the q rope+cast epilogue, and
  `convert_kv_index` into the top-k epilogue (35 → 8 launches).

## Which configuration changes the picture

| config | step proj H200 (graph) | launches × floor | top small/fallback cost |
|---|---|---|---|
| decode-b1, 8K ctx, max 128K | 6.22 ms | 2.5 ms | `torch_sparse_decode` 1.59 ms |
| decode-b1, max 1M | 6.67 ms | 2.4 ms | `torch_sparse_decode` 1.57, layer-20 indexer 0.57 ms |
| decode-b1, 128K ctx, max 1M | 6.67 ms | 2.5 ms | same as above. The context barely moves anything, because attention reads top-k 512 and the indexer cost is set by `max_model_len` |
| decode-b1-q6 (MTP verify width) | 13.30 ms | 2.4 ms | `torch_sparse_decode` 2.07, layer-20 indexer 0.43 ms |
| decode-b32 | 28.17 ms | 4.0 ms | `torch_sparse_decode` 6.26, layer-20 indexer 2.26, candidate indexer 1.38 ms |

## H200 command

On an 8×H200 node, from the repo root, with a CUDA torch in the interpreter or in `.venv-gpu`:

```sh
.venv/bin/python bench/toxicity.py --family deepseek_v4_1 --shape decode-b1  --device-only
.venv/bin/python bench/toxicity.py --family deepseek_v4_1 --shape decode-b32 --device-only
.venv/bin/python bench/toxicity.py --family deepseek_v4_1 --shape decode-b1  --device-only --max-model-len 1048576 --out artifacts/toxicity/max-model-len-1m
```

`--device-only` refuses to run without a GPU. It gives every layer its own buffers, which is the full-size
fixture, and records the device in the artifact (`device`: name, `sm90`, SMs, L2, driver, CUDA, torch,
triton). Locally it ran with `--layers 6`; all 40 layers with distinct weights don't fit in 16 GB. What it does
not do yet: call the real tile_kernels / DeepGEMM / deep_select kernels. On H200 they import, but the
programs still use the surrogates above, so the vendor-kernel rows measure H200's bandwidth and launch floor
at those shapes, not those kernels. The torch fallbacks, which dominate the launches, are real either way.

## Acceptance

`scripts/gate.sh` exits **1**. It fails on 19 tests, all in `tests/server/lab/`, which fail identically on
the base commit `1d2c16b` before any change of mine. The cause is `lab/configs/m-spec.yaml`, merged with the
SPEC work: `ConfigError: m-spec.sweep.draft_lengths: unknown key`. These are outside TOX's paths, so I left
them alone. The import check and route table pass (`imported 50 modules`, `8 routes`).

```
$ scripts/gate.sh; echo $?                         # base 1d2c16b
19 failed, 1010 passed, 125 skipped, 1 warning
1
$ scripts/gate.sh; echo $?                         # this branch
19 failed, 1029 passed, 126 skipped, 1 warning
1
$ .venv/bin/python bench/toxicity.py --family deepseek_v4_1 --shape decode-b1; echo $?
no CUDA torch here; re-running under .venv-gpu/bin/python
## deepseek_v4_1 decode-b1: 1 tokens/step, context 8192, max_model_len 131072, 40 layers, SM90 kernel profile, shared buffers per layer
launches/step 4088  launch overhead 13.90 ms  est step (eager bound) 17.67 ms  bytes/step 18.1 GB  proj step (graph) 6.22 ms
device NVIDIA GeForce RTX 4070 Ti SUPER (sm89, driver 615.71.09, torch 2.10.0+cu128)  eager step 68.03 ms  graph step 35.64 ms (sum of per-op graphs 37.44 ms)  kernels 4137  empty launch 10.73 us eager / 0.60 us graph
...
wrote artifacts/toxicity/deepseek_v4_1-decode-b1.json
0
```

The shared `.venv` has no torch, so the script re-executes itself under `.venv-gpu/bin/python` when that
exists. Without it, or with `--static`, it prints the source estimate alone and still exits 0
(`artifacts/toxicity/static/`). `launches/step` (4,088) is the inventory's count, with the torch fallbacks at
their measured counts. `kernels` (4,137) is what the device run observed. The 49 extra are cuBLAS split-K
reduce kernels behind the BF16 GEMM surrogates (gate 40, current_hidden_proj 8, shared_hidden_kv_proj 1).
DeepGEMM's `bf16_gemm_nt` is one launch.

`.venv-gpu` install, on the mirrors in `docs/conventions-downloads.md`:

```sh
uv venv .venv-gpu --python 3.12
uv pip install --python .venv-gpu/bin/python --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/ torch==2.10.0+cu128   # mirror.sjtu.edu.cn
uv pip install --python .venv-gpu/bin/python pytest numpy                                                                      # pypi.tuna.tsinghua.edu.cn via ~/.config/uv/uv.toml
```

## Bookkeeping

- **Tests.** `tests/server`: 1,010 passed and 125 skipped before; 1,029 passed and 126 skipped after.
  That is 20 new tests in `tests/server/bench/test_toxicity.py` (19 torch-free, 1 skipped without torch; it
  passes under `.venv-gpu`). They pin:
  - every call site resolving to its anchor;
  - the V4.1 topology (2 SWA, 18 C2, 20 C1; KV sources 2/8/14/20; index sources; candidate source 20;
    consumers 24–36; engram 1/14);
  - the SM90 `decode_index` fallback on 128-token pages;
  - kernel-table drift;
  - calls and launches per step (4,088);
  - the dense indexer scaling with `max_model_len`;
  - experts touched;
  - shape parsing;
  - refusals;
  - `--layers`;
  - the static CLI artifact;
  - loading the in-tree torch fallback without vendor packages.
- **Files.**

  | file | lines |
  |---|---|
  | `bench/tox/model.py` (new) | 699 |
  | `bench/tox/device.py` (new) | 495 |
  | `bench/toxicity.py` (new) | 166 |
  | `bench/__init__.py`, `bench/tox/__init__.py` (new) | 0 and 1 |
  | `tests/server/bench/test_toxicity.py` (new) | 137 |
  | `docs/CHANGE-REQUESTS.md` | +14 |
  | `docs/reports/toxicity.md` | this file |
  | `artifacts/toxicity/*.json` | 6 runs |

  No file under `deepinfer/` or `vendor/` changed.
- **CHANGE-REQUESTS.** CR-TOX-1 (SM90 capturable sparse decode dispatch), CR-TOX-2 (third `mhc` option for
  `hc_shifted`), CR-TOX-3 (dense `decode_index` bounded by device `klen`).
- **Waiting on.** D-15: which KV format FlashMLA `ba89a34` reads decides whether target A can be a vendor
  kernel instead of a new one. D-3, D-6, D-12, D-16 are open and blocked nothing here.
- **Defects found in the tree (by the profiler, not fixed):**
  - the SM90 `decode_index` selection sends layer 20 (C1, page 128) to a torch path that is
    O(`max_model_len`) per step (`index_attn.py:530` builds candidates over `block_tables.shape[1]`);
  - the indexer weights make an fp32 → bf16 → fp32 round trip in two eager kernels per index layer
    (`attn.py:511`, `index_attn.py:58`).
- **Harness defects my own runs caught** (in `bench/tox/device.py`, fixed before the numbers above):
  - capturing cuBLAS GEMMs without a warmup on the capture stream cascaded into "every GEMM breaks
    capture";
  - subtracting two flush-dominated graphs read one op as 7 µs/step;
  - a dirty `fill_` flush inflated cold ops by 30% through write-backs.

  The read-only flush and the per-op sum check against the captured step are the result.

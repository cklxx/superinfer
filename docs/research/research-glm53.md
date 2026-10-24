# GLM-5.3-Flash on H200 (SM90) — kernel inventory

Researched against primary sources only: the HF `config.json` of `zai-org/GLM-5.3-Flash`, the
`zai-org/GLM-5` GitHub repo, `kvcache-ai/ktransformers` (cloned, `kt-kernel/` inspected in-tree),
`vllm-project/vllm` @ `main`, `flashinfer-ai/flashinfer` @ `main`, and the vLLM recipe page.
Every path below was fetched and returned HTTP 200, or is listed in the repo tree API for that
repo's `main`. Items I could **not** verify are in §7.

---

## 1. Model shape, from `config.json` (these drive every kernel dimension)

| Field | Value | Kernel consequence |
|---|---|---|
| `model_type` | `glm5_next` / `Glm5NextForConditionalGeneration` | vLLM model dir `vllm/models/glm5next/` |
| total / active | **320B / A18B** (README; recipe says ~321B) | — |
| `num_hidden_layers` | 45 (+1 MTP layer, `num_nextn_predict_layers: 1`) | 46 `self_attn` blocks in the checkpoint |
| `layer_types` | 34 × `linear_attention` + 11 × `deepseek_sparse_attention` | **not** plain KDA, not plain DSA — hybrid |
| `linear_attn_config` | `num_heads 64`, `head_dim 128`, `short_conv_kernel_size 4`, `gate_lower_bound -5.0`, `kda_layers [0,1,2,4,...,44]` | KDA needs a conv1d + gated delta-rule kernel |
| MLA | `kv_lora_rank 512`, `q_lora_rank 1536`, `qk_nope_head_dim 256`, **`qk_rope_head_dim 0`**, `v_head_dim 256`, `num_attention_heads 64`, `mla_use_nope: true` | **NoPE MLA** — no RoPE kernel in the attention path |
| indexer (DSA) | `index_n_heads 32`, `index_head_dim 128`, `index_topk 2048`, `index_kpool 4`, `index_kpool_compress true`, `index_kpool_always_select_tail true`, `indexer_rope_interleave true`, all 11 DSA layers `indexer_types: full` | top-k of 2048 out of up to 1M; k-pool compression + FWHT quant |
| MoE | `n_routed_experts 288`, `num_experts_per_tok 8`, `n_shared_experts 1`, `moe_intermediate_size 2048`, `intermediate_size 12288`, `first_k_dense_replace 3`, `scoring_func sigmoid`, `topk_method noaux_tc`, `moe_router_dtype float32`, `routed_scaling_factor 2.5`, `norm_topk_prob true`, `swiglu_limit 10.0` | routed GEMM K=4096→N=2×2048; router must run fp32 with `e_score_correction_bias` |
| mHC | `mhc true`, `hc_mult 4`, `hc_eps 1e-6`, `hc_sinkhorn_iters 20` | manifold hyper-connections: 4 residual streams + 20-iteration Sinkhorn |
| quant | `quant_method fp8`, `fmt e4m3`, `activation_scheme dynamic`, `weight_block_size [128,128]`, ~1509 `modules_to_not_convert` | W8A8 block-wise FP8; router/norms/conv/`A_log`/`dt_bias` stay bf16/fp32 |
| context | `max_position_embeddings 1048576` | 1M ctx, hence sparse attention + hybrid KV |

Two facts that contradict the brief as given: the attention is **NoPE sparse MLA + KDA**, not
"MLA or standard"; and the `zai-org/GLM-5` repo **ships no kernels at all** (see §7).

---

## 2. Kernel inventory

Precision column = the dtype the kernel actually operates in for this checkpoint.
"SM90" column: `native` = Hopper code path exists; `portable` = arch-agnostic (Triton/CUDA C, runs on SM90);
`Blackwell-only` = hard-gated to cc 10.x/12.x.

### 2.1 Linear attention (KDA) — 34 layers

| # | Kernel — repo + path | Computes | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| 1 | `vllm-project/vllm` `vllm/models/glm5next/common/kda.py` (dispatcher, `_resolve_kda_prefill_backend`) | picks FlashKDA vs Triton per capability; requires `major in (9,10,12)` + bf16 + `head_dim==128` | bf16 | native (dispatch only) | — |
| 2 | `vllm-project/FlashKDA` (external, pinned `GIT_TAG 17a037d98da546deb4591e967cf961a43c034d8b`), built via `vllm` `cmake/external_projects/flashkda.cmake`, entry `_flashkda_C.fwd(q,k,v,g,beta,scale,out,workspace,A_log,dt_bias,lower_bound,initial_state,final_state,cu_seqlens,checkpoint_state,checkpoint_offsets)` (`vllm` `csrc/flashkda_registration.cpp`) | fused chunked KDA **prefill**: gated delta-rule intra-chunk attention + inter-chunk state recurrence; "~2–4× faster on SM90/SM10x/SM12x" per the dispatcher docstring | bf16 (SM90 build is `9.0a`) | **native** — `FLASH_KDA_SUPPORT_ARCHS` appends `9.0a` for CUDA ≥12.0 | — |
| 3 | `vllm` `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` → `chunk_kda_with_fused_gate` (`chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter`, `..._intra_sub_intra`, `recompute_w_u_fwd_kernel`, `chunk_gla_fwd_kernel_o`) | same KDA prefill in Triton; the fallback when FlashKDA is unavailable or `kda_prefill_backend=triton` | bf16, `tl.dot` (TF32 opt-out in `chunk_gla_fwd_kernel_o`) | portable | **this is the fallback** |
| 4 | `vllm` same file → `fused_recurrent_kda` / `fused_recurrent_kda_fwd` (`num_warps=1`) | KDA **decode**: one-token recurrent state update, reads/writes the SSM state cache | bf16 state + bf16 q/k/v | portable | — |
| 5 | `vllm` `csrc/kimi_k3/fused_kda_decode_kernel.cu` (guards `#if __CUDA_ARCH__ >= 900`) | CUDA decode kernel for KDA (Kimi-K3 origin, shared with `vllm/models/kimi_k3/nvidia/kda.py`) | bf16 | **native** (≥900) | Triton `fused_recurrent_kda` |
| 6 | `vllm` `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` | the `short_conv_kernel_size=4` depthwise conv1d over q/k/v before the delta rule | bf16 | portable | — |
| 7 | `vllm` `vllm/third_party/flash_linear_attention/ops/kda.py` | vendored FLA ops incl. `FusedRMSNormGated` (the `o_norm` gated RMSNorm on KDA output) | bf16 | portable | — |
| 8 | `vllm` `vllm/model_executor/layers/mamba/kda_checkpoint.py`, `mamba/ops/{scatter_states,gather_initial_states}.py` | KDA state checkpointing / paged SSM-state gather-scatter for chunked prefill + prefix cache | bf16 | portable | — |

### 2.2 Sparse / NoPE MLA — 11 layers (`deepseek_sparse_attention`)

| # | Kernel — repo + path | Computes | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| 9 | `vllm` `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py` (backend name `FLASHINFER_MLA_SPARSE_SM90`) | **the SM90 sparse-MLA backend.** Wraps FlashInfer `BatchMLAPagedAttentionWrapper`; `page_size=1` so the per-token top-k indices *are* the page table — one varlen row per query token, `causal=False` | **q bf16, KV cache E4M3 fp8** with in-kernel dequant to BF16 in smem (or BF16 cache) | **native** (this file's only purpose) | — |
| 10 | `flashinfer-ai/flashinfer` `flashinfer/mla/_batch_mla/_wrapper.py` + `_backends/fa3_backend.py`, native side `csrc/batch_mla_sm90_{plan,run,binding}.cu`, headers `include/flashinfer/attention/hopper/prefill_sm90.cuh`, `include/flashinfer/attention/mla_hopper.cuh` | MLA paged attention (decode + prefill) over the 512-d compressed KV latent, `head_dim_kpe=0` NoPE variant added in FlashInfer 0.6.18 | BF16 q / E4M3-FP8 KV | **native** (`_sm90` kernels + FA3 path) | — |
| 11 | `flashinfer` `flashinfer/mla/_batch_mla/_backends/{cutlass,cutile,cute_dsl_modular,cute_dsl_monolithic,xqa,trtllm_gen,fa2}_backend.py` | alternate MLA backends behind the same wrapper, selected by `_auto_policy.py` / `_capabilities.py` | mixed | `fa2` = SM80/90; `trtllm_gen`/`cute_dsl` mostly Blackwell | wrapper auto-selects `fa3` on SM90 |
| 12 | `vllm` `vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py` (`supports_compute_capability → major == 10`) and `flashinfer_mla_sparse_sm120.py` | TRTLLM-Gen / SM120 sparse MLA — packed paged KV, masked-MHA path | FP8/FP4 KV | **Blackwell-only** | use #9/#10 |
| 13 | `flashinfer` `flashinfer/mla/_sparse_mla_sm120/{_api,_execution,_cake_dsv4_nvfp4,_dsv4_nvfp4}.py`, `include/flashinfer/attention/sparse_mla_sm120/*` (≈60 .cuh: `kernels/dsv4_nvfp4/decode.cuh`, `kernels/fp8_prefill/prefill_mg.cuh`, `compute/online_softmax.cuh`, …), `include/flashinfer/attention/blackwell/sm100_mla_*.hpp` | DSA/DSV4 sparse MLA and truncated-sparse MLA with NVFP4 KV | NVFP4 / MXFP8 | **Blackwell-only** (SM100/103/120/121) | #9/#10 |
| 14 | `flashinfer` `flashinfer/msa_ops/` — `_sm90_dispatch.py`, `cake_hopper_sm90.py`, `cute_dsl/sparse_decode_sm90.py`, `sparse_prefill_sm90.py`, `sparse_prefill_single_sm90.py`, `proxy_score_{decode,prefill}_sm90.py`, `topk_select_sm90.py` | generic sparse-attention suite: sparse decode/prefill, proxy scoring, top-k selection. `_sm90_dispatch.py` routes to Cake Hopper programs vs CuTe DSL SM90 kernels; bf16 q only; explicit ragged-page correctness bound `_MPG_UNION_MAX = 800` | bf16 q; fp8 or bf16 index cache | **native on SM90** | note: package docstring in `msa_ops/__init__.py` still advertises *only* SM100/103/120/121 — the SM90 dispatch is newer than the docstring. Verified in use by MiniMax-M3 (`vllm/models/minimax_m3/nvidia/indexer_msa.py`); **not** confirmed as GLM-5.3-Flash's path |
| 15 | `vllm` `vllm/v1/attention/backends/mla/prefill/{flashinfer,flash_attn,trtllm_ragged}.py` + `vllm/model_executor/layers/attention/sparse_mla_attention.py` | dense-MHA prefill when `prefill_max_seq_len <= index_topk` (i.e. short-context prefill skips sparsity); `_use_dense_mha_prefill`, `_is_masked_mha_available` | bf16; the FA4 masked-MHA fast path is cc-10.x-gated | portable via flashinfer/flash-attn prefill | sparse path #9 |
| 16 | `vllm` `vllm/v1/attention/ops/merge_attn_states.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py` | LSE-weighted merge of partially-offloaded / DCP-split attention states; `_merge_dcp_topk_global` | fp32 LSE + bf16 | portable | — |

### 2.3 DSA indexer (top-k 2048 of 1M) — the long-context critical path

| # | Kernel — repo + path | Computes | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| 17 | `vllm` `vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py` (+ `vllm/utils/deep_gemm.py` bindings `_fp8_paged_mqa_logits_impl`, `_fp8_fp4_paged_mqa_logits_impl`, `_fp8_fp4_sparse_mqa_logits_impl`) | indexer score: per-query-head dot of the 128-d index q against the pooled key cache → logits over the whole context, block-sparse | FP8 E4M3 q + FP8 KV; fp32 accumulate | **native** — DeepGEMM is documented "only Hopper and Blackwell" in `is_deep_gemm_supported()` | Triton indexer (`vllm/model_executor/layers/sparse_attn_indexer.py`) |
| 18 | `vllm` `vllm/model_executor/layers/indexer_topk.py` (`get_indexer_topk`), `csrc/persistent_topk.cuh`, `csrc/cooperative_topk.cu`, `csrc/cooperative_topk_overflow.cuh`, `csrc/topk_histogram_4096.cuh` | select top-2048 slots per query from the indexer logits (persistent / cooperative / histogram-radix kernels); `--sparse-indexer-topk-backend {auto,hisa,aiter,…}` | fp32 logits → int32 indices | portable CUDA | — |
| 19 | `flashinfer` `flashinfer/topk.py` (`topk_clusters_exact`, `topk_clusters_page_table_transform`, `topk_clusters_ragged_transform`, `_resolve_graph_safe_backend`), `flashinfer/topk_varlen/kernels/{radix_topk,gvr2_topk_decode,gvr_topk_decode_lb}.py` | same top-k, cluster/CUB/radix backends, CUDA-graph safe | fp32 → int32 | portable (CUB/clusters) + `msa_ops/cute_dsl/topk_select_sm90.py` for the SM90 fused variant | — |
| 20 | `vllm` `vllm/models/glm5next/nvidia/ops/kpool_compress.py` | **GLM-5.3-Flash-specific**: `fwht128_quant_fp8` (128-point Walsh–Hadamard transform + FP8 quant, `_hadamard128`, `_fwht_quant_kernel`) and `kpool_compress_and_write_cache` (`_kpool_softmax_rotate_write_cache_kernel`) — implements `index_kpool=4`, `index_kpool_compress`, `index_kpool_always_select_tail`. Packs 4 KV positions into one index slot with a rotating softmax before write | input bf16 → **FP8 E4M3** + UE8M0 scales (`pack_ue8m0_x4`) | portable Triton (CPU/AMD siblings in `glm5next/{amd,}/…`) | — |
| 21 | `vllm` `vllm/models/glm5next/{sparse_indexer.py,common/sparse_indexer.py}` | indexer orchestration: `sparse_attn_indexer_kpool`, `_decode_topk_seq_lens`, DCP top-k exchange | mixed | portable | — |

### 2.4 MoE — 288 routed experts, top-8, +1 shared

| # | Kernel — repo + path | Computes | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| 22 | `vllm` `vllm/model_executor/layers/fused_moe/oracle/fp8.py` (`_get_priority_backends`) | backend selection. **Explicit Hopper rule**: `is_device_capability(90)` + `kFp8Dynamic128Sym` activations + `kFp8Static128BlockSym` weights (= this checkpoint) → prefer `TRITON` at `ep_size==1`, `FLASHINFER_CUTLASS` at `ep_size>1` | — | native (dispatch) | — |
| 23 | `vllm` `vllm/model_executor/layers/fused_moe/experts/triton_cutlass_moe.py` (`Fp8MoeBackend.VLLM_CUTLASS` = TRITON front-end over cutlass GEMM) | fused routed MoE: permute → grouped FP8 GEMM ×2 (gate/up, down) → SwiGLU → unpermute+reduce, block-scaled 128×128 | weights FP8 E4M3, activations dynamic FP8 per 128-group, accumulate fp32 | **this is the SM90 default at TP** | — |
| 24 | `vllm` `vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py` | same fused MoE via FlashInfer CUTLASS grouped GEMM | FP8 block | **SM90 default at EP>1** | Triton (#23) |
| 25 | `vllm` `csrc/quantization/w8a8/cutlass/moe/grouped_mm_c3x_sm90.cu` + `grouped_mm_c3x.cuh` (+ `get_group_starts.cuh`) | the grouped/masked GEMM itself: CUTLASS `KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum`, `ArchTag Sm90`, TileShape `64×256×128`, ClusterShape `1×2×1`, M∈(16,∞) | FP8 E4M3 in, BF16/FP16 out, fp32 accum, per-128-block scales | **native** | Blackwell sibling `grouped_mm_c3x_sm100.cu`, `sm120` variants |
| 26 | `vllm` `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` → `m_grouped_fp8_gemm_nt_contiguous`, `m_grouped_fp8_fp4_gemm_nt_contiguous` (`vllm/utils/deep_gemm.py`) | contiguous-layout contiguous-grouped FP8 GEMM (DeepGEMM), requires `M,N,K` and block shape alignment (`_valid_deep_gemm`, `_valid_deep_gemm_shape`) | FP8 E4M3, fp32 scales (E8M0 only on Blackwell — `is_deep_gemm_e8m0_used`) | **native** ("only Hopper and Blackwell GPUs are supported") | #23/#25 |
| 27 | `vllm` `vllm/model_executor/layers/fused_moe/{fused_moe.py,modular_kernel.py,layer.py}`, `moe_align_block_size.py`, `moe_permute_unpermute.py`, `topk_weight_and_reduce.py`; C++ `csrc/moe/{moe_align_sum_kernels.cu,fused_globalize_align_block_size.cu,moe_permute_unpermute_op.cu,permute_unpermute_kernels/*}` | alignment/permute/unpermute scaffolding + the non-modular fused fallback kernel (`invoke_fused_moe_kernel`, Triton) | bf16/fp8 | portable Triton + CUDA | `fused_moe.py` Triton kernel |
| 28 | `vllm` `vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py` → `csrc/moe/grouped_topk_kernels.cu`, `csrc/moe/moeTopKFuncs.cuh` | `noaux_tc` routing: **sigmoid** scores + `e_score_correction_bias`, group-limited top-8 of 288, `norm_topk_prob` renormalize, `routed_scaling_factor 2.5` | **fp32 router logits** (`moe_router_dtype: float32`) | portable CUDA | `fused_topk_bias_router.py` |
| 29 | `vllm` `vllm/model_executor/layers/fused_moe/router/{fused_topk_router.py,fused_topk_bias_router.py,gate_linear.py,bf16x3_router_gemm_cutedsl.py}` → `csrc/moe/topk_softmax_kernels.cu` | router GEMM (4096→288) + fused top-k/softmax; `bf16x3` emulates the fp32 router GEMM with 3 bf16 products | fp32 (bf16x3 emulation or true fp32) | `bf16x3_router_gemm_cutedsl` is CuTe-DSL (Blackwell-oriented); CUDA `topk_softmax_kernels.cu` is portable | true-fp32 GEMM + `topk_softmax_kernels.cu` |
| 30 | `vllm` `vllm/model_executor/layers/fused_moe/runner/shared_experts.py` | the `n_shared_experts: 1` branch (dense FFN, `intermediate_size 12288`) run alongside routed experts | FP8 block GEMM | portable | — |
| 31 | `flashinfer` `flashinfer/moe_ep/kernel_src/sm90/push_style_megamoe/src/fp8_gemm/{fp8_moe_fc1_fused.cuh,fp8_moe_launcher.cuh,fp8_moe_scheduler.cuh,fp8_moe_jit.cuh}`, `.../sm90/pull_style_cutedsl_megakernel/`, `include/flashinfer/megamoe/sm90_{nvfp4,mxfp4}_mega_moe{,_fused}.cuh`, `include/flashinfer/megamoe/detail/mma_sm90.cuh` | **megaMoE / MoE-EP megakernel**: routing + dispatch + grouped FP8 GEMM + activation + combine fused into one persistent kernel with P2P a2a | FP8 (and NVFP4/MXFP4 on SM90 via wgmma) | **native on SM90** | vLLM #23/#25 per-expert loop |
| 32 | `flashinfer` `include/flashinfer/fused_moe/hash_topk.cuh`, `flashinfer/fused_moe/hash_topk.py`, `include/flashinfer/trtllm/fused_moe/RoutingKernelTopK.cuh` | TRT-LLM-derived fused-MoE routing kernels | fp32/bf16 | portable | — |
| 33 | `vllm` `vllm/model_executor/layers/fused_moe/prepare_finalize/{no_dp_ep,naive_dp_ep,deepep_ht,deepep_ll,deepep_v2,moonep,nixl_ep}.py` | EP dispatch/combine (all-to-all) surrounding the expert GEMM | FP8/BF16 | portable (NCCL/DeepEP are SM90-capable) | `no_dp_ep.py` |

### 2.5 Dense FP8 GEMM, dequant and quant (all linear layers)

| # | Kernel — repo + path | Computes | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| 34 | `vllm` `csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8.cu` (+ `scaled_mm_blockwise_sm90_fp8_dispatch.cuh`) | **the 128×128-blockwise scaled GEMM** used for every non-expert fp8 linear (q/kv proj, o_proj, lm_head excluded, MLA `kv_b_proj`, vision MLP). Dequant happens in the epilogue — there is no standalone dequant pass | FP8 E4M3 × FP8, per-128-block fp32 scales, fp32 accum → bf16 out | **native** | `scaled_mm_blockwise_sm100_fp8.cu` / `sm120` variants are Blackwell-only; SM89 has only per-tensor (`scaled_mm_c2x_sm89_fp8_dispatch.cuh`) |
| 35 | `vllm` `csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm90_fp8.cu`, `scaled_mm_c3x_sm90.cu`, `scaled_mm_entry.cu` | per-tensor scaled FP8 GEMM (fp8 KV-cache-quant outputs, `bmm_fp8`, misc.) | FP8 per-tensor | **native** | `csrc/quantization/w8a8/cutlass/scaled_mm_c2x.cu` (SM75/80/86/89) |
| 36 | `vllm` `csrc/quantization/w8a8/fp8/per_token_group_quant.cu`, `fp8/common.cu`, `fp8/nvidia/quant_utils.cuh` | **activation quant**: dynamic per-token × 128-channel-group FP8 quant + amax reduction (`activation_scheme: dynamic`) | bf16 → FP8 E4M3 + fp32 scales | portable CUDA | — |
| 37 | `vllm` `csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm100_fp8.cu`, `sm120`; `include/flashinfer/gemm/group_gemm_fp8_groupwise_sm100.cuh`, `group_gemm_fp8_groupwise_sm120.cuh`, `fp8_gemm_template_sm100.h` | Blackwell block-scaled GEMMs | FP8/MXFP8 | **Blackwell-only** | #34 |
| 38 | `flashinfer` `include/flashinfer/gemm/group_gemm_sm90.cuh`, `flashinfer/gemm/fp8_gemm_cutlass*.h`, `mxfp8_gemm_cutlass_template*.h` | grouped + dense FP8/MXFP8 GEMM (CUTLASS) | FP8/MXFP8 | **native (`group_gemm_sm90.cuh`)** | — |
| 39 | `kvcache-ai/ktransformers` `kt-kernel/operators/avx2/fp8_dequant.hpp`, `operators/avx2/fp8-moe.hpp`, `operators/amx/fp8-moe.hpp` | **CPU-side dequant + expert GEMM**: "FP8 E4M3 weights with 128×128 block-wise float32 scales. Dequantization: FP8→FP32 via precomputed 256-entry LUT + AVX2 gather. GEMM: BF16 input × FP32 dequantized weight → FP32 output" | FP8 E4M3→FP32 LUT dequant, bf16 in | CPU only (AVX2 / AMX) — **not a GPU kernel**, works alongside SM90 | `operators/moe_kernel/` (KML/AOCL batch GEMM) |
| 40 | `ktransformers` `kt-kernel/cuda/custom_gguf/dequant.cu`, `kt-kernel/cuda/gptq_marlin/gptq_marlin.cu` | GGUF and GPTQ/Marlin dequant-for-GEMV (other checkpoints; not used by native-FP8 GLM-5.3-Flash) | int4/int8/gguf → bf16 | portable CUDA (compiled into `kt-kernel` CUDA ext) | — |

### 2.6 mHC (manifold hyper-connections), MTP, norms

| # | Kernel — repo + path | Computes | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| 41 | `vllm` `vllm/model_executor/kernels/mhc/tilelang_kernels.py` → `mhc_pre_tilelang`, `mhc_post_tilelang`, `mhc_fused_post_pre_tilelang`, `hc_head_fused_tilelang` (via `vllm/model_executor/layers/mhc.py`: `MHCPreOp`, `MHCPostOp`, `MHCFusedPostPreOp`, `hc_contract`, `hc_expand`) | **mHC**: expand hidden state to `hc_mult=4` residual streams via `hc_{attn,ffn}_{fn,base,scale}`, **20-iteration Sinkhorn** normalization (τ=0.05, post-mult 2.0), contract back. Runs twice per layer (attn + ffn) × 45 layers | fp32 mixing weights, bf16 streams | TileLang emits per-arch code; **SM90 support not verified** (§7) | `vllm/model_executor/kernels/mhc/triton.py` (`mhc_*_triton`) and `mhc/torch.py` (`mhc_*_torch`, always correct) |
| 42 | `vllm` `vllm/model_executor/kernels/mhc/aiter.py` | ROCm mHC | — | AMD only | — |
| 43 | `vllm` `vllm/models/glm5next/nvidia/ops/fused_eh_norm.py` (`_fused_eh_norm_kernel`, `_rms_norm`) | MTP draft layer: fuses `enorm`/`hnorm` RMSNorm + concat + `eh_proj` input assembly | bf16, eps 1e-5 | portable Triton | `torch` unfused |
| 44 | `vllm` `vllm/models/glm5next/common/mtp.py` | the single MTP draft layer (`num_nextn_predict_layers: 1`), speculative-decode glue | bf16 | portable | — |
| 45 | `vllm` `vllm/model_executor/layers/layernorm.py`, `csrc/layernorm_kernels.cu`, `csrc/fused_qkv_a_proj.cu`; RMSNorm eps 1e-5, `swiglu_limit 10.0` | RMSNorm (input/post-attention, `q_a_layernorm`, `kv_a_layernorm`, indexer `k_norm`), fused qkv-a proj, clamped SwiGLU | bf16/fp32 | portable | — |

### 2.7 Sampling / top-k

| # | Kernel — repo + path | Computes | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| 46 | `vllm` `csrc/sampler.cu`, `csrc/topk.cu`, `csrc/topk_histogram_4096.cuh`; Python `vllm/v1/sample/ops/topk_topp_sampler.py`, `topk_topp_triton.py` | full-vocab (154 880) top-k/top-p filter + Gumbel/argmax sample, seeded; no arch gating in `sampler.cu` (only `USE_ROCM`/`gfx` conditionals) | fp32 logits | portable CUDA | Triton `topk_topp_triton.py` |
| 47 | `flashinfer` `flashinfer/sampling.py` (`top_k_top_p_sampling_from_probs`, `top_k_renorm_probs`, `top_p_renorm_probs`, `min_p_sampling_from_probs`, `sampling_from_logits`, `softmax`, `top_k_mask_logits`, `chain_speculative_sampling`), `flashinfer/cake_sampling.py`, `flashinfer/jit/sampling.py` | the same, as a library | fp32 | portable | — |
| 48 | `vllm` `vllm/v1/sample/rejection_sampler.py`, `vllm/v1/worker/gpu/{rejection_sampler,topk_topp_sampler}*` | MTP rejection sampling (`num_speculative_tokens`, 5 in the recipe) | fp32 | portable | — |
| 49 | `ktransformers` `kt-kernel/cuda/moe/moe_topk_softmax_kernels.cu` | KT's **GPU MoE top-k softmax** (adapted from vLLM v0.7.3 → TRT-LLM v0.7.1). Only `.cu` compiled by `kt-kernel/cuda/setup.py` besides dequant/marlin | fp32 | portable — no `__CUDA_ARCH__` gate in the extension, and KT's default `CMAKE_CUDA_ARCHITECTURES "80;86;89;90"` includes 90 | — |

### 2.8 KT-Kernel CPU/heterogeneous path (`kt-kernel/`)

| # | Kernel — repo + path | Computes | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| 50 | `ktransformers` `kt-kernel/operators/mla-tp.hpp`, `kt-kernel/operators/kvcache/{kvcache_attn.cpp,kvcache.h,kvcache_read_write.cpp,kvcache_load_dump.cpp,kvcache_utils.cpp}` | **CPU MLA attention** over paged `kv_lora` + `pe` pages with per-query `page_tables`/`kv_lens` (concept `MLA_TP_PART`, `TP_MLA_Common`), one thread-pool per NUMA node | bf16 | CPU (used *with* SM90, not on it) | GPU attention comes from SGLang, not KT |
| 51 | `ktransformers` `kt-kernel/operators/moe_kernel/{moe.hpp,mat_kernel/batch_gemm_api.hpp,la/{mat_kernel.cpp,kernel.hpp,utils.hpp},api/{mat_kernel.h,common.h},mat_kernel/{aocl_kernel,kml_kernel}/**}`, `operators/{tp.hpp,sft_profile.hpp}` | CPU batch GEMM / MoE mat-kernel (KML, AOCL) for the layerwise-prefill expert path | bf16/fp8 | CPU | — |
| 52 | `ktransformers` `kt-kernel/fp8_layerwise_transport.{cpp,hpp}` | FP8 **Layerwise Prefill** transport: streams layer-i expert weights GPU↔CPU pinned buffers so a layer's experts land on the GPU just in time | FP8 (no conversion) | CPU↔GPU PCIe; GPU-agnostic | — |
| 53 | `ktransformers` `kt-kernel/cpu_backend/{cpuinfer.h,worker_pool.cpp,task_queue.cpp,shared_mem_buffer.cpp,vendors/**}`, `operators/{amx,avx2,sycl,llamafile}/**` | the CPU inference engine: expert worker pool, task queue, shared-mem buffers; AMX / AVX2 / AVX-512 / SYCL variants of the expert GEMM | — | CPU | — |

---

## 3. SM90 gotchas that matter for superinfer

1. **No RoPE kernel needed in attention.** `mla_use_nope: true`, `qk_rope_head_dim: 0`. RoPE appears
   only in the *indexer* (`indexer_rope_interleave: true`), already fused into the indexer kernels.
   Any port that allocates a kpe/rope part of the MLA head dim is wrong.
2. **Kernel block sizes are pinned by the checkpoint**: MLA `head_dim` = 512 (K/V latent) + 256 (v),
   top-k 2048, page size **1** on the SM90 sparse path, indexer head_dim 128, MoE block 128×128.
   FlashInfer's SM90 backend docstring states it supports *exactly* the NoPE layout
   `(64, 512, 256, 0, 256)` as of 0.6.18 — earlier FlashInfer will not load it.
3. **FP8 KV cache on Hopper is a contradiction between two primary sources.** The vLLM recipe says
   "Hopper does not support FP8 KV cache for this model and must run BF16 KV";
   `flashinfer_mla_sparse_sm90.py` says FlashInfer ≥0.6.18 supports E4M3 KV caches on SM90 with
   in-kernel dequant. Treat BF16 KV on SM90 as the safe default; the FP8 path exists but is only
   validated on Blackwell per the recipe. Store the KV cache as E4M3 `[num_blocks, block_size, 512]`
   with a per-tensor `k_scale` if you enable it.
4. **Do not assume DeepGEMM on Hopper means E8M0 scales.** `is_deep_gemm_e8m0_used()` is
   Hopper-or-Blackwell-gated but E8M0 is a Blackwell feature; on SM90 keep fp32 scales.
5. **The SM90 default MoE backend is not the fancy one.** vLLM's oracle explicitly picks Triton
   (`triton_cutlass_moe`) for TP and FlashInfer-CUTLASS for EP>1 on cc 9.0. The Blackwell-only
   `FLASHINFER_TRTLLM` path (tile-level padding skip with DeepEP v2) is a different code path.
6. **The megaMoE megakernel is the real SM90 upside.** `flashinfer/moe_ep/kernel_src/sm90/` ships
   push-style and pull-style megakernels plus `benchmarks/moe_ep/backends/mega/kernel/sm90/
   bench_moe_ep_sm90_{mega,bf16_pull_mega}.py` — this is where SM90 MoE headroom lives versus the
   routing→GEMM→act→combine sequence vLLM does by default.
7. **mHC is 90 extra kernel invocations per token** (2 per layer × 45) and includes a 20-iteration
   Sinkhorn. vLLM's own answer is TileLang with Triton and eager-torch fallbacks; budget for it and
   verify TileLang emits SM90 code before relying on it.
8. **1M context is mostly indexer, not attention.** top-k 2048/1M means the cost is the
   `sparse_mqa_logits` + `indexer_topk` pass over the whole context, every layer, every step. Weight
   the inventory accordingly.

---

## 4. The official `zai-org/GLM-5` repo ships no kernels

Cloned `zai-org/GLM-5` (HEAD). Complete file list:

```
LICENSE  README.md  README_zh.md  requirements.txt  .pre-commit-config.yaml
example/ascend.md
resources/*.png  resources/logo.svg  resources/{WECHAT,bench_53_2,...}
skills/glm-master-skill/SKILL.md
.github/{PULL_REQUEST_TEMPLATE.md,ISSUE_TEMPLATE/{bug_report,feature-request}.yaml}
```

`requirements.txt` is just `transformers>=5.15.0, pre-commit>=4.6.2, accelerate>=1.14.0` — there is
no CUDA, no `csrc/`, no Triton. The repo is a model card + benchmark charts + an Ascend deployment
note. Its `README.md` §"Inference frameworks" delegates all kernels to four third parties:
SGLang (`cookbook.sglang.io/autoregressive/GLM/GLM-5.3-Flash`), vLLM
(`recipes.vllm.ai/zai-org/GLM-5.3-Flash`), KTransformers
(`doc/en/kt-kernel/GLM-5.3-Flash-Tutorial.md`), and on Ascend vLLM-Ascend / xLLM / SGLang.
`example/ascend.md` names Ascend-only operators ("MoE Mega-Fusion Operator", "Communication–
Computation Fusion", "Attention Preprocessing fusion", W8A8 QuaRot + Flex SmoothQuant + SSZ) —
these are NPU kernels and are **not** portable to SM90.

**Conclusion: the "official GLM-5 repo" is not a kernel source.** For superinfer, take kernels from
vLLM + FlashInfer (NVIDIA), ktransformers (CPU/hybrid), SGLang (the only one with a full
prefill+decode KDA+DSA implementation besides vLLM).

---

## 5. What GLM-5.3-Flash uniquely needs that a generic MoE+MLA stack lacks

- KDA chunked prefill + recurrent decode **with bf16 gate and conv1d kernel 4** — 34 of 45 layers
  (75% of the depth) are not attention at all.
- NoPE MLA (rope dim 0) — several mainstream MLA kernels hardcode `kpe=64`.
- `noaux_tc` + **sigmoid** router with `e_score_correction_bias`, `norm_topk_prob`, scale 2.5.
- Indexer **k-pool compression** (`index_kpool=4`) with FWHT-128 + FP8 quant, a GLM-5.3-only kernel.
- **mHC** with 4 streams and a 20-step Sinkhorn — not present in DeepSeek/Qwen MoE stacks.
- `swiglu_limit: 10.0` — clamped SwiGLU, not plain `silu(gate)*up`.

---

## 6. Minimum viable SM90 kernel set (if you write your own)

`causal_conv1d` → `chunk_kda` (prefill) / `fused_recurrent_kda` (decode) →
`scaled_mm blockwise fp8 128x128` for projections → `sparse_mqa_logits` + `topk_select(2048)`
→ paged MLA attention over 512-d latent → `grouped_topk(sigmoid, noaux_tc, bias)` →
`grouped fp8 GEMM ×2 + SwiGLU(limit 10)` → unpermute/reduce → `mHC(4, sinkhorn 20)` →
RMSNorm + `lm_head` (fp8 block) → `topk/top-p sampler`.

---

## 7. NOT verified / discrepancies

1. **`zai-org/GLM-5` shipping kernels** — disproved. No kernel files exist (§4).
2. **KT-Kernel on SM90** — `doc/en/kt-kernel/GLM-5.3-Flash-Tutorial.md` lists supported GPUs as
   "*NVIDIA SM89 and SM120 GPUs (RTX 40 and 50 series)*" — **SM90/H200 is not listed**. Yet
   `kt-kernel/CMakeLists.txt:599` and `setup.py:764` default to
   `CMAKE_CUDA_ARCHITECTURES "80;86;89;90"`, so SM90 *is* compiled. Whether the heterogeneous
   CPU-GPU expert path is *validated* on H200 is **unverified**; the tutorial's own note that
   "Layerwise Prefill normalizes the resident GPU expert count to zero" suggests GPU experts are
   off in that mode anyway.
3. **KT's "AVX-512 FP8 CPU expert kernel"** (tutorial wording) — the file I found,
   `operators/avx2/fp8-moe.hpp`, is header-commented as **AVX2** with a 256-entry LUT gather dequant.
   `operators/amx/fp8-moe.hpp` is the AMX (Sapphire-Rapids-class) variant. I did not find a file
   literally named AVX-512 FP8 MoE; AVX-512 appears only as CMake feature toggles
   (`LLAMA_AVX512`, `KTRANSFORMERS_CPU_USE_AMX_AVX512`).
4. **vLLM `flashinfer_mla_sparse_sm90.py` vs the recipe** on FP8 KV for Hopper — direct
   contradiction, quoted both ways in §3.3. Not resolved from primary sources; needs an H200 run.
5. **`flashinfer/msa_ops/__init__.py` docstring** claims Blackwell-only (SM100/103/120/121) while
   `flashinfer/msa_ops/_sm90_dispatch.py` implements a Hopper dispatch to
   `cake_hopper_sm90.py` + `cute_dsl/*_sm90.py`. Both are in-tree at `main`. The SM90 code is real;
   the docstring is stale. MSA is confirmed wired up for MiniMax-M3, **not** confirmed for
   GLM-5.3-Flash.
6. **`vllm/model_executor/kernels/mhc/tilelang_kernels.py` on SM90** — TileLang codegen arch
   support not verified from source. Fallback (`mhc/triton.py`, `mhc/torch.py`) is verified present.
7. **`vllm-project/FlashKDA` repo contents** — I verified the pin (`GIT_TAG
   17a037d98da546deb4591e967cf961a43c034d8b`), the `9.0a` arch flag, and the `_flashkda_C.fwd`
   schema in `csrc/flashkda_registration.cpp`, but did not fetch files inside FlashKDA itself
   (`csrc/flash_kda.cpp`, `csrc/smxx/fwd_launch.cu` are referenced by `flashkda.cmake`). The
   `smxx` directory naming implies multi-arch; **SM90 support is asserted by vLLM's build flag, not
   independently confirmed**.
8. **`flashinfer/fused_moe/` Python package** — `flashinfer/fused_moe/hash_topk.py` and
   `include/flashinfer/fused_moe/hash_topk.cuh` exist. I did **not** verify a general
   `flashinfer.fused_moe` fused-experts entry point beyond `hash_topk`; the SM90 fused MoE I can
   point at concretely is `moe_ep/kernel_src/sm90/push_style_megamoe/src/fp8_gemm/`.
9. **`flashmla` (DeepSeek FlashMLA sparse)** — `vllm/v1/attention/backends/mla/flashmla_sparse.py`
   imports `vllm.v1.attention.ops.flashmla.{flash_mla_sparse_fwd, flash_mla_with_kvcache}`; I did
   not verify that `flashmla` supports `head_dim_kpe=0`, so I cannot claim it as a valid SM90
   fallback for GLM-5.3-Flash.
10. **SGLang kernels** — the recipe and the GLM-5 README both name SGLang as a supported path, and
    KT depends on a `kvcache-ai/sglang` fork, but I did not enumerate SGLang's GLM-5.3 kernels.
    Out of scope for this inventory.

---

## 8. Sources fetched

- `https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json`
- `https://github.com/zai-org/GLM-5` (cloned; `README.md`, `requirements.txt`, `example/ascend.md`)
- `https://github.com/kvcache-ai/ktransformers` (cloned) →
  `doc/en/kt-kernel/GLM-5.3-Flash-Tutorial.md`, `kt-kernel/{CMakeLists.txt,setup.py,cuda/setup.py,
  operators/**,cpu_backend/**,fp8_layerwise_transport.cpp,.github/model-e2e/recipes.py}`
- `https://github.com/vllm-project/vllm` @ `main` (tree API + raw fetches of every vLLM path above)
- `https://github.com/flashinfer-ai/flashinfer` @ `main` (tree API + raw fetches)
- `https://recipes.vllm.ai/zai-org/GLM-5.3-Flash` (vLLM 0.29.0+, FlashInfer ≥0.6.17/0.6.18)

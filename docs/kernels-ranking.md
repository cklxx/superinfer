# SM90 kernel ranking: today's choice vs the best known SM90 implementation

One row per role in `deepinfer/kernels.toml` (37 roles: DeepSeek-V4.1 8, GLM-5.3 15, Kimi-K3 14).
`tests/server/kernels/test_ranking.py` fails if a role is missing, duplicated or invented, if a
class or answer is outside the vocabulary below, or if the tier order breaks.

Nothing here was run on an H200. Every claim is a source read at a pinned commit, a published
number, or a first-principles bound `[F]` whose formula is in the evidence section.

## Pins read

| Repo | Commit | Why this commit |
|---|---|---|
| `deepseek-ai/DeepGEMM` | `1fc9c66975ee322d628b3288534ca0e9ce12a64d` | DeepInfer's submodule pin (`vendor/DeepGEMM`) |
| `deepseek-ai/FlashMLA` | `2e5429fc5653bab6e081f09477126f731882a6a9` | DeepInfer's submodule pin (`vendor/FlashMLA`) |
| `deepseek-ai/FlashMLA` | `ba89a3466e9470ad08ab39738d4e7bb66989e1e7` | last commit with `csrc/kernels/sm90/` (research-sm90-opts §3.5) |
| `vllm-project/vllm` | `4e591657157a021cab997f911d67f50c0d18a71e` | `main` on 2026-10-24, the date the research reports read; every vLLM path below exists at it |
| `flashinfer-ai/flashinfer` | `5e4555094c329cee6d035791eec1f73e96980f59` | `main` on 2026-10-24 |
| `fla-org/flash-linear-attention` | `a400aff6ec0eb81cc88721aedba782cd7d535357` | `main` on 2026-10-24 |
| `MoonshotAI/FlashKDA` | `7afb9f454f160a6c4bbc0999beca0a8c40a38934` | `master` on 2026-10-24 |
| `vllm-project/FlashKDA` | `17a037d98da546deb4591e967cf961a43c034d8b` | vLLM's `cmake/external_projects/flashkda.cmake` `GIT_TAG` |
| `MoonshotAI/MoonEP` | `d86fda40329de4002e0cade6817df7b4b5512ee5` | `master` on 2026-10-24 |
| `Dao-AILab/causal-conv1d` | `cd81f0413cad2fc1e6f17e785ac39f59aae690cd` | `main` on 2026-10-24 |
| `deepseek-ai/DeepEP` | `f6aa38fe06cd4a0489e7730365d4e0114970a2f3` | DeepInfer's submodule pin (`vendor/DeepEP`) |

Below, the short forms are `DG` = DeepGEMM `1fc9c66`, `FM@ba89` = FlashMLA `ba89a34`, `FM@2e54` =
FlashMLA `2e5429f`, `vLLM` = vLLM `4e59165`, `FI` = FlashInfer `5e45550`, `FLA` = FLA `a400aff`.

## Vocabulary

**Delta class** (today's SM90 choice vs the best known SM90 implementation):

- `equal`: today's choice *is* the best known SM90 implementation. A faster SM100-only kernel may
  exist; it is named in the last column but does not change the class.
- `better`: an SM90 implementation exists that beats today's choice by a published number or an
  `[F]` bound, with its URL.
- `not-ported`: today's choice is a fallback because the role's real kernel has no SM90 build.
  The row names the file that proves the absence.

**Callable from Python without editing the kernel library?** This is asked of the best known SM90
implementation:

- `yes`: an entry point in a pinned or installed package takes this role's dtypes and layout.
- `needs a vendored adapter`: the kernel exists for SM90, but superinfer must vendor a second
  build (or another library's op) plus layout or repack glue.
- `needs a new kernel`: no SM90 kernel exists. This includes new instantiations of an existing
  template, because that is still a kernel-library edit.

**Tier** (the order the brief asks for): 1 = roles that are plain torch today, 2 = MoE GEMM,
3 = indexer, 4 = everything else.

## Ranking

| # | tier | family | role | today's SM90 choice | best known SM90 implementation | source (repo, path, commit) | delta | callable from Python as-is | what it would take |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | deepseek_v4_1 | `attention` | `torch_sparse_attention` (fp32 einsum over gathered KV, `attention_backend.py:15-110`) | prefill: FlashMLA SM90 sparse prefill `flash_mla_sparse_fwd`, d_qk 512. Decode: none for the V4.1 528 B KV format | `deepseek-ai/FlashMLA` `csrc/kernels/sm90/prefill/sparse/phase1.cuh`, `instantiations/phase1_k512*.cu`, `csrc/api/sparse_prefill.cpp:109,125` @ `ba89a34`. Decode absence: `csrc/api/sparse_decode.cpp:53-65` @ `ba89a34` | better | needs a vendored adapter | Prefill: build FM@ba89 as a second package (DeepInfer's FM@2e54 has no `sm90/`), with an option row `platforms=["sm90"]`. Decode: port the SM90 sparse decode to the V4.1 format (§E1). [P] 640 TFLOPS prefill, H800: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md |
| 2 | 1 | deepseek_v4_1 | `absorb_einsum` | `torch_bf16_einsum` (`attn.py:126-133,203-208`, BF16 Wv decoded at load) | DeepGEMM `fp8_einsum("bhr,hdr->bhd")` → `sm90_fp8_bmm`, BF16 out, gran_k 128 | `deepseek-ai/DeepGEMM` `csrc/apis/einsum.hpp:262-276,238-248`, `csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp:283` @ `1fc9c66` | better | yes | Add `"sm90"` to the `fp8_einsum_bf16_out` option's platforms. DeepInfer's non-torch branch (`attn.py:136-243`) already builds `(1,128,128)` weight SFs and a 128-wide activation cast on SM90. [F] ≤ 2.0× on the op, ≤ 280 µs per decode step (§E2). https://github.com/deepseek-ai/DeepGEMM/blob/1fc9c66975ee322d628b3288534ca0e9ce12a64d/csrc/apis/einsum.hpp |
| 3 | 2 | deepseek_v4_1 | `moe` | `m_grouped_fp8_fp4_gemm_nt_contiguous` with `mma=fp8xfp8` → `sm90_m_grouped_fp8_gemm_contiguous_1d2d`, psum layout + `expected_m` (FP4 experts dequantized to FP8 at load) | decode (≤ 103 tokens/expert): Marlin W4A16 MXFP4 MoE keeping FP4 weights. Prefill: today's DeepGEMM FP8 | `vllm-project/vllm` `csrc/moe/marlin_moe_wna16/ops.cu`, `vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py:230,448` @ `4e59165`. DeepGEMM `csrc/apis/gemm.hpp:236-239` @ `1fc9c66` | better | needs a vendored adapter | Vendor vLLM's `marlin_gemm_moe` op plus the MXFP4 repack, a new `mma` value `bf16xfp4`, and `expert_dtype="fp4"` allowed on SM90 (`platform.py:236` rejects it today). [F] ≤ 1.88× expert-weight bytes at decode, crossover at M = 103 tokens/expert (§E3). Weight footprint halves vs FP8. https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/csrc/moe/marlin_moe_wna16/ops.cu |
| 4 | 2 | glm_5_3 | `moe.triton_cutlass_fp8` | `triton_cutlass_moe` over CUTLASS `grouped_mm_c3x_sm90` (TP) | same: vLLM's FP8 oracle picks it on cc 9.0 at `ep_size==1` | vLLM `vllm/model_executor/layers/fused_moe/experts/triton_cutlass_moe.py`, `csrc/quantization/w8a8/cutlass/moe/grouped_mm_c3x_sm90.cu`, `fused_moe/oracle/fp8.py` @ `4e59165` | equal | yes | Nothing. Unmeasured SM90 candidates: DeepGEMM FP8 grouped (`deep_gemm_moe.py`) and FlashInfer SM90 megaMoE (`flashinfer/moe_ep/kernel_src/sm90/` @ `5e45550`). Neither has a published SM90 comparison, so neither is `better` |
| 5 | 2 | glm_5_3 | `moe.flashinfer_cutlass_fp8` | `flashinfer_cutlass_moe` (EP > 1) | same: vLLM oracle's EP > 1 choice on cc 9.0 | vLLM `fused_moe/experts/flashinfer_cutlass_moe.py`, `fused_moe/oracle/fp8.py` @ `4e59165` | equal | yes | Nothing. Same unmeasured megaMoE candidate as row 4 |
| 6 | 2 | kimi_k3 | `moe.marlin_mxfp4` | `marlin_mxfp4_w4a16` | same. Every native-FP4 MoE is SM100 (DG has only `sm100_fp8_fp4_*`) | vLLM `csrc/moe/marlin_moe_wna16/ops.cu` (cc ≥ 75 gate), `marlin_utils_fp4.py` @ `4e59165` | equal | yes | Nothing. [F] at Kimi's M = B·16/896 ≤ 73 tokens/expert (recipe `max-num-batched-tokens 4096`), Marlin stays under the 103 crossover of §E3 even in prefill |
| 7 | 2 | kimi_k3 | `kimi_k3.latent_moe` | `latent_moe_allreduce_overlap` (tier 1) | same. Tier 0 `TAIL_FUSION` is tcgen05 / SM100-only | vLLM `vllm/models/kimi_k3/nvidia/latent_moe_runner.py` (research-kimi-k3 E2, `:70-80`) @ `4e59165` | equal | yes | Nothing on SM90 |
| 8 | 3 | deepseek_v4_1 | `index` | `fp8_fp4_mqa_logits(non-MX)` → `sm90_fp8_mqa_logits` | same. MX/FP4 mode is SM100 (`attention.hpp:32`) | `deepseek-ai/DeepGEMM` `csrc/apis/attention.hpp:124-128`, `deep_gemm/include/deep_gemm/impls/sm90_fp8_mqa_logits.cuh` @ `1fc9c66` | equal | yes | Nothing |
| 9 | 3 | deepseek_v4_1 | `candidate_index` | `torch_candidate_mqa_logits` (fp32 einsum over gathered FP8 keys, `index_attn.py:66-130`) | none native. Nearest: dense `sm90_fp8_mqa_logits` over `[ks, ke)` plus a candidate-column gather | absence: `deepseek-ai/DeepGEMM` `csrc/apis/attention.hpp:380` (`DG_HOST_ASSERT(arch_major == 10 and q_sf...)`), no `sm90_*sparse_mqa_logits*` in the tree @ `1fc9c66` | not-ported | needs a new kernel | Interim (adapter, ~40 LOC): dense SM90 logits plus gather while the compressed context ≤ 17.5 × candidate width [F] (§E4). Full: an SM90 non-MX port of `sm100_sparse_mqa_logits.cuh` (43 KB) on the `sm90_fp8_mqa_logits.cuh` skeleton |
| 10 | 3 | deepseek_v4_1 | `decode_index` | `fp8_fp4_paged_mqa_logits` → `sm90_fp8_paged_mqa_logits` when `candidates=false`, `page_size=64`. Otherwise `torch_candidate_mqa_logits` | non-candidate: same. Candidate: none native | `deepseek-ai/DeepGEMM` `csrc/apis/attention.hpp:201-202` (`block_kv == 64`), `:272-275` (SM90 dense). Absence: `:414` (`fp8_fp4_paged_sparse_mqa_logits` asserts `arch_major == 10`) @ `1fc9c66` | not-ported | needs a new kernel | Same interim adapter as row 9 over the paged dense kernel (requires `page_size=64`, §E4). Full: an SM90 paged-sparse kernel. Note the index page is `block_size // ratio` (`deepinfer/worker/cache_engine.py:208`); any other value falls to torch even without candidates |
| 11 | 3 | glm_5_3 | `deep_gemm.fp8_paged_mqa_logits` | `fp8_paged_mqa_logits` (DeepGEMM SM90) | same | vLLM `vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py` → DG `sm90_fp8_paged_mqa_logits.cuh` @ `1fc9c66` | equal | yes | Nothing. DG SM90 requires `block_kv == 64` and 32 or 64 heads (`attention.hpp:201,273`); GLM has `index_n_heads 32` |
| 12 | 3 | glm_5_3 | `indexer.topk` | `indexer_topk` (vLLM persistent/cooperative top-k) | same | vLLM `vllm/model_executor/layers/indexer_topk.py`, `csrc/persistent_topk.cuh` @ `4e59165` | equal | yes | Nothing. FlashInfer `flashinfer/topk.py` and `msa_ops/cute_dsl/topk_select_sm90.py` @ `5e45550` have no published comparison |
| 13 | 3 | glm_5_3 | `glm5.kpool_compress` | `kpool_compress` (Triton) | same: the only implementation (GLM-5.3-specific) | vLLM `vllm/models/glm5next/nvidia/ops/kpool_compress.py` @ `4e59165` | equal | yes | Nothing |
| 14 | 4 | deepseek_v4_1 | `gate` | `bf16_gemm_nt+moe_topk_gate` (`sm90_bf16_gemm` + `tile_kernels.moe.moe_topk_gate`) | same. `bf16_mega_gate` is SM100 (only `sm100_bf16_mega_gate.hpp` in DG) | DG `csrc/apis/gemm.hpp:526-529` @ `1fc9c66`; `mlp.py:18,403` | equal | yes | Nothing. vLLM's `grouped_topk` is sigmoid-only; V4.1 scores with `sqrtsoftplus` |
| 15 | 4 | deepseek_v4_1 | `mhc` | `tile_kernels.mhc` + DG `tf32_hc_prenorm_gemm` (`sm90_tf32_hc_prenorm_gemm`) | same. `mega_mhc` is SM100 (only `sm100_mega_mhc.hpp` in DG) | DG `csrc/jit_kernels/impls/sm90_tf32_hc_prenorm_gemm.hpp` @ `1fc9c66`; `tile-kernels==2.1.0` | equal | yes | Nothing. `tile_kernels` SM90 gating is still `TODO(research)` in `docs/kernels.md` |
| 16 | 4 | glm_5_3 | `flash_kda.prefill` | `flashkda_prefill` (`_flashkda_C.fwd`) | same. FlashInfer KDA prefill is SM100/103 | vLLM `csrc/flashkda_registration.cpp`, `vllm/models/glm5next/common/kda.py:137-160`; `vllm-project/FlashKDA` @ `17a037d9` | equal | yes | Nothing. [P] FlashKDA 1.85–2.29× vs FLA at T=8192, H20: https://github.com/MoonshotAI/FlashKDA/blob/7afb9f454f160a6c4bbc0999beca0a8c40a38934/BENCHMARK_H20.md |
| 17 | 4 | glm_5_3 | `kda.decode` | `fused_kda_decode` (table's first option) | Triton `fused_recurrent_kda`: what vLLM's GLM-5.3 model actually runs | absence: vLLM `csrc/kimi_k3/fused_kda_decode_kernel.cu:1023-1025` ("H must be 12, 24, 48, or 96"); GLM's KDA has 64 heads (64/32/16/8 per GPU at TP 1/2/4/8). vLLM `vllm/models/glm5next/common/kda.py:673,760` calls only `fused_recurrent_kda` @ `4e59165` | not-ported | needs a new kernel | Today's first option can never be eligible for GLM-5.3, so the table should list `fused_recurrent_kda` first (§E5). Porting means new `NUM_HEADS` cases in `fused_kda_decode_kernel.cu:828-841` and the gate at `kimi_k3/nvidia/kda.py:196` |
| 18 | 4 | glm_5_3 | `causal_conv1d` | `causal_conv1d` (vLLM Triton/CUDA) | same | vLLM `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` @ `4e59165` | equal | yes | Nothing |
| 19 | 4 | glm_5_3 | `fla.fused_rms_norm_gated` | `fused_rms_norm_gated` | same | vLLM `vllm/third_party/flash_linear_attention/ops/kda.py` @ `4e59165` | equal | yes | Nothing |
| 20 | 4 | glm_5_3 | `kda.state_checkpoint` | `kda_checkpoint` | same | vLLM `vllm/model_executor/layers/mamba/kda_checkpoint.py` @ `4e59165` | equal | yes | Nothing |
| 21 | 4 | glm_5_3 | `flashinfer.mla_sparse_sm90` | `flashinfer_mla_sparse_sm90` (`BatchMLAPagedAttentionWrapper`, FA3 path) | same | vLLM `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py` @ `4e59165`; FI `csrc/batch_mla_sm90_run.cu` @ `5e45550` | equal | yes | Nothing. FlashMLA NoPE (`head_dim_kpe=0`) on SM90 is unverified (research-glm53 §7.9) |
| 22 | 4 | glm_5_3 | `moe.grouped_topk_sigmoid` | `grouped_topk_sigmoid` (`_C.grouped_topk`) | same | vLLM `csrc/moe/grouped_topk_kernels.cu` @ `4e59165` | equal | yes | Nothing |
| 23 | 4 | glm_5_3 | `moe.ep_dispatch` | `deepep_dispatch_combine` | same | DeepEP @ `f6aa38fe`; vLLM `fused_moe/prepare_finalize/deepep_*` @ `4e59165` | equal | yes | Nothing. HT vs LL mode is a phase choice (`docs/kernels-selection.md`) |
| 24 | 4 | glm_5_3 | `fp8.scaled_mm_blockwise` | `scaled_mm_blockwise_sm90_fp8` (CUTLASS) | same | vLLM `csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8.cu` @ `4e59165` | equal | yes | Nothing. DG `fp8_gemm_nt` (`sm90_fp8_gemm_1d2d`) has no split-K, so it fills 56/132 CTAs at M=1, N=7168 [F] (research-sm90-opts row 25). No comparison is published |
| 25 | 4 | glm_5_3 | `fp8.per_token_group_quant` | `per_token_group_quant` | same | vLLM `csrc/quantization/w8a8/fp8/per_token_group_quant.cu` @ `4e59165` | equal | yes | Nothing |
| 26 | 4 | glm_5_3 | `mhc.tilelang` | `mhc_tilelang` | same, if TileLang emits SM90. Otherwise `mhc_triton` | vLLM `vllm/model_executor/kernels/mhc/tilelang_kernels.py`, `mhc/triton.py` @ `4e59165` | equal | yes | Nothing. TileLang SM90 codegen is unverified (research-glm53 §7.6) |
| 27 | 4 | kimi_k3 | `kimi_k3.attn_res` | `attn_res_triton` | same. The native CUDA kernel is SM100-only | vLLM `vllm/models/kimi_k3/nvidia/ops/attn_res.py:199` (`is_device_capability_family(100)`) @ `4e59165` | equal | yes | Nothing. A memory-bound ≤ 9-source reduction; no SM90 number for the CUDA kernel |
| 28 | 4 | kimi_k3 | `flash_kda.prefill_k3` | `flash_kda_prefill` | same | `MoonshotAI/FlashKDA` `csrc/smxx/fwd_kernel{1,2}.cuh` @ `7afb9f4` | equal | yes | Nothing. [P] 1.85–2.29× vs FLA, H20 (row 16 URL) |
| 29 | 4 | kimi_k3 | `kda.decode_k3` | `fused_kda_decode` | same, for 96 heads (12 per GPU at TP8), no spec tokens, FP32 state | vLLM `csrc/kimi_k3/fused_kda_decode_kernel.cu`, gate `vllm/models/kimi_k3/nvidia/kda.py:184-211` @ `4e59165` | equal | yes | Nothing. With DSpark spec tokens (`num_spec != 0`) the gate falls to `fla_fused_recurrent_kda` (`docs/kernels-selection.md`) |
| 30 | 4 | kimi_k3 | `flash_mla.dense_nope_576` | `flashmla_dense_nope_576` (vLLM-vendored FlashMLA dense) | same. Hopper-only by gate | vLLM `vllm/v1/attention/ops/flashmla.py:51-58`, `backends/mla/flashmla.py` @ `4e59165` | equal | yes | Nothing. DeepInfer's own FM@2e54 cannot serve it (no `sm90/`) |
| 31 | 4 | kimi_k3 | `kimi_k3.mla_kv_insert` | `fused_kimi_k3_mla_kv_insert` | same | vLLM `csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu` @ `4e59165` | equal | yes | Nothing |
| 32 | 4 | kimi_k3 | `causal_conv1d_k3` | `causal_conv1d` (Dao-AILab) | same | `Dao-AILab/causal-conv1d` `csrc/causal_conv1d_{fwd,update}.cu` @ `cd81f04` | equal | yes | Nothing |
| 33 | 4 | kimi_k3 | `act.situ_and_mul` | `situ_and_mul` | same | vLLM `csrc/activation_kernels.cu` @ `4e59165` | equal | yes | Nothing |
| 34 | 4 | kimi_k3 | `moe.grouped_topk_sigmoid_k3` | `grouped_topk_sigmoid` | same | vLLM `csrc/moe/grouped_topk_kernels.cu` @ `4e59165` | equal | yes | Nothing |
| 35 | 4 | kimi_k3 | `moe.ep_dispatch_k3` | `moonep_dispatch_combine` | same | `MoonshotAI/MoonEP` `moonep/{dispatch,combine}.py` @ `d86fda4` | equal | yes | Nothing. No published MoonEP-vs-DeepEP SM90 comparison |
| 36 | 4 | kimi_k3 | `fla.fused_rms_norm_gated_k3` | `fused_rms_norm_gated` | same | `fla-org/flash-linear-attention` `fla/modules/norm/fused_norm_gate.py` @ `a400aff` | equal | yes | Nothing |
| 37 | 4 | kimi_k3 | `kimi_k3.low_latency_proj` | `kimi_k3_projections_sm90` (`torch.mm` + `dsv3_fused_a_gemm`) | same. The cute-dsl skinny GEMM rejects SM90 | vLLM `vllm/models/kimi_k3/nvidia/low_latency_gemm.py` (research-kimi-k3 K8, `:68-78,726-731`) @ `4e59165` | equal | yes | Nothing |
| 38 | 4 | deepseek_v4_1 | `norm_quant` | `triton_rmsnorm_fp8_quant` with `triton_fused_small`, else `norm+per_token_cast` | same: no upstream SM90 kernel fuses residual + RMSNorm + a 128-group FP32-scale FP8 cast (TileLang `norm` fuses it at granularity 32 only, `hc.py:313-315`) | in-tree `superinfer/kernels/fused/norm_quant.py`; unfused chain `tilelang_ops/norm.py` + `tile_kernels.quant.per_token_cast` @ `tile-kernels==2.1.0` | equal | yes | Nothing. Measured on SM89: 1 launch instead of 2, −0.9 µs per call (`docs/reports/opt-fuse.md`) |
| 39 | 4 | deepseek_v4_1 | `norm_rope_cast` | `triton_norm_rope_cast` with `triton_fused_small`, else `rotary+per_token_cast` | FlashMLA `fused_norm_rope_attn_rope_cast` folds the same ops into attention, but is SM100-only | in-tree `superinfer/kernels/fused/rope_cast.py`; SM100 kernel `deepseek-ai/FlashMLA` README @ `ba89a34` | equal | yes | Nothing on SM90. Measured on SM89: 1 launch instead of 2 on each of the Q and output sides, −1.0 to −3.1 µs per call (`docs/reports/opt-fuse.md`) |
| 40 | 4 | deepseek_v4_1 | `index_topk` | `triton_topk_remap` with `triton_fused_small` and `candidates=false`, else `topk+convert_kv_index` | same for the fused pair. The top-k alone: `deep_select.topk`, SM90 status `TODO(research)` | in-tree `superinfer/kernels/fused/topk.py`; `deepseek-ai/DeepSelect` (vendor/DeepSelect) @ DeepInfer's pin | equal | yes | Nothing. Measured on SM89: 1 launch instead of 2, −0.4 to −3 µs per call; `torch.topk` alone is faster at width ≥ 32768 with 32 rows (`docs/reports/opt-fuse.md`) |

## Counts

| delta class | rows |
|---|---|
| equal | 34 |
| better | 3 |
| not-ported | 3 |

| callable from Python as-is | rows |
|---|---|
| yes | 35 |
| needs a vendored adapter | 2 |
| needs a new kernel | 3 |

`test_ranking.py` recomputes both tables from the ranking rows and checks them here and in
`docs/reports/kernels-ranking.md`.

## Evidence

Constants used throughout (research-sm90-opts §1): HBM 4.8 TB/s, BF16 dense 989 TFLOPS, FP8 dense
1979 TFLOPS, balance 206 FLOP/B (BF16) and 412 FLOP/B (FP8). V4.1 shapes come from
`tests/server/models/checkpoints/deepseek_v4_1/config.json`: 40 layers, 64 heads, head_dim 512,
`o_groups` 8, `o_lora_rank` 1024, `index_topk` 512, `sliding_window` 128, hidden 5120,
`moe_intermediate_size` 2304, 384 routed experts top-6, `index_head_dim` 128,
`candidate_topk_blocks` 2048 × `candidate_block_size` 8.

### E1. `attention`: prefill is adoptable, decode for V4.1 is not-ported

- **Prefill exists on SM90 for V4.1.** At FM@ba89, `csrc/api/sparse_prefill.cpp:109` admits
  `is_sm90a`, and `:125` admits `d_qk == 512` (V4/V4.1). The README support matrix (`:78`) lists
  "Sparse Prefill | SM90 & SM100 | MQA | DeepSeek V3.2 / V4 / V4.1". `flash_mla_sparse_fwd` has
  the same Python signature at FM@ba89 (`flash_mla/flash_mla_interface.py:185`) and FM@2e54
  (`:187`), so DeepInfer's call (`attention_backend.py:172-179`) needs no change. It only needs
  the SM90 build, which FM@2e54 cannot provide: its tree has no `csrc/**/sm90/` kernel directory,
  only `csrc/cuda_kernels/{sm100,smxx}`.
- **Decode does not exist on SM90 for V4.1.** At FM@ba89, `Decode_Sm90_Impl`
  (`csrc/api/sparse_decode.cpp:53-65`) declares `V32_KVCACHE_FORMAT` and `V4_KVCACHE_FORMAT` and
  not `V41_KVCACHE_FORMAT`. The SM100 impls (`:86-95`) do declare it. README `:83`: "Sparse
  Decoding for DeepSeek V4.1 is only available on SM100". The SM90 kernel hard-codes the V4 layout:
  `csrc/kernels/sm90/decode/sparse/config.h:28-29` (`QUANT_TILE_SIZE` 64, `NUM_SCALES` 8, BF16
  RoPE), against V4.1's 512 B FP8 plus 16 UE8M0 scales per 32 values (README `:138`).
- **Prefill bound [F]+[P].** Per (query, selected token), the torch path writes the gathered BF16
  keys (1024 B, `kv[:,0][idx]`) and their fp32 copy (2048 B), and the two einsums read the copy
  (2 × 2048 B): ≥ 7168 B, ignoring the fp32 score tensors. That is ≥ 7168 / 4.8e12 = 1.49 ns.
  FlashMLA does 2·h·(d_qk+d_v) = 2·64·1024 = 131 072 FLOP per pair, at a published 640 TFLOPS
  (H800, README `:52`) = 0.205 ns. So the gap is ≥ 7.3× on prefill attention. Two assumptions:
  H800 has the same 989 TFLOPS BF16 peak as H200, and the 640 TFLOPS config is not stated per head
  count (V4.1 has h64).
- **Decode bound [F].** At h64, s_q=1, the kernel's intensity is 2·64·1024/528 = 248 FLOP/B,
  below 412, so it is HBM-bound at 528 B per selected token. The torch path
  (`_selected_cache_tokens`, `attention_backend.py:33-51`) reads the record (528 B), writes the
  gathered copy (528 B), writes fp32 values (2048 B), and both einsums read them (2 × 2048 B):
  ≥ 7200 B, so ≥ 13.6× more HBM traffic per selected token. It also ignores the scale expansion and
  the multiply pass. Per query and layer the kernel would read (512 + 128) × 528 B = 338 KB.
- **No DSM crossover for V4.1.** With 64 heads, `CLUSTER_SIZE = NUM_HEADS/64 = 1`
  (`config.h` at FM@ba89, research-sm90-opts §3.2). The published 410-vs-250 TFLOPS decode gain is
  an h128 number and does not transfer.
- **Port size (the highest-value port).** The format-specific code in
  `csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh` (787 lines) is the K-load/dequant block
  `:531-650` and the TMA byte count in `run()` `:693-700`. A V4.1 branch adds `QUANT_TILE_SIZE`
  32 and `NUM_SCALES` 16 with no BF16 RoPE tail (config.h, ~10 lines), a V4.1 K-load/dequant branch
  (~120), the `run()` bytes-per-token case (~15), two instantiations `v41_persistent_h{64,128}.cu`
  (~12), and `V41_KVCACHE_FORMAT` in `Decode_Sm90_Impl` plus `DISPATCH_MODEL_TYPE` (~10). DeepInfer
  needs the option row, the second-package import in `attention_backend.py` and the build entry
  (~70). Estimate: **~250 LOC** (range 200–350). The SM100 V4.1 decode at FM@2e54
  (`csrc/cuda_kernels/sm100/decode/sparse/head64/`) is the reference for the 528 B layout.

### E2. `absorb_einsum`: DeepGEMM already dispatches the absorb contraction on SM90

- DG `csrc/apis/einsum.hpp:262-276` maps `"bhr,hdr->bhd"` to `fp8_bmm` for every arch. The other
  two expressions are guarded `arch_major == 10`. `fp8_bmm` sends non-SM100 to `sm90_fp8_bmm`
  (`:245-247`) after `DG_HOST_ASSERT(gran_k_a == 128 and gran_k_b == 128)` (`:246`). The FP8
  `(d, sfd)` output pair is SM100-only (`:224`), so SM90 gets BF16 out: exactly the
  `fp8_einsum_bf16_out` option. `attn.py:160` already keeps `use_fp8_einsum_output` false unless
  the kernel is `fp8_einsum_fp8_out`.
- On SM90 the V4.1 precision is `granularity=128`, `weight_block=(128,128)`, FP32 scales
  (`deepinfer/platform.py:244-251`). So `attn.py:136-157` builds Wv SFs with recipe `(1,128,128)`
  and `:209-220` casts the context per 128 with unpacked scales. Those are the shapes
  `sm90_fp8_bmm` asserts. The code comment at `attn.py:127` ("no verified Hopper FP8-einsum
  dispatch") is out of date at this pin.
- **Bound [F].** Wv has 8 × 1024 × 4096 = 33.55 M elements: 67.1 MB in BF16 and 33.6 MB in FP8
  (+8 KB of FP32 scales). Both forms are HBM-bound below b = 206 tokens (BF16: b FLOP/B vs 206;
  FP8: 2b vs 412). At 4.8 TB/s that is 13.98 µs vs 6.99 µs per layer, so ≤ 2.0× and ≤ 7.0 µs ×
  40 layers = **280 µs per decode step**, less one per-token activation cast per layer.
- Unverified on SM90: `tile_kernels.quant.per_token_cast` (`docs/kernels.md`, `TODO(research)`).
  That is the one dependency the switch adds.

### E3. `moe`: FP8 DeepGEMM is right for prefill; Marlin MXFP4 wins at decode M

- Today: `mlp.py:118-129` calls `m_grouped_fp8_fp4_gemm_nt_contiguous` with `use_psum_layout=True`
  and `expected_m_for_psum_layout`. DG routes it to `sm90_m_grouped_fp8_gemm_contiguous_1d2d`
  (`gemm.hpp:236-239`). The psum layout reads per-expert offsets on device, so the masked variant's
  "no D2H sync" advantage (research-sm90-opts row 11) is already captured. Against DG itself, the
  role is `equal`.
- `m_grouped_bf16_gemm_nt_contiguous` is native on SM90 at this pin (`gemm.hpp:610-612` →
  `sm90_m_grouped_bf16_gemm_contiguous`, `sm90_bf16_gemm.hpp:132`). That settles the
  `TODO(research)` on that row of `docs/kernels.md`.
- **Bound [F].** Per expert-weight element: FP8 128×128 costs 1 + 4/16384 ≈ 1.0 B. MXFP4/32 costs
  0.5 + 1/32 = 0.531 B. Marlin multiplies in BF16 (989 TFLOPS); DG in FP8 (1979). Time per element
  is `max(bytes/4.8e12, 2M/peak)`. Marlin is faster while `2M/989e12 < 1/4.8e12`, i.e. **M < 103
  tokens per expert**. For M ≤ 54 the ratio is 1.0/0.531 = **1.88×**. Above 206 both are
  compute-bound and FP8 is 2× faster.
- V4.1 tokens per expert ≈ B·6/384 = B/64 over the EP group's batch. Decode under 6592 tokens per
  step is in Marlin's region; an 8192-token prefill chunk (M = 128) is in DG's.
- Format fit: V4.1 FP4 experts are E2M1 with UE8M0/32 scales (`platform.py:269`). vLLM's
  Marlin MoE repack takes MXFP4 at group 32 with E8M0 scales (`marlin_utils_fp4.py:230,259,448`)
  under a cc ≥ 75 gate (`ops.cu`, research-kimi-k3 E3). Marlin also keeps the source scales; the
  FP4→FP8 128×128 requantization used today does not.
- Weights cannot switch per call without two resident copies, so `docs/kernels-selection.md`
  makes this a per-deployment `expert_dtype` choice, not a per-shape one.

### E4. `candidate_index` / `decode_index`: sparse logits are SM100-only; a dense-and-gather bridge exists

- Absence: `fp8_fp4_sparse_mqa_logits` asserts `arch_major == 10 and q_sf_optional.has_value()`
  (DG `attention.hpp:380`), as does `fp8_fp4_paged_sparse_mqa_logits` (`:414`). Both metadata
  helpers assert `arch_major == 10` (`:313,344`). The only SM90 logits impls in the DG tree are
  `sm90_fp8_mqa_logits.cuh` and `sm90_fp8_paged_mqa_logits.cuh`.
- The SM90 paged kernel requires `block_kv == 64` (`:201-202`), FP8 Q/KV and 32 or 64 heads
  (`:273-274`), and no `indices` (varlen is SM100-only, `:233`).
- **Bridge bound [F].** The candidate logits equal the dense logits (`relu(q·k)·w` summed over
  heads) restricted to candidate columns. So a dense SM90 call plus a column gather is exact up to
  fp32 summation order. Per query row: dense reads L_c × (128 + 4) B. The torch path, per
  candidate (`index_attn.py:102-130`), reads the record (128 B), writes the gather (128 B), writes
  fp32 keys (512 B), reads and writes the scaled copy (2 × 512 B), and the einsum reads it (512 B):
  ≥ 2304 B. Dense is cheaper while **L_c ≤ 2304/132 × W ≈ 17.5 W**. With W = 2048 × 8 = 16 384
  candidates, that is L_c ≤ 286 720 compressed index entries.

### E5. GLM `kda.decode`: the table's first option can never be picked for GLM-5.3

- `fused_kda_decode` dispatches `case 12/24/48/96` and rejects any other head count
  (`csrc/kimi_k3/fused_kda_decode_kernel.cu:828-841,1023-1025`). vLLM's own gate also requires
  `num_spec == 0` and an FP32 recurrent state (`vllm/models/kimi_k3/nvidia/kda.py:184-211`).
  GLM-5.3 has `linear_attn_config.num_heads 64` (research-glm53 §1), so 64, 32, 16 or 8 heads per
  GPU.
- vLLM's GLM-5.3 model never calls it: `vllm/models/glm5next/common/kda.py:673,760` run
  `fused_recurrent_kda` for both the spec and plain decode paths. research-glm53 row #5 listed the
  kernel as shared with Kimi; that is not true for GLM-5.3's head count.
- In `kernels.toml`, `[families.glm_5_3.roles."kda.decode"]` lists `fused_kda_decode` first, so
  `profile_for(GLM_5_3)` reports it. The table should list `fused_recurrent_kda` first, or the
  role needs a `kda_heads` fact. This is documentation only; `kernels.toml` is unchanged here.

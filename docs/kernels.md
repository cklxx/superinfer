# H200 (SM90) kernel matrix

There is one row per model per kernel. The `Probe key` is what `superinfer.kernels.probe` reports
for that row (`docs/internal-api.md` §10). Probe rows and table rows must stay in one-to-one
correspondence (task T-G1). Group G owns this file.

**Sources.** The rows come from:
- `docs/facts-h200.md`, `docs/facts-models-h200.md`
- `docs/research/research-glm53.md` (GLM-5.3 rows #n)
- `docs/research/research-kimi-k3.md` (Kimi-K3 rows K/M/A/E/N n)
- for DeepSeek-V4.1, the call sites in `deepinfer/` named in the table

The research reports carry the full inventories (53 GLM rows, 23 Kimi rows). This table keeps the
rows superinfer must load, each with exactly one fallback.

**Status vocabulary:**
- `native`: a Hopper code path exists in the cited source.
- `portable`: arch-neutral Triton/CUDA that runs on SM90.
- `SM100-only`: hard-gated to Blackwell.
- `TODO(research)`: not settled from a primary source in round 1. It is settled on an H200 by
  `python -m superinfer.kernels.probe` plus the test named in T-G2.

Nothing in this table was run on SM90 in round 1. The machine is an RTX 4070 Ti SUPER (SM89).

## DeepSeek-V4.1-Flash (`deepseek_v4_1`)

DeepInfer's release targets SM100. What it calls, and what H200 does about each call:

| Probe key | Source repo + path (call site) | Computes | SM90 status | Fallback on SM90 |
|---|---|---|---|---|
| `flash_mla.flash_mla_sparse_fwd` | `deepseek-ai/FlashMLA` (vendor/FlashMLA); `deepinfer/model_executor/layers/attention_backend.py:64` | sparse MQA prefill over top-k indexed latent KV, with attn-sink | `native` at pin `ba89a34`. Removed at DeepInfer's pin `2e5429f`, which also changed the KV format (decision D-14) | none; it is the SM90 path |
| `flash_mla.flash_mla_with_kvcache` | same; `attention_backend.py:125` | sparse MQA decode over paged latent KV | `native` at `ba89a34`, as above | none |
| `flash_mla.fused_norm_rope_attn_rope_cast` | same; `attention_backend.py:51,108`, selected by `deepinfer/model_executor/models/v4_modules/attn.py:87` | fused q-norm + RoPE + sparse attention + output RoPE + per-32 FP8 cast | `SM100-only` (FlashMLA `ba89a34` README). The selector at `attn.py:87` has no arch check, so on SM90 it would pick this kernel (decision D-17) | the unfused DeepInfer branch already in `attention_backend.py`: `tile_kernels` norm/`apply_rotary` + `flash_mla_sparse_fwd` / `flash_mla_with_kvcache` |
| `deep_gemm.fp8_fp4_gemm_nt` | `deepseek-ai/DeepGEMM` (vendor/DeepGEMM); `deepinfer/model_executor/layers/linear.py` | dense linear, FP8 activations × FP8/FP4 weights; DeepInfer uses FP8 block size 32 (MXFP8, UE8M0 scales) | FP8×FP8: `native` (`sm90_fp8_gemm_1d1d/1d2d`), but SM90 wants FP32 scales with 128-blocks, not UE8M0/32 (facts-h200 §2). FP4: none on SM90. Whether the MXFP8/32 checkpoint maps onto the SM90 kernel without requantizing is `TODO(research)` | requantize weights to FP8 128×128 with FP32 scales at load time; the cost is `TODO(research)` |
| `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | same; DeepInfer MoE path | grouped routed-expert GEMM; experts are MXFP4 when the checkpoint has `expert_dtype == "fp4"` (`deepinfer/hugging_face/config.py:264`) | `none` for FP4: every DeepGEMM FP4 kernel is under `sm100_*` (research-kimi-k3 E3) | dequantize to FP8 at load, then `m_grouped_fp8_gemm_nt_contiguous` (`native`, research-glm53 #26), or a Marlin W4A16 MoE (Kimi row `E3` source) (decision D-18) |
| `deep_gemm.fp8_fp4_mega_moe` | same; DeepInfer MoE path | fused dispatch + grouped GEMM + activation + combine megakernel | `SM100-only` (`sm100_fp8_fp4_mega_moe.hpp` only; research-kimi-k3 §5) | DeepEP dispatch/combine + the grouped GEMM row above |
| `deep_gemm.bf16_mega_moe` | same | BF16 variant of the megakernel | `SM100-only` (`sm100_bf16_mega_moe.hpp` only) | DeepEP + `m_grouped_bf16_gemm_nt_contiguous`; its SM90 status is `TODO(research)` |
| `deep_gemm.bf16_mega_gate` | same | fused router gate | `SM100-only` (`sm100_bf16_mega_gate.hpp` only) | `deep_gemm.bf16_gemm_nt` + top-k; `TODO(research)` which top-k kernel |
| `deep_gemm.mega_mhc` | same | fused mHC (hyper-connection) mixing | `SM100-only` (`sm100_mega_mhc.hpp`; SM90 has only `sm90_tf32_hc_prenorm_gemm`) | `tile_kernels.mhc.*` (row below) |
| `deep_gemm.fp8_fp4_sparse_mqa_logits` | same; DeepInfer indexer | indexer logits over selected KV blocks, FP4 indexer QK (`deepseek.py:460`) | `TODO(research)`: SM90 lists only `sm90_mqa_logits`, while sparse logits are under `sm100_*`. No FP4 on SM90 | `TODO(research)`: FP8 indexer via `sm90_mqa_logits`, or vLLM's Triton indexer (`vllm/model_executor/layers/sparse_attn_indexer.py`) |
| `deep_gemm.fp8_fp4_paged_mqa_logits` | same | paged indexer logits (decode) | `TODO(research)`; FP4 is not on SM90 | as above |
| `deep_gemm.fp8_fp4_paged_sparse_mqa_logits` | same | paged sparse indexer logits | `TODO(research)` | as above |
| `deep_gemm.fp8_fp4_mqa_logits` | same | dense indexer logits (prefill) | FP8 path `native` (`sm90_mqa_logits`); FP4 none | FP8 indexer QK |
| `deep_gemm.bf16_gemm_nt` | same | BF16 dense GEMM | `native` (`sm90_bf16_gemm`) | none |
| `deep_gemm.m_grouped_bf16_gemm_nt_contiguous` | same | BF16 grouped GEMM | `TODO(research)` (no grouped variant named in the SM90 list) | per-expert `bf16_gemm_nt` loop |
| `deep_gemm.fp8_einsum` | same | batched FP8 contraction (MLA absorb) | `TODO(research)`: likely `sm90_bmk_bnk_mn`, but unverified | BF16 `torch.einsum` |
| `deep_gemm.cublaslt_gemm_nt` | same | cuBLASLt GEMM wrapper | `portable` (cuBLASLt supports SM90) | none |
| `deep_ep.EPBuffer` | `deepseek-ai/DeepEP` (vendor/DeepEP, pin `f6aa38fe`) | expert-parallel dispatch/combine, intra-node NVLink and inter-node RDMA | `native` ("Hopper or newer", facts-h200 §3) | none |
| `deep_select.topk` | `deepseek-ai/DeepSelect` (vendor/DeepSelect); `deepinfer/model_executor/layers/sampler_utils.py:4` | top-k selection for sampling and the indexer | `TODO(research)`: the README has no arch statement (facts-h200 §4) | `torch.topk` |
| `tile_kernels.quant` | `tile-kernels==2.1.0` (`requirements.txt`), TileLang `tilelang==0.1.15`; `linear.py:150`, `tilelang_ops/{fused_transform,load_paged_kv_cache}.py` | per-token FP8 cast, scale-factor transposes, KV (de)quant | `TODO(research)`: TileLang targets SM90, but tile-kernels' own gating is unread | torch reference ops (`tile_kernels.torch.cast`) |
| `tile_kernels.mhc` | same; `mhc.{sinkhorn,pre_*,post,norm_fn,head_compute_mix,expand}_kernel` | mHC pre/post mixing and Sinkhorn | `TODO(research)` | torch reference |
| `tile_kernels.engram` | same; `engram.{engram_hash,engram_gate_fwd,fused_weight}` | Engram hashing + gate | `TODO(research)` | torch reference |
| `deepinfer.tilelang_ops` | `deepinfer/model_executor/layers/tilelang_ops/*.py` (TileLang, `cuda/` subdir) | metadata prep, KV store/gather, SWA index, sampling, structured-output masks | `TODO(research)` per kernel; TileLang targets SM90 | none (in-tree) |

KV cache dtype: the main KV is FP4 when `use_fp4_sparse_kv` (default True, `hugging_face/config.py:303`)
and MXFP8 otherwise. SM90 has no FP4. Whether `flash_mla` at `ba89a34` reads either format is
`TODO(research)` (decision D-15).

## GLM-5.3-Flash (`glm_5_3`)

`Glm5NextForConditionalGeneration` has 45 layers: 34 KDA and 11 NoPE sparse MLA (DSA). It uses
FP8 E4M3 128×128 block weights, mHC with `hc_mult 4` and 20 Sinkhorn iterations, and 288 experts
with top-8. `zai-org/GLM-5` ships no kernels, so every source is vLLM, FlashInfer or FlashKDA.

| Probe key | Source repo + path | Computes | SM90 status | Fallback on SM90 |
|---|---|---|---|---|
| `flash_kda.prefill` | `vllm-project/FlashKDA` @ `17a037d9`, entry `_flashkda_C.fwd` (vLLM `csrc/flashkda_registration.cpp`) (#2) | chunked KDA prefill: gated delta rule, intra-chunk attention + inter-chunk state | `native` per vLLM's `9.0a` build flag; not confirmed inside FlashKDA (research-glm53 §7.7) | Triton `chunk_kda_with_fused_gate`, `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` (#3) |
| `kda.decode` | vLLM `csrc/kimi_k3/fused_kda_decode_kernel.cu` (`__CUDA_ARCH__ >= 900`) (#5) | one-token recurrent KDA state update | `native` | Triton `fused_recurrent_kda` (#4) |
| `causal_conv1d` | vLLM `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` (#6) | depthwise conv1d (kernel 4) on q/k/v before the delta rule | `portable` | none |
| `fla.fused_rms_norm_gated` | vLLM `vllm/third_party/flash_linear_attention/ops/kda.py` (#7) | gated RMSNorm on KDA output | `portable` | none |
| `kda.state_checkpoint` | vLLM `vllm/model_executor/layers/mamba/kda_checkpoint.py`, `mamba/ops/{scatter_states,gather_initial_states}.py` (#8) | KDA state snapshots for chunked prefill and prefix reuse | `portable` | none; the snapshot cadence is decision D-3 |
| `flashinfer.mla_sparse_sm90` | vLLM `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py` over FlashInfer `BatchMLAPagedAttentionWrapper` (`csrc/batch_mla_sm90_*.cu`), FlashInfer ≥ 0.6.18 (#9, #10) | NoPE sparse MLA, 512-d latent, `page_size=1` so the top-k index is the page table | `native` | none on SM90; FlashMLA's NoPE support (`head_dim_kpe=0`) is unverified (research-glm53 §7.9) |
| `deep_gemm.fp8_paged_mqa_logits` | vLLM `vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py` → DeepGEMM (#17) | DSA indexer logits over the whole context (FP8) | `native` | Triton indexer `vllm/model_executor/layers/sparse_attn_indexer.py` |
| `indexer.topk` | vLLM `vllm/model_executor/layers/indexer_topk.py`, `csrc/{persistent_topk.cuh,cooperative_topk.cu}` (#18) | top-2048 per query from indexer logits | `portable` | FlashInfer `flashinfer/topk.py` (#19) |
| `glm5.kpool_compress` | vLLM `vllm/models/glm5next/nvidia/ops/kpool_compress.py` (#20) | FWHT-128 + FP8 quant, 4:1 k-pool compression into the index cache | `portable` (Triton) | none |
| `moe.triton_cutlass_fp8` | vLLM `vllm/model_executor/layers/fused_moe/experts/triton_cutlass_moe.py` (#23) over `csrc/quantization/w8a8/cutlass/moe/grouped_mm_c3x_sm90.cu` (#25) | routed MoE: grouped FP8 GEMM ×2 + clamped SwiGLU, 128×128 block scales | `native`; the SM90 default at TP (oracle #22) | `fused_moe.py` Triton kernel (#27) |
| `moe.flashinfer_cutlass_fp8` | vLLM `fused_moe/experts/flashinfer_cutlass_moe.py` (#24) | same, FlashInfer CUTLASS | `native`; the SM90 default at EP > 1 | `moe.triton_cutlass_fp8` |
| `moe.grouped_topk_sigmoid` | vLLM `csrc/moe/grouped_topk_kernels.cu` (#28) | `noaux_tc` sigmoid router + bias, top-8 of 288, FP32 | `portable` | `fused_topk_bias_router.py` |
| `moe.ep_dispatch` | DeepEP (`deepseek-ai/DeepEP`) via vLLM `prepare_finalize/deepep_*` (#33) | EP all-to-all | `native` | `no_dp_ep.py` (TP-only) |
| `fp8.scaled_mm_blockwise` | vLLM `csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8.cu` (#34) | every non-expert FP8 linear, 128×128 block scales | `native` | DeepGEMM `fp8_gemm_nt` (SM90) |
| `fp8.per_token_group_quant` | vLLM `csrc/quantization/w8a8/fp8/per_token_group_quant.cu` (#36) | dynamic activation FP8 quant | `portable` | none |
| `mhc.tilelang` | vLLM `vllm/model_executor/kernels/mhc/tilelang_kernels.py` (#41) | mHC 4-stream expand/contract + 20-iteration Sinkhorn | `TODO(research)` (TileLang SM90 codegen unverified, research-glm53 §7.6) | `mhc/triton.py`, then `mhc/torch.py` |
| `glm5.fused_eh_norm` | vLLM `vllm/models/glm5next/nvidia/ops/fused_eh_norm.py` (#43) | MTP draft input norm + concat | `portable` | torch unfused |
| `sampler.topk_topp` | vLLM `csrc/sampler.cu` (#46) | top-k/top-p sampling over 154 880 vocab | `portable` | FlashInfer `sampling.py` (#47) |

KV cache dtype: BF16 on SM90 is the safe default. vLLM's recipe and `flashinfer_mla_sparse_sm90.py`
contradict each other on FP8 KV for Hopper (research-glm53 §3.3; decision D-15).

## Kimi-K3 (`kimi_k3`)

Kimi-K3 has 93 layers: 69 KDA and 24 gated NoPE MLA (576-wide cache), plus AttnRes with
block_size 12 (8 blocks). Only the 896 routed experts (top-16) are MXFP4; everything else is BF16.
It uses latent MoE (7168→3584), SiTU-GLU, and the MoonViT-V2 vision tower. The checkpoint is about
1.68 TB, so it needs 16 × H200 (decision D-12). Rows are in the order research-kimi-k3 §4
recommends building them.

| Probe key | Source repo + path | Computes | SM90 status | Fallback on SM90 |
|---|---|---|---|---|
| `moe.marlin_mxfp4` | vLLM `csrc/moe/marlin_moe_wna16/{ops.cu,marlin_template.h}`, `quantization/utils/marlin_utils_fp4.py` (E3) | routed-expert grouped GEMM, MXFP4 dequant in register → BF16 MMA, `3584→3072→3584` | `native` (cc ≥ 75 gate, `ops.cu:300`); the vLLM H200 recipe forces `--moe-backend marlin` | none: every native-FP4 MoE path (DeepGEMM `sm100_fp8_fp4_*`, TRT-LLM MXFP4, CUTLASS MXFP4) is `SM100-only` |
| `kimi_k3.attn_res` | vLLM `vllm/models/kimi_k3/nvidia/ops/attn_res.py` Triton `_attn_res_kernel` (A1); native `csrc/kimi_k3/attn_res_kernel.cu` | block attention-residual: softmax over ≤ 9 depth sources, twice per layer | native kernel is `SM100-only` (`attn_res.py:189-201`); the Triton path is `portable` | the Triton `_attn_res_kernel` *is* the SM90 path |
| `flash_kda.prefill_k3` | `MoonshotAI/FlashKDA` (branch `master`, package `flash_kda`): `csrc/smxx/fwd_kernel{1,2}.cuh`, `csrc/flash_kda.cpp` (K2) | chunked KDA prefill (chunk 16), full-rank gate, `lower_bound -5` | `native` (README "SM90 and above", H20 benchmark, no `tcgen05` in `csrc/`) | FLA `fla/ops/kda/chunk.py` (Triton) |
| `kda.decode_k3` | vLLM `csrc/kimi_k3/fused_kda_decode_kernel.cu`, gate `vllm/models/kimi_k3/nvidia/kda.py:184-211` (K4) | fused conv-state + recurrent delta-rule + gated norm, one token | `native` (`is_device_capability(90)`) | FLA `fla/ops/kda/fused_recurrent.py` |
| `flash_mla.dense_nope_576` | vLLM `vllm/v1/attention/backends/mla/flashmla.py`, `vllm/v1/attention/ops/flashmla.py` (vendored FlashMLA) (M3, M4) | dense gated NoPE MLA prefill and decode over the 576-wide latent cache, block 64 | `native`, and Hopper-only (`is_flashmla_dense_supported`, `flashmla.py:51-58`) | none. Whether DeepInfer's vendored FlashMLA (`ba89a34`) exposes the same dense path is `TODO(research)` |
| `kimi_k3.mla_kv_insert` | vLLM `csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu` (M2) | concat latent(512) + unrotated rope(64), scatter into the paged cache | `portable` | none |
| `causal_conv1d_k3` | `Dao-AILab/causal-conv1d` `csrc/causal_conv1d_{fwd,update}.cu` via vLLM `mamba/ops/causal_conv1d.py` (K1) | depthwise conv1d W=4 + SiLU with state carry | `portable` (the arch floor is inferred, not read; research-kimi-k3 §5) | FLA `fla/modules/causal_conv1d/ops.py` |
| `act.situ_and_mul` | vLLM `csrc/activation_kernels.cu` (`torch.ops._C.situ_and_mul`) (E4) | SiTU-GLU over concatenated gate‖up | `portable` | none. It must not be replaced with SiLU/SwiGLU |
| `kimi_k3.latent_moe` | vLLM `vllm/models/kimi_k3/nvidia/latent_moe_runner.py` (E2) | latent down-proj → RMSNorm → up-proj around the routed experts | tier 0 `TAIL_FUSION` is `SM100-only`; tier 1 `ALLREDUCE_OVERLAP` is `portable` | tier 1 |
| `moe.grouped_topk_sigmoid_k3` | vLLM `csrc/moe/grouped_topk_kernels.cu` (E1) | sigmoid router + bias, top-16 of 896, FP32 | `portable` | none |
| `moe.ep_dispatch_k3` | `MoonshotAI/MoonEP` (`master`) `moonep/{dispatch,combine}.py` (E5) | EP all-to-all with redundant experts | `native` (H20 EP=8 benchmarks) | DeepEP |
| `fla.fused_rms_norm_gated_k3` | FLA `fla/modules/norm/fused_norm_gate.py` (K7) | KDA output gated RMSNorm | `portable` | none |
| `kimi_k3.low_latency_proj` | vLLM `vllm/models/kimi_k3/nvidia/low_latency_gemm.py` `KIMI_K3_PROJECTIONS_SM90` (K8) | low-M decode projections | `native` via its own SM90 table (`torch.mm` + `dsv3_fused_a_gemm`) | `torch.mm` |
| `moonvit.attention` | vLLM `vllm/model_executor/models/moonvit.py` (N3) | MoonViT-V2 vision tower attention | `native` via FA2/FA3; the FA4 warmup is `SM100-only` | skip the vision tower (text-only serving) |

KV cache dtype: BF16 on SM90 (the vLLM H200 recipe enables no FP8 KV and no prefix caching; 32K
context cap). Whether superinfer's prefix reuse is safe for Kimi-K3 on SM90 is `TODO(research)`.

## MPK engine (`superinfer.engine.mpk`)

| Probe key | Source repo + path | Computes | SM90 status | Fallback on SM90 |
|---|---|---|---|---|
| `mirage.persistent_kernel` | `mirage-project/mirage` branch `mpk` | whole-model decode step compiled into one persistent megakernel | `TODO(research)`: SM90 coverage and the set of supported architectures are unread (decision D-13) | `--engine deepinfer` |

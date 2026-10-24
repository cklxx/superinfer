# Kimi-K3 → H200 (SM90) Kernel Inventory

Purpose: sourced inventory of the GPU kernels required to serve `moonshotai/Kimi-K3` on
NVIDIA H200 (SM90, 141 GB, 4.8 TB/s HBM3e). Written for the **superinfer** design doc.

Every repo/path below was fetched and verified with `gh api` / `raw.githubusercontent.com` on
2026-10-24 unless explicitly marked **[UNVERIFIED]**. Claims that come from reading kernel
source or vLLM gating logic (not just prose) are marked **[code-verified]** with the file that
proves it. Anything I derived by arithmetic instead of reading a source is marked **[derived]**.

---

## 1. Architecture facts that determine the kernel set

Sources: `huggingface.co/moonshotai/Kimi-K3/resolve/main/config.json`, `README.md` §2,
`modeling_kimi_linear.py`, `configuration_kimi_k3.py`. Repo `MoonshotAI/Kimi-K3` contains
only `README.md`, `LICENSE`, `assets/`, `k3_tech_report.pdf` — **no kernel or modeling code**
(verified via git tree). Reference modeling code lives on the HF repo, not GitHub.

| Fact | Value | Consequence for kernels |
|---|---|---|
| Total / activated params | 2.8T / 104B (README) | MXFP4 checkpoint ≈ 1.4 TB routed-expert weights alone [derived: 2.752T × 0.5 B] |
| Layers | 93 (`num_hidden_layers`) | — |
| Attention layer schedule | 69 KDA + 24 Gated MLA | Two completely separate attention kernel stacks, 3:1 interleaved |
| MLA layer indices | `full_attn_layers` = 4,8,…,88,92,93 → 0-based idx {3,7,…,87,91,92} — last two back-to-back | MLA kernels are latency-critical but only 26% of layers |
| KDA layer indices | `kda_layers` (1-based, 69 entries) via `is_kda_layer(i) = (i+1) in kda_layers` | 69 layers of recurrent (stateful) compute |
| Dense vs MoE | `first_k_dense_replace: 1` → layer 0 dense MLP (`intermediate_size 33792`), layers 1–92 MoE | One BF16 dense MLP + 92 MoE blocks |
| hidden / heads | 7168 / 96 | — |
| MLA geometry | `q_lora_rank 1536`, `kv_lora_rank 512`, `qk_nope_head_dim 128`, `qk_rope_head_dim 64`, `v_head_dim 128`, `mla_use_nope: true`, `mla_use_output_gate: true` | MLA cache head_size = **576**; q head_dim 192, scaling 192^-0.5 |
| MLA positional encoding | **NoPE** — `KimiMLAAttention.__init__` asserts `use_nope`, sets `self.rotary_emb = None` and applies no rotation; vLLM: "optional rotary embedding (disabled for the target model's NoPE layers, enabled for DSpark)" | No RoPE kernel on the 64 rope-dims for the target; the 64 dims are stored unrotated. RoPE *is* needed for the DSpark draft |
| **Attention Residuals** | `attn_res_block_size: 12` (`use_attn_residuals` is on iff this is non-None). Each layer has `self_attention_res_proj` + `mlp_res_proj` (`Linear(7168, 1)`, no bias) and `self_attention_res_norm` + `mlp_res_norm` (RMSNorm). Replaces the plain `residual + x` add on **both** sublayers with attention over ≤9 depth-sources, blocked at `layer_idx % 12 == 0` → 8 blocks | Adds **2 softmax-over-depth reductions per layer** (186 total) — a new mandatory kernel category with no DeepSeek-V3 analogue |
| KDA geometry | `head_dim 128`, `num_heads 96`, `short_conv_kernel_size 4`, `use_full_rank_gate: true`, `gate_lower_bound: -5.0` | K gains 3 depthwise conv1d (W=4, SiLU), full-rank decay gate (not low-rank), bounded log-gate |
| KDA state | `chunk_kda(... initial_state, transpose_state_layout=True)`; state `[B,H,V,K]` bf16 or fp32 | 96×128×128 per layer = 3 MiB bf16 → **207 MiB** for 69 layers (414 MiB @fp32) [derived] |
| KDA conv state | 3 conv buffers (q,k,v) of `[W=4, 96×128]` | ≈19.4 MiB total bf16 [derived] |
| **KV cache layout** | MLA only: single latent cache, `head_size = kv_lora_rank + qk_rope_head_dim = 512 + 64 = 576`, 24 layers (vLLM `KimiK3MLAAttention.head_size`) | **27.0 KiB/token** bf16, 13.5 KiB/token fp8 [derived]. 1M ctx = 27 GiB bf16 per sequence |
| Decode KV variants | `bf16` / plain `fp8` / `fp8_ds_mla` (vLLM `mla.py` docstring) | On SM90 the recipe uses bf16 (no `--kv-cache-dtype fp8`) |
| MoE | `num_experts 896`, `num_experts_per_token 16`, `num_shared_experts 2`, `moe_intermediate_size 3072`, `routed_expert_hidden_size 3584`, `latent_moe_use_norm: true`, `moe_layer_freq 1` | **Latent MoE**: 7168→3584 down, experts operate in 3584, RMSNorm, 3584→7168 up |
| Router | `moe_router_activation_func: sigmoid`, `topk_method: noaux_tc`, `moe_renormalize: true`, `routed_scaling_factor: 1.0`, `num_expert_group 1`, `topk_group 1` | Sigmoid + `e_score_correction_bias` top-16, no group-limited routing (group branch dead code here) |
| Activation | `hidden_act: situ`, `activation_situ_beta 4.0`, `activation_situ_linear_beta 25.0` | **SiTU-GLU** (not SwiGLU/SiLU). gate/up are concatenated → one fused `situ_and_mul` op |
| Quantization | `mxfp4-pack-quantized`, group_size 32, 4-bit, symmetric, `scale_dtype: torch.uint8` (E8M0), `quant_method: compressed-tensors`; **ignore**: `re:.*self_attn.*`, `.*shared_experts.*`, `mlp.(gate|up|gate_up|down)_proj`, `lm_head`, `vision_tower`, `mm_projector` | **Only the 896 routed experts are MXFP4.** All attention projections, shared experts, layer-0 MLP, lm_head, vision stay BF16 |
| dtype | `bfloat16` | MXFP4 weights are dequantized to BF16 for compute on SM90 |
| Context | `max_position_embeddings 1048576` | vLLM caps H200 at **32768** (see §3) |
| Vocab | 163840 | lm_head 163840×7168 |
| Vision | MoonViT-V2, 401M, 27 layers, `vt_hidden_size 1024`, patch 14, `merge_kernel_size [2,2]`, `merge_type sd2_tpool`, `mm_projector_type patchmergerv2`, `qkv_hidden_size 1536`, `vt_intermediate_size 4096`, 2D RoPE (`pos_emb_type divided_fixed`) | Separate ViT attention stack; text-only serving skips it (`--language-model-only`) |
| Speculative decoding | `num_nextn_predict_layers: 0` (no MTP head in the base checkpoint) | Spec decode uses an **external draft** (`Inferact/Kimi-K3-DSpark`, DSpark, K=4–8), not a built-in MTP layer |

**Load-bearing architectural consequence:** K3 is not a DeepSeek-V3 clone. Three of its four
attention-adjacent primitives (KDA, Attention Residuals, latent MoE with 3584 bottleneck, SiTU-GLU)
have no equivalent in the SM90-era DeepSeek kernel stack, so a superinfer backend cannot reuse
FP8 MLA + DeepGEMM grouped-GEMM + SwiGLU as-is.

---

## 2. Kernel inventory

Column meanings: **SM90?** = does this exact code path run on Hopper per its own source gating;
**SM90 fallback** = what superinfer must use instead when the fast path is Blackwell-only.

### 2.1 Kimi Delta Attention (69 layers)

| # | Kernel — what it computes | Repo + path | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| K1 | **KDA shallow causal conv**: depthwise causal conv1d, `W=4`, SiLU, per-stream, with conv-state carry (`causal_conv1d_fn` prefill / `causal_conv1d_update` decode) | `Dao-AILab/causal-conv1d` → `causal_conv1d/causal_conv1d_interface.py`, `csrc/causal_conv1d_fwd.cu`, `csrc/causal_conv1d_update.cu`; called from `vllm-project/vllm` → `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` | bf16 in/out, fp32 accumulate | **Yes** — arch-portable CUDA (sm80+) | Triton `ShortConvolution` in `fla-org/flash-linear-attention` → `fla/modules/causal_conv1d/ops.py` |
| K2 | **KDA forward, chunked (prefill)**: gate activation (`exp(A_log·σ(·))` w/ `lower_bound=-5`), q/k L2-norm, decay cumsum, delta-rule UT transform `L`, `T=I−L` inverse, intra-chunk attention, inter-chunk state recurrence, output. Split into **K1 (token-parallel)** + **K2 (head-parallel, sequential over chunks)** | `MoonshotAI/FlashKDA` → `csrc/smxx/fwd_kernel1.cuh` (27 KB), `csrc/smxx/fwd_kernel2.cuh` (42 KB), `csrc/smxx/fwd_launch.cu`, `csrc/flash_kda.cpp` (torch op `flash_kda.fwd`), `flash_kda/__init__.py`, `setup.py` (`FLASH_KDA_CUDA_ARCHS=auto\|all\|90a,100a`) | bf16 q/k/v/g/out; `A_log`, `dt_bias` fp32; on-chip state **bf16** with fp32 FMA updates | **Yes.** Three independent proofs: README "Requirements: SM90 and above"; `BENCHMARK_H20.md` (Hopper/H20, T=8192 H=96 D=128 → 1.85–2.29× vs FLA); deep-dive doc: "SM80-only MMA path … portable across a wide range of modern NVIDIA GPUs"; and **no `tcgen05`/`SM100` intrinsic anywhere in `csrc/`** (only `SM90_TMA_LOAD/STORE` CUTLASS wrappers) [code-verified by grep] | — this *is* the SM90 path. Slower Triton fallback: `fla-org/flash-linear-attention` → `fla/ops/kda/chunk.py` (+ `chunk_intra.py`, `chunk_intra_token_parallel.py`, `wy_fast.py`, `chunk_fwd.py`), vendored in vLLM as `vllm/third_party/flash_linear_attention/ops/kda.py`. FLA uses `CHUNK=64`, FlashKDA uses `CHUNK=16` |
| K3 | **KDA prefill, FlashInfer path**: single-sequence BF16 prefill via CuTe-DSL persistent kernel; optional cuDNN fused SM100 engine; optional TIRx | `flashinfer-ai/flashinfer` → `flashinfer/kda_prefill.py`, `flashinfer/kda.py`, `csrc/kda/ptx/fixed_h96.ptx`, `csrc/kda/ptx/fixed_h64.ptx`, `flashinfer/jit/flash_kda.py`, `flashinfer/jit/cake_kda.py` | bf16 | **NO — SM100/SM103 only.** vLLM gate raises: "FlashInfer KDA prefill requires CUDA SM100 or SM103, bfloat16 activations and recurrent state, head_dim=128, a bounded KDA gate" ([code-verified] `vllm/models/kimi_k3/nvidia/kda.py:509`) | K2 (FlashKDA). vLLM's `resolve_kda_prefill_backend` order is `flashinfer → flashkda → triton`, so SM90 lands on flashkda automatically |
| K4 | **KDA decode (1 token/step, no spec)**: fused conv-state update + recurrent delta-rule step + gated norm, single kernel | `vllm-project/vllm` → `csrc/kimi_k3/fused_kda_decode_kernel.cu` (47 KB), exposed as `torch.ops._C.fused_kda_decode`, gated in `vllm/models/kimi_k3/nvidia/kda.py:184-211` | bf16 activations + bf16 conv state + **fp32 or bf16** recurrent state | **Yes** — gate is literally `is_device_capability(90) or family(100) or family(120)` [code-verified] | Triton `fused_recurrent_kda` in `fla/ops/kda/fused_recurrent.py` (also vendored at `vllm/third_party/flash_linear_attention/ops/kda.py`) |
| K5 | **KDA decode, FlashInfer fused/packed** (incl. 1–7 spec tokens, `lower_bound<0`) | `flashinfer` → `flashinfer/kda_decode.py` | bf16 in, bf16 conv state, fp32/bf16 recurrent | **NO — SM10x only** ("FlashInfer fused KDA decode requires CUDA SM100 family") [code-verified `kda.py:356`] | K4 native (or K6) |
| K6 | **SSM/conv state recovery for spec decode (RecoverSSM)**: rewind/commit conv+recurrent state across speculative token trees | `vllm` → `vllm/models/kimi_k3/nvidia/ops/recoverssm.py` (Triton), `vllm/models/kimi_k3/nvidia/recoverssm/kernels.py`, `.../recoverssm/cutedsl/{commit,verify,verify_ws}.py` | bf16/fp32 state | **Partial** — CuTe-DSL "verify/commit" path is gated `is_device_capability_family(100)` (`get_use_cute_recoverssm`); the Triton kernels are arch-neutral | Triton `recoverssm.py` on SM90 |
| K7 | **KDA gated output RMSNorm**: `RMSNorm(o) * sigmoid(g_proj(x))`, full-rank gate (12288 = 96×128) | `fla-org/flash-linear-attention` → `fla/modules/norm/fused_norm_gate.py` (`FusedRMSNormGated`), Triton `layer_norm_gated_fwd*` in `vllm/third_party/flash_linear_attention/ops/kda.py`; registered as `+fused_rms_norm_gated` custom op | bf16, fp32 stats | **Yes** — pure Triton | — |
| K8 | **KDA qkv/gate/f_a/beta fused projection** (decode, low-M): `[q,k,v,g_full,f_a]` from 7168, `f_b_proj`, `b_proj`; per-shape autotuned plan `KIMI_K3_PROJECTIONS_SM90` | `vllm` → `vllm/models/kimi_k3/nvidia/low_latency_gemm.py` (the file is literally subtitled "decode GEMM selection for unquantized BF16 on SM90/SM100/SM103/SM107", with a dedicated `KIMI_K3_PROJECTIONS_SM90` table for H200) + `vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py` | bf16 | **Yes, via a separate SM90 table**: FlashInfer cute-dsl BF16 GEMM "rejects SM90 during backend validation", so SM90 falls back to `torch.mm` for the QKVG branch and `ops.dsv3_fused_a_gemm` (`csrc/.../dsv3_fused_a`) for the F_A/beta branch [code-verified `llg.py:68-78, 726-731`] | (that fallback *is* the SM90 path) |

### 2.2 Gated MLA (24 layers)

| # | Kernel — what it computes | Repo + path | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| M1 | **MLA q/kv-A fused projection + output gate**: `q_a 7168→1536` → RMSNorm → `q_b 1536→96×192`; `kv_a 7168→576`; `g_proj 7168→12288` (sigmoid gate). Fused as `fused_qkv_a_proj` / `fused_qkv_a_g_proj` weights | `vllm` → `vllm/models/kimi_k3/nvidia/mla.py` (weight merge) + `ops.dsv3_fused_a_gemm` | bf16 | **Yes** | — |
| M2 | **MLA latent KV cache insert**: concat `kv_a_latent(512)` + `k_rot(64)` per token, quantize-if-fp8, scatter into paged cache; separate prefill (`fused_mla_key_concat_ds_mla_insert`) and decode (`fused_mla_decode_q_concat_kv_cache_insert`) variants | `vllm` → `vllm/models/kimi_k3/nvidia/ops/fused_mla_key_concat_kv_cache.py`; CUDA kernel `csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu` (79 KB) | bf16 → bf16 / fp8 / `fp8_ds_mla` | **Yes** (generic CUDA) — recipe's Hopper profile runs it bf16 | — |
| M3 | **Gated MLA prefill**: `run_prefill_new_tokens` over the 576-wide latent cache; `kv_b_proj` applied per chunk (W_UK-style) | `vllm` → `vllm/v1/attention/backends/mla/flashmla.py` (+ `vllm/v1/attention/ops/flashmla.py`, vendored `vllm/third_party/flashmla`) | bf16 compute; KV bf16 (fp8 / fp8_e4m3 also in `supported_kv_cache_dtypes`) | **Yes — and this is a SM90-native path.** `FlashMLABackend.supports_compute_capability` = `major in [9,10]`; but the *dense* gate `is_flashmla_dense_supported()` returns "FlashMLA Dense is only supported on **Hopper** devices" (`is_device_capability_family(90)`) [code-verified `vllm/v1/attention/ops/flashmla.py:51-58`]. Requires `vllm._flashmla_C` + `_flashmla_extension_C` compiled for sm90. Kernel block size fixed at **64** | — (H200 uses this; Blackwell switches to TOKENSPEED_MLA / TRTLLM_RAGGED, so **MLA is the one part of K3 that is better-served on H200 than the MoE is**) |
| M4 | **Gated MLA decode**: `W_UK` absorb (BMM1) → `forward_mqa` → `W_UV` up-proj (MQA, 96 heads) → sigmoid output gate | same `flashmla.py` (`flash_mla_with_kvcache`, `get_mla_metadata_dense[_fp8]`), `flash_mla_with_kvcache_fp8` | bf16; fp8 KV code path exists (`flash_mla_with_kvcache_fp8` + `get_mla_metadata_dense_fp8`) but the H200 recipe does not enable it | **Yes** (same Hopper-only dense gate; `supports_dcp: True`) | — |
| M5 | Blackwell-only MLA variants (FYI, not SM90): `TOKENSPEED_MLA` decode, `TRTLLM_RAGGED` prefill, `flashinfer_mla_sparse_sm90` (sparse only) | `vllm/v1/attention/backends/mla/tokenspeed_mla.py`, `.../flashinfer_mla.py`, `.../flashinfer_mla_sparse_sm90.py` | fp8 KV | TOKENSPEED/TRTLLM = Blackwell; note `flashinfer_mla_sparse_sm90.py` exists but is **sparse** MLA, irrelevant to K3's dense NoPE MLA | FLASHMLA (M3/M4) |

### 2.3 Attention Residuals (Block AttnRes, every layer, 2× per layer)

| # | Kernel — what it computes | Repo + path | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| A1 | **Block AttnRes**: per sublayer, `V = stack(completed block reps, current partial sum)`; `K = RMSNorm(V)`; `logits = K · w_l` (learned `d`-vector); `softmax` over the depth axis; `h = Σ α_i V_i`. Blocking: `self.layer_idx % attn_res_block_size == 0` on the **layer** index, so `attn_res_block_size: 12` = 12 layers/block → **ceil(93/12) = 8 blocks** (verified against the native kernel's `num_blocks <= 8` gate; the last block holds layers 84–92) | `vllm` → `csrc/kimi_k3/attn_res_kernel.cu` (39 KB), exposed as `torch.ops._C.kimi_k3_attn_res`; called from `vllm/models/kimi_k3/nvidia/ops/attn_res.py`. Semantics paper+code: `MoonshotAI/Attention-Residuals` → `README.md`, `Attention_Residuals.pdf` (arXiv 2603.15031) | bf16 values, fp32 logits/softmax | **NO — native kernel is `is_device_capability_family(100)` and only compiled under CUDA ≥13** [code-verified `attn_res.py:189-201`] | **Triton `_attn_res_kernel`** in the same file (fallback arm, lines 214–249). vLLM ships it as the general path; tuned `block_l`/`num_warps` split at `num_tokens >= 256`. This is a memory-bound reduction (7168-wide, ≤9 sources) — cheap, but it must exist, and it is the only K3 primitive with **no** SM90-native kernel at all |
| A2 | Fused AttnRes for low-latency decode | `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/attn_res/kernel.py` | bf16 | **NO** — CuTe-DSL specialized decode (SM100) | A1's Triton path |

### 2.4 MoE (92 layers, 896 routed experts, top-16)

| # | Kernel — what it computes | Repo + path | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| E1 | **Router**: fp32 logits (7168→896), sigmoid, `+e_score_correction_bias`, top-16 (group branch inert: `num_expert_group=1`), renormalize to sum 1, ×1.0 | `vllm` → `csrc/moe/grouped_topk_kernels.cu`, `csrc/moe/topk_softmax_kernels.cu`, `csrc/moe/moeTopKFuncs.cuh` | fp32 logits → fp32 weights | **Yes** (generic CUDA) | — |
| E2 | **Latent down-proj → RMSNorm → up-proj**: `7168→3584` (routed_expert_down_proj), RMSNorm over 3584, `3584→7168` (up_proj) | `vllm` → `vllm/models/kimi_k3/nvidia/latent_moe_runner.py` | bf16 | **Partial** — tier 0 (`TAIL_FUSION`: latent reduce + RMSNorm + shared reduce-scatter + multicast up-proj, "tcgen05-based … require an SM100 NVIDIA device") is SM100-only, gated `is_device_capability_family(100)` [code-verified `latent_moe_runner.py:70-80`] | tier 1 `ALLREDUCE_OVERLAP` — "the portable default": reduce latent, up-project full hidden from replicated weight, hide shared all-reduce behind the up-proj GEMM on an aux stream |
| E3 | **Routed expert GEMM (the hot kernel)**: grouped/masked GEMM over 896 experts, `3584→3072` (w1‖w3 fused) then `3072→3584` (w2), with SiTU-GLU between, plus per-token top-16 weighted sum | **SM100 fast paths**: `flashinfer` `FLASHINFER_TRTLLM_MXFP4_MXFP8/BF16` (`vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py`); `vllm` `CUTLASS_MXFP4_MXFP4`; `DeepGEMM` `csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp` + `sm100_fp8_fp4_mega_moe.hpp` | MXFP4 weights (E2M1, group 32, E8M0 scale) × MXFP8 activations | **NO for all native-FP4 paths.** Verified structurally: **every** FP4 kernel in DeepGEMM lives under an `sm100_*` path (`sm100_fp8_fp4_gemm_1d1d`, `sm100_fp8_fp4_mega_moe`, `sm100_bf16_mega_moe`); the `sm90_*` set is `fp8_gemm_1d1d/1d2d`, `bf16_gemm`, `mqa_logits`, `bmk_bnk_mn`, `tf32_hc_prenorm_gemm` — **no FP4**. `Mxfp4MoeBackend` docstring labels the DeepGEMM FP4 backend "SM100+" [code-verified: `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:136`] | **MARLIN W4A16** — `vllm` `csrc/moe/marlin_moe_wna16/{ops.cu,marlin_template.h}` + `vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py`. Runs MXFP4 through the int4/WNA16 Marlin pipeline: dequant-in-register to BF16, BF16 tensor-core MMA, no FP4 hardware needed. Arch gate is `compute capability >= 75` with special cases for 89/120 [code-verified `csrc/moe/marlin_moe_wna16/ops.cu:300`] → **SM90 works**. This is exactly what the vLLM H200 recipe forces: `--moe-backend marlin` |
| E4 | **SiTU-GLU**: `situ(a) = a·σ(βa)·tanh(linear_beta·a)`-style gated linear unit, fused over concatenated gate‖up | `vllm` → `csrc/activation_kernels.cu` (`torch.ops._C.situ_and_mul`), bound in `csrc/torch_bindings.cpp`, dispatched from `vllm/model_executor/layers/fused_moe/activation.py` (`MoEActivation.SITU`, `activation_situ_beta`, `activation_situ_linear_beta`) | bf16 in/out, fp32 math | **Yes** (generic CUDA; also has `situ_mul_fp8_quant` variant) | — |
| E5 | **EP dispatch / combine** (multi-node expert parallel; MoonEP: dynamic redundant experts, NVLink buffers, prefetch) | `MoonshotAI/MoonEP` → `moonep/dispatch.py`, `moonep/combine.py`, `moonep/dispatch_epilogue.py`, `moonep/combine_prologue.py`, `moonep/prefetch.py`, `csrc/nvl_shared_buffer.cuh`, `moonep/buffer.py` | bf16 (also fp8 paths) | **Yes** — README benchmarks are "H20 with EP=8" (SM90), "Supported Devices: NVIDIA GPU" | DeepEP (`deepseek-ai/DeepEP`) or plain all-to-all + Marlin local GEMM |
| E6 | **Shared experts**: 2 shared experts as one dense MLP, `7168→(3072×2=6144)→7168`, SiTU-GLU, added to routed output | `vllm/model_executor/layers/fused_moe/...` (dense fused path) + E4; weights **not** quantized | bf16 | **Yes** | — |

### 2.5 Elementwise / norm / output / vision

| # | Kernel — what it computes | Repo + path | Precision | SM90? | SM90 fallback |
|---|---|---|---|---|---|
| N1 | RMSNorm (pre-attn, post-attn, q_a/kv_a, latent-MoE, AttnRes norms); eps 1e-5 | `vllm` layernorm kernels (`csrc/layernorm_kernels.cu` lineage; `vllm/model_executor/layers/layernorm.py`) | bf16, fp32 stats | **Yes** | — |
| N2 | lm_head + logits + sampling (163840 vocab, tied=False) | `vllm` `csrc/lm_head.cu` / cuBLAS + sampler kernels; on SM90 the recipe disables custom all-reduce and flashinfer autotune only | bf16 | **Yes** | — |
| N3 | **MoonViT-V2 vision tower**: patch embed 14×14 → 27 blocks (2D RoPE `divided_fixed`, 12 heads × 128, `qkv_hidden_size 1536`) with ViT attention, then `sd2_tpool` 2×2 merge + `patchmergerv2` projector → 7168 | `vllm` → `vllm/model_executor/models/moonvit.py`, `vllm/model_executor/models/kimi_k25_vit.py`, `vllm/models/kimi_k3/common/mm_preprocess.py`, `vllm/models/kimi_k3/nvidia/ops/vision_fa4_warmup.py` | bf16 (ViT), FA on ViT | **Yes** for ViT attention via FA2/FA3 (`config.vision_config._attn_implementation: flash_attention_2`). FA4 warmup path (`_fa_version == 4`) is Blackwell | FA2/vLLM FlashAttention; skip entirely with `--language-model-only` |
| N4 | **DSpark draft (spec decode)**: MLA with RoPE enabled + own KDA + RecoverSSM commit/verify | `vllm` → `vllm/models/kimi_k3/nvidia/dspark_mla.py`, `vllm/models/kimi_k3/nvidia/mtp.py`, `vllm/models/kimi_k3/nvidia/kda_checkpoint.py` | bf16 weights, fp8 KV (Blackwell lanes) | **Yes for the Triton/MLA pieces; the CuTe-DSL fast paths (K6, A2, E2 tier 0) are SM100** | Run without spec decode on SM90, or use Triton recoverssm |

---

## 3. What changes on H200 / SM90 — the constraint envelope

SM90 (Hopper) has FP8 (E4M3/E5M2) and BF16/FP16/TF32 tensor cores, TMA, `wgmma`, thread-block
clusters, distributed shared memory. It has **no** `tcgen05`, **no** FP4/FP6 tensor cores, and
**no** hardware MX block-scaling (UE8M0). Every Blackwell-only kernel above is Blackwell-only for
exactly that reason.

vLLM encodes the H200 posture verbatim in `vllm-project/vllm` → `recipes/models/moonshotai/Kimi-K3.yaml`
(`hardware.h200: verified`; `hardware_overrides.hopper`):

```
--attention-backend FLASHMLA            # not TOKENSPEED_MLA / TRTLLM_RAGGED
--moe-backend marlin                    # not cutlass mxfp4 / trtllm mxfp4 / deep_gemm_mega_moe
--max-model-len 32768                   # 1M on Blackwell, 32K on Hopper
--max-num-seqs 5
--max-num-batched-tokens 4096
--gpu-memory-utilization 0.97
--disable-custom-all-reduce
--disable-flashinfer-autotune
VLLM_USE_V2_MODEL_RUNNER=1, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(no --kv-cache-dtype fp8          → bf16 KV cache on H200)
(no --enable-prefix-caching on Hopper;  Blackwell sets it)
(no --enable-cumem-allocator / fastsafetensors on Hopper)
```

So on H200 the delta vs Blackwell is: **attention backend**, **MoE GEMM backend** (native FP4 →
Marlin W4A16), **KV dtype** (fp8 → bf16), **context cap** (1M → 32K), no AttnRes native kernel,
no latent-MoE tail fusion, no KDA FlashInfer, no low-M cute-dsl projections.

Direction of that delta matters for planning: **MLA is the one stack where SM90 is the first-class
target** — vLLM's dense FlashMLA refuses anything that is not Hopper. KDA is second-best (FlashKDA
is arch-portable; only the FlashInfer variants are Blackwell-gated). **MoE is the stack that
suffers**: K3 ships MXFP4 and SM90 has no FP4 tensor cores, so the routed-expert GEMM degrades to
Marlin W4A16 dequant-then-BF16-MMA. That single substitution, not attention, is where an
H200-vs-B200 throughput gap will come from.

Capacity note **[derived]**: routed-expert weights = 2.752T × 0.5 B = 1.38 TB; the recipe's
`vram_minimum_gb: 1680` implies ≥12 H200s by weight bytes alone, and one 8×H200 node (1128 GB)
cannot hold it. The recipe's own comment ("H100, 80 GB/GPU → 640 GB/node, can't hold the ~1.68 TB
MXFP4 checkpoint in fewer than 4 nodes") generalises: **plan 16×H200 (2 nodes, TP8·DP2)** as the
floor, matching `strategy_hardware.multi_node_tp_dp.h200: supported` with `strategy_min_gpus.multi_node_tp_dp: 16`.

---

## 4. Minimal SM90 kernel set for superinfer (what to build first)

Ranked by (a) no SM90-native implementation exists today, or (b) share of decode FLOPs.

1. **E3 Marlin-style MXFP4→BF16 grouped MoE GEMM** — the dominant decode cost and the only place
   where K3's shipped precision (MXFP4) has no SM90 native path. Port from
   `csrc/moe/marlin_moe_wna16` or write an SM90 `ldmatrix`+`wgmma` MXFP4-dequant grouped GEMM.
2. **A1 Triton Block AttnRes** — small in FLOPs, mandatory for correctness, currently
   Triton-only on SM90 (no native SM90 kernel upstream).
3. **K2 FlashKDA prefill / K4 fused KDA decode** — already SM90-clean; adopt rather than write
   (FlashKDA is CUTLASS+SM80-MMA portable; K4's gate explicitly admits SM90).
4. **M3/M4 FlashMLA NoPE dense 576-wide** — already `major in [9,10]`.
5. **K1 causal_conv1d W=4** and **E4 situ_and_mul** — trivial, but must not be forgotten: SiTU-GLU
   is *not* SwiGLU, and a copied SiLU kernel silently degrades quality.
6. **E2 latent MoE down/norm/up** on the portable all-reduce-overlap tier.

---

## 5. Verification ledger

**Fetched and confirmed to exist (HTTP 200 / tree entry):**

- `MoonshotAI/Kimi-K3`: `README.md`, `LICENSE`, `k3_tech_report.pdf`, `assets/kimi-logo.png` — tree confirmed **no modeling or kernel code**
- HF `moonshotai/Kimi-K3`: `config.json`, `configuration_kimi_k3.py`, `modeling_kimi_k3.py`, `modeling_kimi_linear.py`, `encoding_k3.py`, `kimi_k3_processor.py`, `kimi_k3_vision_processing.py`, `generation_config.json`
- `MoonshotAI/FlashKDA` (branch **`master`**, not `main`): `README.md`, `BENCHMARK_H20.md`, `BENCHMARK_GB200.md`, `setup.py`, `config.yaml`, `csrc/flash_kda.cpp`, `csrc/fwd.h`, `csrc/smxx/fwd_kernel1.cuh`, `csrc/smxx/fwd_kernel2.cuh`, `csrc/smxx/fwd_launch.cu`, `csrc/smxx/utils.cuh`, `flash_kda/__init__.py`, `docs/20260420-flashkda-v1-deep-dive.md`, `tests/torch_ref.py`
- `MoonshotAI/Attention-Residuals` (`master`): `README.md`, `Attention_Residuals.pdf`, `assets/overview.png`
- `MoonshotAI/MoonEP` (`master`): `README.md`, `moonep/{dispatch,combine,dispatch_epilogue,combine_prologue,prefetch,buffer,api,planning,grad_reduce}.py`, `csrc/nvl_shared_buffer.cuh`, `csrc/bindings.cu`
- `vllm-project/vllm`: `recipes/models/moonshotai/Kimi-K3.yaml`; `vllm/models/kimi_k3/{__init__.py,nvidia/*,amd/*,common/*}` incl. `nvidia/{kda,kda_metadata,mla,latent_moe_runner,low_latency_gemm,dspark_mla,mtp,model}.py`, `nvidia/ops/{attn_res,fused_mla_key_concat_kv_cache,recoverssm,latent_moe_tail,vision_fa4_warmup}.py`, `nvidia/ops/third_party/kda/*`, `nvidia/recoverssm/{kernels.py,cutedsl/*}`; `csrc/kimi_k3/{attn_res_kernel.cu,fused_kda_decode_kernel.cu}`, `csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu`, `csrc/activation_kernels.cu`, `csrc/moe/{grouped_topk_kernels.cu,marlin_moe_wna16/*}`, `csrc/quantization/marlin/{marlin.cu,marlin_mma.h}`, `vllm/v1/attention/backends/mla/flashmla.py`, `vllm/v1/attention/ops/flashmla.py`, `vllm/third_party/flash_linear_attention/ops/{kda.py,fused_norm_gate.py}`, `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py`, `vllm/model_executor/layers/quantization/{mxfp4.py,utils/marlin_utils_fp4.py}`, `vllm/model_executor/layers/mamba/ops/causal_conv1d.py`, `vllm/model_executor/models/{moonvit,kimi_k25_vit}.py`
- `fla-org/flash-linear-attention`: `fla/ops/kda/{__init__,chunk,chunk_bwd,chunk_fwd,chunk_intra,chunk_intra_token_parallel,fused_recurrent,gate,naive,wy_fast}.py`, `fla/modules/{causal_conv1d/ops.py,norm/fused_norm_gate.py}`
- `flashinfer-ai/flashinfer`: `flashinfer/{kda,kda_prefill,kda_decode,kda_train}.py`, `flashinfer/jit/{flash_kda,cake_kda}.py`, `csrc/kda/ptx/{fixed_h64.ptx,fixed_h96.ptx,shim.cc,README.md}`, `docs/api/kda.rst`
- `deepseek-ai/DeepGEMM`: `csrc/jit_kernels/impls/sm90_{fp8_gemm_1d1d,fp8_gemm_1d2d,bf16_gemm,mqa_logits,bmk_bnk_mn,tf32_hc_prenorm_gemm}.hpp`, `sm100_{fp8_fp4_gemm_1d1d,fp8_fp4_mega_moe,bf16_gemm,bf16_mega_moe,bf16_mega_gate,mqa_logits,sparse_mqa_logits,mega_mhc}.hpp`, `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh`
- `Dao-AILab/causal-conv1d`: `causal_conv1d/causal_conv1d_interface.py`, `csrc/causal_conv1d_fwd.cu`, `csrc/causal_conv1d_update.cu`

**Cited but NOT independently verified (do not treat as load-bearing):**

- `fla-org/flash-linear-attention#852` "[KDA] Support FLASHKDA backend" — PR metadata read via `gh pr view` (MERGED 2026-04-21, touches `fla/ops/kda/{chunk.py,backends/flashkda.py}`), but I did not read the diff.
- `causal_conv1d` compute-architecture floor: inferred from vLLM's usage and the kernels' SIMT style, **not** read from a stated arch gate.
- `Inferact/Kimi-K3-DSpark`, `RedHatAI/Kimi-K3-NVFP4`, `RedHatAI/Kimi-K3-FP8-BLOCK`, `Eco-Tech/Kimi-K3-w4a8` — named in the vLLM recipe; HF repos **not fetched**.
- `vllm/model_executor/layers/fused_moe/experts/marlin_moe.py` `is_supported_config` body (I read the arch gate in `csrc/moe/marlin_moe_wna16/ops.cu` instead; the Python-side dtype/shape gate was not traced line by line).
- `lightseek.org/tokenspeed` (TokenSpeed) and `docs.sglang.io` K3 cookbook — referenced in the K3 README as recommended engines; **not fetched**, no kernel paths cited.
- `cmake/external_projects/flashmla.cmake` pin (which FlashMLA commit vLLM vendors) — path exists, contents not read.
- No KTransformers support for Kimi-K3 was found in any source I checked; **absence of evidence only** — I did not exhaustively search.

**Naming traps to avoid in the superinfer doc:**

- FlashKDA / Attention-Residuals / MoonEP use **`master`** as default branch; vLLM and FLA use `main`.
- Repo is `MoonshotAI/FlashKDA` (capital F, capital KDA), package name at runtime is `flash_kda`.
- The K3 GitHub repo has **no `modeling/` or `kernels/` directory** despite what the task brief anticipated — anyone citing `MoonshotAI/Kimi-K3/modeling_*.py` is citing something that does not exist.
- `mla_use_nope: true` does **not** mean `qk_rope_head_dim` is absent: 64 rope-dims exist in the cache layout (hence 576, not 512) but carry no rotation for the target model.

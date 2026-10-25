# Model kernel facts for H200 (SM90) — verified 2026-10-24

Full inventories: `docs/research/research-kimi-k3.md` (23 kernel rows), `docs/research/research-glm53.md`
(53 kernel rows). This file carries only the load-bearing rows and the verdicts the plan must obey.

## Verdict per model on H200

| Model | Can H200 serve it | The one thing that decides it |
|---|---|---|
| DeepSeek-V4.1-Flash | Yes | Pin FlashMLA `ba89a34`; sparse prefill + decode are SM90. Fused norm-rope-attn kernel and all dense prefill are SM100-only. |
| GLM-5.3-Flash (321B/18B) | Yes, 1 node of 8 | KDA has native SM90 (`9.0a`) FlashKDA; sparse MLA has a FlashInfer SM90 backend; FP8 MoE has an SM90 grouped-GEMM. |
| Kimi-K3 (2.8T/104B) | Yes but expensive | 1.68 TB MXFP4 weights do not fit 8xH200 (1128 GB). Plan 16xH200 / 2 nodes. MoE FP4 has no SM90 tensor-core path, so it falls back to Marlin W4A16 dequant. |

## Load-bearing rows

### DeepSeek-V4.1-Flash

- FlashMLA sparse decode: SM90 + SM100, MQA, V3.2/V4/V4.1 — at pin `ba89a34`.
- FlashMLA sparse prefill: SM90 + SM100, same models.
- FlashMLA fused Norm/RoPE/Attn/RoPE/Cast: SM100 only — H200 loses it, needs the unfused chain.
- FlashMLA at DeepInfer's own pin `2e5429f` (2026-09-30): Hopper removed, KV format changed. Do not use it for H200.
- DeepGEMM: SM90 and SM100. SM90 wants FP32 scales, TMA-aligned + transposed. No FP4 on SM90.
- DeepEP: Hopper or newer. Pinned `f6aa38fe`.

### GLM-5.3-Flash

- 45 layers = 34 KDA (linear attention) + 11 DeepSeek sparse attention. MLA is NoPE
  (`mla_use_nope: true`, `qk_rope_head_dim: 0`) — no attention-RoPE kernel exists.
- 288 experts, top-8, 1 shared, moe_inter 2048, hidden 4096; router `noaux_tc` + sigmoid in fp32;
  fp8 e4m3 128x128 block; indexer top-k 2048 with kpool 4; mHC `hc_mult 4` with 20 Sinkhorn iters.
- KDA prefill: `vllm-project/FlashKDA`, build flag `9.0a` = native SM90, bf16, head_dim 128.
- KDA fallback: Triton `chunk_kda_with_fused_gate`; decode `fused_recurrent_kda` with CUDA
  `csrc/kimi_k3/fused_kda_decode_kernel.cu`, guard `__CUDA_ARCH__ >= 900`.
- Sparse MLA on SM90: FlashInfer `BatchMLAPagedAttentionWrapper`, `page_size=1` so the top-k index IS
  the page table.
- MoE on SM90: default is not the flagship path. `fused_moe/oracle/fp8.py` prefers `triton_cutlass_moe`
  at TP and FlashInfer CUTLASS at EP>1. Native grouped GEMM exists:
  `csrc/quantization/w8a8/cutlass/moe/grouped_mm_c3x_sm90.cu`, tile 64x256x128.
- KT-Kernel does not validate SM90: its tutorial lists SM89 and SM120 only.
- Cost driver at 1M ctx is the indexer top-k, not attention.
- `zai-org/GLM-5` ships zero kernels — do not plan around it.

### Kimi-K3

- 93 layers: 69 KDA + 24 gated MLA + 1 dense; MLA cache head_size 576 (NoPE, rope dims stored
  unrotated), 27 KiB/token bf16.
- MXFP4 (E2M1, group 32, E8M0) applies only to the 896 routed experts; attention, shared experts,
  layer-0 MLP, lm_head stay BF16.
- 896 experts / 16 selected / 2 shared, latent MoE 7168→3584→experts→3584→7168, SiTU-GLU (not SwiGLU).
- KDA kernels: `MoonshotAI/FlashKDA` (default branch `master`, package `flash_kda`), SM90-native,
  SM80-only MMA path, zero `tcgen05`.
- AttnRes: `MoonshotAI/Attention-Residuals`; native `kimi_k3_attn_res` is SM100-only, so SM90 needs
  the Triton path. block_size 12 → 8 blocks, 186 depth-softmax reductions per token.
- vLLM recipe `vllm/recipes/models/moonshotai/Kimi-K3.yaml` marks `hardware.h200: verified` with:
  FlashMLA attention, marlin MoE, 32K ctx, max-num-seqs 5, batched tokens 4096, no fp8 KV, no prefix
  caching.
- Six kernels superinfer must own on SM90, in order: Marlin-style MXFP4 grouped MoE → Triton AttnRes
  → adopt FlashKDA → FlashMLA → `causal_conv1d` W=4 plus `situ_and_mul` → portable latent-MoE tier.

## What this means for the group split

- Two families are portable to H200 with upstream kernels (V4.1-Flash, GLM-5.3-Flash) and one needs a
  dequant MoE plus two nodes (Kimi-K3). That is three different kernel postures behind one API, so
  the kernel profile must be data, not code: one entry per model carrying attention backend, MoE
  backend, KV dtype, max context, and the SM90 caveats.
- Anything Blackwell-only must be reachable only through a named fallback, or the H200 profile fails
  at load time instead of compile time.

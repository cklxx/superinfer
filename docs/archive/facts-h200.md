# H200 (SM90) facts — verified by direct fetch, 2026-10-24

Target GPU: H200, SM90 Hopper, 141 GB. DeepInfer's README claims SM100 only.
This file records what actually holds on SM90 so the plan can be written against facts.

## 1. FlashMLA — the one kernel that breaks on H200

- DeepInfer pins FlashMLA at `2e5429f` (2026-09-30 release). That release **removed Hopper support**
  and changed the FP8/FP4 KV cache format. On SM90 it cannot serve DeepSeek-V4.1-Flash.
- The previous attention release `ba89a34` (2026-09-10, DeepSeek-V4.1 attention kernels) states this
  support matrix — quoted verbatim:

  | Kernel | Arch | Attention | Models |
  |---|---|---|---|
  | Sparse Decoding | SM90 & SM100 | MQA | DeepSeek V3.2 / V4 / V4.1 |
  | Sparse Prefill | SM90 & SM100 | MQA | DeepSeek V3.2 / V4 / V4.1 |
  | Dense Decoding | SM90 | MQA | DeepSeek V3 / V3.1 |
  | Dense Prefill | SM100 | MHA | DeepSeek V3 / V3.1 / V3.2 |
  | Fused Norm RoPE Attn RoPE Cast | SM100 | MQA | DeepSeek V4 / V4.1 |

- Consequence for H200: pin `ba89a34` and take the sparse prefill + sparse decode path (both are
  SM90). Lose the fused QK-norm/RoPE/attention kernel (SM100 only) and every dense prefill kernel.
  The fused path must have an unfused equivalent on SM90, or the H200 profile is prefill-limited.
- Verification command used: `gh api repos/deepseek-ai/FlashMLA/contents/README.md?ref=ba89a34…`,
  `gh api repos/deepseek-ai/FlashMLA/commits/2e5429f…`.

## 2. DeepGEMM

- Supports SM90 and SM100 (README: "NVIDIA SM90 or SM100 architecture GPU", 2025-07-20 note).
- SM90 differences: scaling factors must be FP32 and TMA-aligned + transposed; SM100 needs packed
  UE8M0 scales (4 per int32). No FP4 path on SM90.
- Consequence: FP8 GEMM works on H200; a FP4 weight format does not. Any V4.1-Flash FP4 plan has to
  dequantize to FP8/BF16 on H200 and the plan must price that in tokens/s, not hand-wave it.

## 3. DeepEP

- README: "NVIDIA Hopper or newer GPUs". Pinned at `f6aa38fe` (2026-10-21). No SM90 problem.

## 4. DeepSelect / TileKernels / TileLang ops

- DeepSelect README carries no architecture statement — must be checked by building it on the target.
- `deepinfer/model_executor/layers/tilelang_ops/` holds TileLang kernels (tilelang==0.1.15), with
  `asc` and `cuda` subdirectories. TileLang targets SM90 and SM100, so this layer is not the blocker.

## 5. This machine cannot test any of it

- desktop (cachyos, `ssh desktop`): RTX 4070 Ti SUPER, 16 GB, SM89. x86_64, 16 cores, 32 GB RAM,
  45 GB free on /home.
- H200 work therefore splits: build and import-level tests here, real kernel tests on rented H200
  (vast.ai) once the framework stands. Do not gate round 1 on hardware.

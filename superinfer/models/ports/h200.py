"""SM90 choices from docs/kernels.md; declarations, not a successful build/probe claim.

BF16 KV is the documented safe default (D-15 is still open). Kimi routed experts keep their
MXFP4 storage and use the Marlin W4A16 dequant-to-BF16 MMA path (D-18); no native FP4 claim.
Availability is supplied by the worker's actual build/probe, never inferred from import success.
"""

from __future__ import annotations

from dataclasses import dataclass

from superinfer.models.registry import ModelFamily


@dataclass(frozen=True, slots=True)
class KernelChoice:
    probe_key: str
    implementation: str
    fallback: str | None = None

    def select(self, available: set[str]) -> str:
        for implementation in (self.implementation, self.fallback):
            if implementation is not None and implementation in available:
                return implementation
        raise RuntimeError(f"No built SM90 implementation for {self.probe_key}; "
                           f"need {self.implementation}" + (f" or {self.fallback}" if self.fallback else ""))


@dataclass(frozen=True, slots=True)
class H200Profile:
    family: ModelFamily
    kv_dtype: str
    max_context: int
    min_gpus: int
    prefix_reuse: bool
    kernels: tuple[KernelChoice, ...]

    def select(self, available: set[str]) -> dict[str, str]:
        return {choice.probe_key: choice.select(available) for choice in self.kernels}


def profile_for(family: ModelFamily, *, expert_parallel: bool = False) -> H200Profile:
    if family == ModelFamily.GLM_5_3:
        moe = (KernelChoice("moe.flashinfer_cutlass_fp8", "flashinfer_cutlass_moe", "triton_cutlass_moe")
               if expert_parallel else KernelChoice("moe.triton_cutlass_fp8", "triton_cutlass_moe", "triton_fused_moe"))
        return H200Profile(family, "bfloat16", 1048576, 8, False, (
            KernelChoice("flash_kda.prefill", "flashkda_prefill", "chunk_kda_with_fused_gate"),
            KernelChoice("kda.decode", "fused_kda_decode", "fused_recurrent_kda"),
            KernelChoice("causal_conv1d", "causal_conv1d"),
            KernelChoice("fla.fused_rms_norm_gated", "fused_rms_norm_gated"),
            KernelChoice("kda.state_checkpoint", "kda_checkpoint"),
            KernelChoice("flashinfer.mla_sparse_sm90", "flashinfer_mla_sparse_sm90"),
            KernelChoice("deep_gemm.fp8_paged_mqa_logits", "fp8_paged_mqa_logits", "triton_sparse_indexer"),
            KernelChoice("indexer.topk", "indexer_topk", "flashinfer_topk"),
            KernelChoice("glm5.kpool_compress", "kpool_compress"),
            moe,
            KernelChoice("moe.grouped_topk_sigmoid", "grouped_topk_sigmoid", "fused_topk_bias_router"),
            KernelChoice("moe.ep_dispatch", "deepep_dispatch_combine", None if expert_parallel else "tp_no_dp_ep"),
            KernelChoice("fp8.scaled_mm_blockwise", "scaled_mm_blockwise_sm90_fp8", "deepgemm_fp8_gemm_nt"),
            KernelChoice("fp8.per_token_group_quant", "per_token_group_quant"),
            KernelChoice("mhc.tilelang", "mhc_tilelang", "mhc_triton"),
        ))
    if family == ModelFamily.KIMI_K3:
        return H200Profile(family, "bfloat16", 32768, 16, False, (
            KernelChoice("moe.marlin_mxfp4", "marlin_mxfp4_w4a16"),
            # The native AttnRes and latent-MoE tail-fusion paths are SM100-only.
            KernelChoice("kimi_k3.attn_res", "attn_res_triton"),
            KernelChoice("flash_kda.prefill_k3", "flash_kda_prefill", "fla_chunk_kda"),
            KernelChoice("kda.decode_k3", "fused_kda_decode", "fla_fused_recurrent_kda"),
            KernelChoice("flash_mla.dense_nope_576", "flashmla_dense_nope_576"),
            KernelChoice("kimi_k3.mla_kv_insert", "fused_kimi_k3_mla_kv_insert"),
            KernelChoice("causal_conv1d_k3", "causal_conv1d", "fla_causal_conv1d"),
            KernelChoice("act.situ_and_mul", "situ_and_mul"),
            KernelChoice("kimi_k3.latent_moe", "latent_moe_allreduce_overlap"),
            KernelChoice("moe.grouped_topk_sigmoid_k3", "grouped_topk_sigmoid"),
            KernelChoice("moe.ep_dispatch_k3", "moonep_dispatch_combine", "deepep_dispatch_combine"),
            KernelChoice("fla.fused_rms_norm_gated_k3", "fused_rms_norm_gated"),
            KernelChoice("kimi_k3.low_latency_proj", "kimi_k3_projections_sm90", "torch_mm"),
        ))
    raise ValueError(f"No group-E H200 profile for {family}")

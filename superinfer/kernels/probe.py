"""Runtime probe for the kernel matrix in docs/kernels.md.

`python -m superinfer.kernels.probe` imports each kernel package, checks the device's compute
capability against the kernel's supported architectures, and prints one JSON line per matrix row.
With no GPU it still runs and reports every row as `no_device`.
"""

from __future__ import annotations

import enum
import importlib
import json
from dataclasses import asdict, dataclass


class ProbeStatus(enum.StrEnum):
    OK = "ok"  # imported and the device arch is supported
    UNSUPPORTED_ARCH = "unsupported_arch"  # imported, but no kernel for this compute capability
    NOT_BUILT = "not_built"  # package missing (submodule not checked out / not compiled)
    NO_DEVICE = "no_device"


@dataclass(frozen=True, slots=True)
class KernelProbe:
    model_family: str
    kernel: str  # row key in docs/kernels.md, e.g. "flash_mla.flash_mla_sparse_fwd"
    status: ProbeStatus
    device_capability: tuple[int, int] | None
    detail: str


@dataclass(frozen=True, slots=True)
class _Kernel:
    family: str
    key: str
    module: str
    symbol: str
    architectures: tuple[int, ...] = (90,)


# This inventory is independent of the Markdown table so parity tests detect drift.
# Architectures are conservative source-backed allowlists, not device test results.
_KERNELS = (
    _Kernel("deepseek_v4_1", "flash_mla.flash_mla_sparse_fwd", "flash_mla", "flash_mla_sparse_fwd"),
    _Kernel("deepseek_v4_1", "flash_mla.flash_mla_with_kvcache", "flash_mla", "flash_mla_with_kvcache"),
    _Kernel("deepseek_v4_1", "flash_mla.fused_norm_rope_attn_rope_cast", "flash_mla", "fused_norm_rope_attn_rope_cast", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.fp8_fp4_gemm_nt", "deep_gemm", "fp8_fp4_gemm_nt", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous", "deep_gemm", "m_grouped_fp8_fp4_gemm_nt_contiguous", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.fp8_fp4_mega_moe", "deep_gemm", "fp8_fp4_mega_moe", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.bf16_mega_moe", "deep_gemm", "bf16_mega_moe", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.bf16_mega_gate", "deep_gemm", "bf16_mega_gate", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.mega_mhc", "deep_gemm", "mega_mhc", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.fp8_fp4_sparse_mqa_logits", "deep_gemm", "fp8_fp4_sparse_mqa_logits", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.fp8_fp4_paged_mqa_logits", "deep_gemm", "fp8_fp4_paged_mqa_logits", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.fp8_fp4_paged_sparse_mqa_logits", "deep_gemm", "fp8_fp4_paged_sparse_mqa_logits", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.fp8_fp4_mqa_logits", "deep_gemm", "fp8_fp4_mqa_logits", (100,)),
    _Kernel("deepseek_v4_1", "deep_gemm.bf16_gemm_nt", "deep_gemm", "bf16_gemm_nt"),
    _Kernel("deepseek_v4_1", "deep_gemm.m_grouped_bf16_gemm_nt_contiguous", "deep_gemm", "m_grouped_bf16_gemm_nt_contiguous", ()),
    _Kernel("deepseek_v4_1", "deep_gemm.fp8_einsum", "deep_gemm", "fp8_einsum", ()),
    _Kernel("deepseek_v4_1", "deep_gemm.cublaslt_gemm_nt", "deep_gemm", "cublaslt_gemm_nt"),
    _Kernel("deepseek_v4_1", "deep_ep.EPBuffer", "deep_ep", "EPBuffer"),
    _Kernel("deepseek_v4_1", "deep_select.topk", "deep_select", "topk", ()),
    _Kernel("deepseek_v4_1", "tile_kernels.quant", "tile_kernels.quant", "", ()),
    _Kernel("deepseek_v4_1", "tile_kernels.mhc", "tile_kernels.mhc", "", ()),
    _Kernel("deepseek_v4_1", "tile_kernels.engram", "tile_kernels.engram", "", ()),
    # Never import deepinfer outside its owning adapter. This aggregate stays unverified.
    _Kernel("deepseek_v4_1", "deepinfer.tilelang_ops", "tilelang", "jit", ()),
    _Kernel("glm_5_3", "flash_kda.prefill", "torch", "ops._flashkda_C.fwd"),
    _Kernel("glm_5_3", "kda.decode", "torch", "ops._C.fused_kda_decode"),
    _Kernel("glm_5_3", "causal_conv1d", "vllm.model_executor.layers.mamba.ops.causal_conv1d", "causal_conv1d_fn"),
    _Kernel("glm_5_3", "fla.fused_rms_norm_gated", "vllm.third_party.flash_linear_attention.ops.kda", "fused_rms_norm_gated"),
    _Kernel("glm_5_3", "kda.state_checkpoint", "vllm.model_executor.layers.mamba.kda_checkpoint", ""),
    _Kernel("glm_5_3", "flashinfer.mla_sparse_sm90", "flashinfer", "BatchMLAPagedAttentionWrapper"),
    _Kernel("glm_5_3", "deep_gemm.fp8_paged_mqa_logits", "deep_gemm", "fp8_paged_mqa_logits"),
    _Kernel("glm_5_3", "indexer.topk", "vllm.model_executor.layers.indexer_topk", "get_indexer_topk"),
    _Kernel("glm_5_3", "glm5.kpool_compress", "vllm.models.glm5next.nvidia.ops.kpool_compress", "kpool_compress_and_write_cache"),
    _Kernel("glm_5_3", "moe.triton_cutlass_fp8", "vllm.model_executor.layers.fused_moe.experts.triton_cutlass_moe", ""),
    _Kernel("glm_5_3", "moe.flashinfer_cutlass_fp8", "vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe", ""),
    _Kernel("glm_5_3", "moe.grouped_topk_sigmoid", "torch", "ops._C.grouped_topk"),
    _Kernel("glm_5_3", "moe.ep_dispatch", "deep_ep", "Buffer"),
    _Kernel("glm_5_3", "fp8.scaled_mm_blockwise", "torch", "ops._C.cutlass_scaled_mm"),
    _Kernel("glm_5_3", "fp8.per_token_group_quant", "torch", "ops._C.per_token_group_fp8_quant"),
    _Kernel("glm_5_3", "mhc.tilelang", "vllm.model_executor.kernels.mhc.tilelang_kernels", "mhc_pre_tilelang", ()),
    _Kernel("glm_5_3", "glm5.fused_eh_norm", "vllm.models.glm5next.nvidia.ops.fused_eh_norm", "_fused_eh_norm_kernel"),
    _Kernel("glm_5_3", "sampler.topk_topp", "vllm", "_custom_ops"),
    _Kernel("kimi_k3", "moe.marlin_mxfp4", "torch", "ops._moe_C.marlin_gemm_moe"),
    _Kernel("kimi_k3", "kimi_k3.attn_res", "vllm.models.kimi_k3.nvidia.ops.attn_res", "_attn_res_kernel"),
    _Kernel("kimi_k3", "flash_kda.prefill_k3", "flash_kda", ""),
    _Kernel("kimi_k3", "kda.decode_k3", "torch", "ops._C.fused_kda_decode"),
    _Kernel("kimi_k3", "flash_mla.dense_nope_576", "vllm.v1.attention.ops.flashmla", "flash_mla_with_kvcache"),
    _Kernel("kimi_k3", "kimi_k3.mla_kv_insert", "vllm.models.kimi_k3.nvidia.ops.fused_mla_key_concat_kv_cache", ""),
    _Kernel("kimi_k3", "causal_conv1d_k3", "causal_conv1d", "causal_conv1d_fn"),
    _Kernel("kimi_k3", "act.situ_and_mul", "torch", "ops._C.situ_and_mul"),
    _Kernel("kimi_k3", "kimi_k3.latent_moe", "vllm.models.kimi_k3.nvidia.latent_moe_runner", ""),
    _Kernel("kimi_k3", "moe.grouped_topk_sigmoid_k3", "torch", "ops._C.grouped_topk"),
    _Kernel("kimi_k3", "moe.ep_dispatch_k3", "moonep", ""),
    _Kernel("kimi_k3", "fla.fused_rms_norm_gated_k3", "fla.modules.norm.fused_norm_gate", "FusedRMSNormGated"),
    _Kernel("kimi_k3", "kimi_k3.low_latency_proj", "vllm.models.kimi_k3.nvidia.low_latency_gemm", "KIMI_K3_PROJECTIONS_SM90"),
    _Kernel("kimi_k3", "moonvit.attention", "vllm.model_executor.models.moonvit", ""),
    _Kernel("mpk", "mirage.persistent_kernel", "mirage", "", ()),
)


def _device_capability() -> tuple[tuple[int, int] | None, str]:
    try:
        torch = importlib.import_module("torch")
        if not torch.cuda.is_available():
            return None, "CUDA device unavailable"
        return tuple(torch.cuda.get_device_capability()), ""
    except Exception as exc:
        return None, f"CUDA device unavailable: {type(exc).__name__}: {exc}"


def probe() -> list[KernelProbe]:
    capability, detail = _device_capability()
    rows = []
    for kernel in _KERNELS:
        if capability is None:
            status, reason = ProbeStatus.NO_DEVICE, detail
        else:
            try:
                symbol = importlib.import_module(kernel.module)
                for part in kernel.symbol.split(".") if kernel.symbol else ():
                    symbol = getattr(symbol, part)
            except Exception as exc:
                status = ProbeStatus.NOT_BUILT
                reason = f"{kernel.module}:{kernel.symbol}: {type(exc).__name__}: {exc}"
            else:
                arch = capability[0] * 10 + capability[1]
                if arch in kernel.architectures:
                    status = ProbeStatus.OK
                    reason = "entry point imported; source allows this architecture; execution/layout not tested"
                else:
                    status = ProbeStatus.UNSUPPORTED_ARCH
                    reason = (
                        f"SM{arch} not in source-backed allowlist {kernel.architectures}"
                        if kernel.architectures else "architecture support unverified; see docs/kernels.md"
                    )
        rows.append(KernelProbe(kernel.family, kernel.key, status, capability, reason))
    return rows


def main() -> None:
    for row in probe():
        print(json.dumps(asdict(row)))


if __name__ == "__main__":
    main()

"""Fused small kernels of the decode step, each filling one `deepseek_v4_1` role on SM90.

- `norm_quant.rmsnorm_fp8_quant`: residual add + RMSNorm + FP8 per-token-group quant (`norm_quant`);
- `rope_cast.norm_rope_cast`: per-head q-norm + RoPE, or inverse RoPE + FP8 cast (`norm_rope_cast`);
- `topk.topk_remap`: indexer top-k + block-table remap to physical KV slots (`index_topk`).

`reference` holds the torch chains they are tested against. No module here needs torch or Triton to
import: the kernel symbols exist only when Triton imports, which is what the `triton_fused_small`
build capability (`deepinfer.platform._BUILD_CAPABILITIES`) checks on this package.
"""

from superinfer.kernels.fused import norm_quant, rope_cast, topk

if hasattr(norm_quant, "rmsnorm_fp8_quant"):
    rmsnorm_fp8_quant = norm_quant.rmsnorm_fp8_quant
    norm_rope_cast = rope_cast.norm_rope_cast
    topk_remap = topk.topk_remap

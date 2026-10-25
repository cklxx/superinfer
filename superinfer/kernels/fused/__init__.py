"""Fused small kernels of the decode step (docs/reports/opt-fuse.md).

Registered as `deepseek_v4_1` roles on SM90:

- `rope_cast.norm_rope_cast`: inverse RoPE + FP8 per-token cast of the attention output (`rope_cast`),
  vLLM's `fused_inv_rope_fp8_quant` (superinfer/kernels/upstream/vllm); the in-tree
  `rope_cast.norm_rope_cast_triton` it replaced stays as the bench reference, with the per-head q-norm
  the bench measures against TileLang's Q-side kernel;
- `topk.topk_remap`: indexer top-k + block-table remap to physical KV slots (`index_topk`).

Not registered: `norm_quant.rmsnorm_fp8_quant` (residual + RMSNorm + FP8 cast). DeepInfer's TileLang
`norm` already does that in one launch, and the Triton kernel measured within ±0.4 µs of it, so it
saves no launch; bench/small keeps it as the measured evidence and as the H200 re-check.

`reference` holds the torch chains they are tested against. No module here needs torch or Triton to
import: the kernel symbols exist only when Triton imports, which is what the `triton_fused_small`
build capability (`deepinfer.platform._BUILD_CAPABILITIES`) checks on this package.
"""

from superinfer.kernels.fused import rope_cast, topk

# each symbol is exported whenever its module defined it (Triton imported there)
if hasattr(rope_cast, "norm_rope_cast"):
    norm_rope_cast = rope_cast.norm_rope_cast
if hasattr(topk, "topk_remap"):
    topk_remap = topk.topk_remap

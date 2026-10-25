"""Indexer kernels for the parts DeepGEMM does not cover on SM90.

One module per kernel, both with the signature of `deepinfer...index_attn.torch_candidate_mqa_logits`:
- `triton_mqa.triton_candidate_mqa_logits`: the `candidate_index` role (prefill candidates) on SM90;
- `paged_decode.triton_paged_mqa_logits`: the `decode_index` role (paged decode, any page size,
  dense or candidates) on SM90; one entry point over the vLLM and SGLang kernels copied under
  `superinfer/kernels/upstream/` (no in-tree kernel).
`reference` holds the shared fp32 torch reference both are tested against, the float64 numpy
reference of the paged decode branch, and a loader for the engine's own torch fallback. No module needs torch or Triton to import: the kernel symbols exist
only when Triton imports, and the `triton_indexer` build capability
(`deepinfer.platform._BUILD_CAPABILITIES`) requires both of them to be exported here.
"""
from . import paged_decode, triton_mqa
from .reference import engine_candidate_mqa_logits, numpy_paged_mqa_logits, reference_candidate_mqa_logits
__all__ = ["engine_candidate_mqa_logits", "numpy_paged_mqa_logits", "reference_candidate_mqa_logits"]
if triton_mqa.triton is not None:
    from .paged_decode import triton_paged_mqa_logits
    from .triton_mqa import triton_candidate_mqa_logits
    __all__ += ["triton_candidate_mqa_logits", "triton_paged_mqa_logits"]
"""Indexer kernels for parts DeepGEMM does not cover on SM90.
One module per kernel, all with the signature of `deepinfer...index_attn.torch_candidate_mqa_logits`:
- `triton_mqa.triton_candidate_mqa_logits`: the `candidate_index` role (prefill candidates) on SM90,
  vLLM's Triton MQA-logits kernel adapted in `superinfer/kernels/upstream/vllm/`;
- `handwritten_mqa.handwritten_candidate_mqa_logits`: the earlier in-tree kernel, a test and
  microbench reference only;
- `dense_gather.deepgemm_dense_candidate_mqa_logits`: the dense-then-gather route vLLM and SGLang
  take on SM90 (DeepGEMM `sm90_fp8_mqa_logits` plus a gather), the second `candidate_index` candidate;
  dense or candidates) on SM90.
`candidate_mqa_logits(..., impl=)` is the one entry point over the `candidate_index` candidates
(`CANDIDATE_INDEX_IMPLS`) that the microbench times. `reference` holds the fp32 torch and float64
numpy references the kernels are tested against, and a loader for the
engine's own torch fallback. No module needs torch or Triton to import: the kernel symbols exist
from . import dense_gather, handwritten_mqa, paged_decode, triton_mqa
from .reference import engine_candidate_mqa_logits, numpy_candidate_mqa_logits, reference_candidate_mqa_logits
__all__ = [
    "CANDIDATE_INDEX_IMPLS",
    "candidate_mqa_logits",
    "engine_candidate_mqa_logits",
    "numpy_candidate_mqa_logits",
    "reference_candidate_mqa_logits",
]
# `candidate_index` candidates by name; "triton" is the shipped kernel (kernels.toml resolves the
# role to `triton_candidate_mqa_logits` on SM90), "dense_gather" needs deep_gemm on SM90.
CANDIDATE_INDEX_IMPLS = {
    "triton": "superinfer.kernels.indexer.triton_mqa:triton_candidate_mqa_logits",
    "dense_gather": "superinfer.kernels.indexer.dense_gather:deepgemm_dense_candidate_mqa_logits",
    "handwritten": "superinfer.kernels.indexer.handwritten_mqa:handwritten_candidate_mqa_logits",
    "torch": "superinfer.kernels.indexer.reference:engine_candidate_mqa_logits()",
}
def candidate_mqa_logits(q, kv, weights, blocks, block_size, starts, ends, *, impl: str = "triton", **kwargs):
    """`torch_candidate_mqa_logits`' call and output through the named `CANDIDATE_INDEX_IMPLS` entry."""
    import importlib
    module, _, attr = CANDIDATE_INDEX_IMPLS[impl].partition(":")
    fn = getattr(importlib.import_module(module), attr.removesuffix("()"))
    fn = fn() if attr.endswith("()") else fn
    return fn(q, kv, weights, blocks, block_size, starts, ends, **kwargs)

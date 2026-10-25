"""Indexer kernels for parts DeepGEMM does not cover on SM90.

One module per kernel, all with the signature of `deepinfer...index_attn.torch_candidate_mqa_logits`:

- `triton_mqa.triton_candidate_mqa_logits`: the `candidate_index` role (prefill candidates) on SM90,
  vLLM's Triton MQA-logits kernel adapted in `superinfer/kernels/upstream/vllm/`;
- `handwritten_mqa.handwritten_candidate_mqa_logits`: the earlier in-tree kernel, a test and
  microbench reference only;
- `paged_decode.triton_paged_mqa_logits`: the `decode_index` role (paged decode, any page size,
  dense or candidates) on SM90.

`reference` holds the shared fp32 torch reference both are tested against, and a loader for the
engine's own torch fallback. No module needs torch or Triton to import: the kernel symbols exist
only when Triton imports, and the `triton_indexer` build capability
(`deepinfer.platform._BUILD_CAPABILITIES`) requires both of them to be exported here.
"""

from . import handwritten_mqa, paged_decode, triton_mqa
from .reference import engine_candidate_mqa_logits, numpy_candidate_mqa_logits, reference_candidate_mqa_logits

__all__ = ["engine_candidate_mqa_logits", "numpy_candidate_mqa_logits", "reference_candidate_mqa_logits"]

if triton_mqa.triton is not None:
    from .paged_decode import triton_paged_mqa_logits
    from .triton_mqa import triton_candidate_mqa_logits

    __all__ += ["triton_candidate_mqa_logits", "triton_paged_mqa_logits"]

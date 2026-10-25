"""`triton_candidate_mqa_logits`: the `candidate_index` role on SM90, runnable on SM89.

The engine imports the kernel from this path (deepinfer/model_executor/models/v4_modules/
index_attn.py:399); the implementation is vLLM's Triton FP8 MQA-logits kernel adapted to compact
candidate columns, in superinfer/kernels/upstream/vllm/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py.
`handwritten_mqa` keeps the earlier in-tree kernel as a test and microbench reference only.

Imports without torch or Triton; `triton_candidate_mqa_logits` is defined only when Triton imports.
"""

from superinfer.kernels.upstream.vllm.vllm.v1.attention.ops.rocm_aiter_mla_sparse import STRIDE_ALIGN, triton

if triton is not None:
    from superinfer.kernels.upstream.vllm.vllm.v1.attention.ops.rocm_aiter_mla_sparse import triton_candidate_mqa_logits

__all__ = ["STRIDE_ALIGN", "triton", "triton_candidate_mqa_logits"] if triton is not None else ["STRIDE_ALIGN", "triton"]

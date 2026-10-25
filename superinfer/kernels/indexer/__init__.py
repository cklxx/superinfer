"""Indexer kernels written in-tree for parts DeepGEMM does not cover.

`triton_mqa.triton_candidate_mqa_logits` fills the `candidate_index` role on SM90 (and runs on
SM89) with the signature of `deepinfer...index_attn.torch_candidate_mqa_logits`; `reference`
holds the fp32 torch reference it is tested against. Neither module needs torch or Triton to
import: the kernel symbol exists only when both import, which is what the `triton_indexer`
build capability (`deepinfer.platform._BUILD_CAPABILITIES`) checks.
"""

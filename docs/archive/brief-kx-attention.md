# Brief — attention on the best SM90 implementation (worker KX-attention)

Target: the V4.1 role `attention` must resolve to `flashinfer_mla_sparse_sm90` on SM90, and the shipped code must be an adaptation of the best
public implementation, not a fresh kernel.

Candidates to evaluate, in this order:
- `flashinfer` `flashinfer/mla.py` -> `BatchMLAPagedAttentionWrapper`, `MLAPlanMetadata` (the exact symbols `deepinfer/platform.py:228` gates on).
- `deepseek-ai/FlashMLA` Hopper path (`csrc/flash_api.cpp`, `flashmla::fwd_kvcache`): the reference sparse MLA decode.
- vLLM `vllm/v1/attention/backends/mla/` for the paged wiring only; do not import vLLM.

Acceptance: resolver picks flashinfer_mla_sparse_sm90 with the capability present; wrapper raises a named error without the module

Rules that decide whether this counts as done:
1. You do NOT write a kernel from scratch. You find the best public implementation for SM90, copy it into
   superinfer/kernels/upstream/<name>/ keeping its relative layout, add one header line
   "Copied from <repo>@<commit> (<licence>) and adapted; see NOTICE", and wire it. Hand-written Triton is allowed only
   as a reference used by tests, never as the shipped path.
2. Name the source precisely in your report: repository, file, commit sha, licence. If two candidates exist, port both
   behind one entry point and let the microbench decide.
3. Ship a numpy reference and at most three black-box tests. A test that needs a device is marked and its command written
   in docs/kernel-matrix-v41.md.
4. Do not edit deepinfer/**. A table or capability change goes into docs/CHANGE-REQUESTS.md with file:line.
5. Everything you add must be measured: call the harness (see KX-microbench) or, if it does not exist yet, print the
   shape list you will measure so the harness can consume it.
6. Branch kx-<role>. Small commits naming the decision. Do not push, do not merge.

# Brief — candidate_index on triton_candidate_mqa_logits (worker KX-candidate_index)

Goal: the V4.1 role `candidate_index` must resolve to `triton_candidate_mqa_logits` on SM90 instead of its current fallback, and the kernel must be
ours, testable without a device.

Write the Triton kernel for candidate MQA logits over FP8 keys: input q [tokens, heads, dim], k_pages, page_table,
topk; output per-token candidate scores. One kernel, one launch, block sizes as constexpr; autotune off (deterministic).

Tolerance: topk overlap >= 0.95 against the numpy reference, scores max_abs_err <= 1e-2. Reference: numpy, in the same file, named `_reference_candidate_index`.

Capability: declare `triton_indexer` through the existing detection map contract in `deepinfer/platform.py` — but you do not edit
that file; write the exact three-line change (capability name, module, symbols) into docs/CHANGE-REQUESTS.md.

Common rules for every KX worker:
- You own ONLY: superinfer/kernels/<role>.py (new), tests/mpk/test_kx_<role>.py (new, black box, at most 3 tests).
- Do not edit deepinfer/**. If the kernel table must change, append an exact entry to docs/CHANGE-REQUESTS.md naming file:line.
- The kernel must import triton lazily inside the function, so importing the module works on a machine without triton.
- Ship a plain-numpy reference next to it and a test that compares the kernel to the reference on small shapes with a stated tolerance. The test skips (not fails) when triton is absent, reason "needs triton".
- Branch kx-<role>. Small commits, each naming what it decides. Do not push, do not merge.
- Report: the file you added, the tolerance, the test count, and whether the resolver picks your kernel once the capability is present.

# Brief — attention on flashinfer_mla_sparse_sm90 (worker KX-attention)

Goal: the V4.1 role `attention` must resolve to `flashinfer_mla_sparse_sm90` on SM90 instead of its current fallback, and the kernel must be
ours, testable without a device.

Wrap FlashInfer's sparse MLA decode: one entry `sparse_mla_decode(q, kv_pages, page_table, seq_lens, topk_indices, ...)` that
calls `flashinfer.mla.BatchMLAPagedAttentionWrapper` with the plan metadata the module exposes, and raises a named error
when the module is missing. Keep the wrapper thin: no reshaping beyond what FlashInfer documents.

Tolerance: max_abs_err <= 1e-2 against the numpy dense-torch-free reference over the same FP8 KV. Reference: numpy, in the same file, named `_reference_attention`.

Capability: declare `flashinfer_mla_sparse` through the existing detection map contract in `deepinfer/platform.py` — but you do not edit
that file; write the exact three-line change (capability name, module, symbols) into docs/CHANGE-REQUESTS.md.

Common rules for every KX worker:
- You own ONLY: superinfer/kernels/<role>.py (new), tests/mpk/test_kx_<role>.py (new, black box, at most 3 tests).
- Do not edit deepinfer/**. If the kernel table must change, append an exact entry to docs/CHANGE-REQUESTS.md naming file:line.
- The kernel must import triton lazily inside the function, so importing the module works on a machine without triton.
- Ship a plain-numpy reference next to it and a test that compares the kernel to the reference on small shapes with a stated tolerance. The test skips (not fails) when triton is absent, reason "needs triton".
- Branch kx-<role>. Small commits, each naming what it decides. Do not push, do not merge.
- Report: the file you added, the tolerance, the test count, and whether the resolver picks your kernel once the capability is present.

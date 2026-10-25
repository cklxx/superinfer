# Brief — decode_index on triton_paged_mqa_logits (worker KX-decode_index)

Goal: the V4.1 role `decode_index` must resolve to `triton_paged_mqa_logits` on SM90 instead of its current fallback, and the kernel must be
ours, testable without a device.

Write the Triton paged MQA logits kernel used in decode: paged KV, per-request page tables, FP8 with a per-token scale,
BF16 accumulation; one launch per decode step, output logits per candidate page.

Tolerance: score max_abs_err <= 1e-2, topk overlap >= 0.95. Reference: numpy, in the same file, named `_reference_decode_index`.

Capability: declare `triton_indexer` through the existing detection map contract in `deepinfer/platform.py` — but you do not edit
that file; write the exact three-line change (capability name, module, symbols) into docs/CHANGE-REQUESTS.md.

Common rules for every KX worker:
- You own ONLY: superinfer/kernels/<role>.py (new), tests/mpk/test_kx_<role>.py (new, black box, at most 3 tests).
- Do not edit deepinfer/**. If the kernel table must change, append an exact entry to docs/CHANGE-REQUESTS.md naming file:line.
- The kernel must import triton lazily inside the function, so importing the module works on a machine without triton.
- Ship a plain-numpy reference next to it and a test that compares the kernel to the reference on small shapes with a stated tolerance. The test skips (not fails) when triton is absent, reason "needs triton".
- Branch kx-<role>. Small commits, each naming what it decides. Do not push, do not merge.
- Report: the file you added, the tolerance, the test count, and whether the resolver picks your kernel once the capability is present.

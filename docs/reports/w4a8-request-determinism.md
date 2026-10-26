# W4A8 request state and greedy drift

The request path now clears the V4.1 KV/index buffers in place before **every**
launch, including the first, and invalidates the serving continuation cache at
each new prefill/free. No ordered reduction was added. The smoke protocol and
its strict full-output determinism verdict are unchanged.

**H200 acceptance is unmeasured.** The only local GPU is an RTX 4070 Ti SUPER,
SM89, 16 GB; the project interpreter has CPU-only PyTorch. No device was rented.
The supplied H200 console contains only the first 32 IDs of one output, not
both complete outputs or logits, so its drift size and first-divergence margin
cannot be recovered from that log.

## Request boundary findings

`WiredKernel.generate` already calls `init_request_func` on a reused kernel.
That runs `init_kernel`, resetting request IDs, steps, qo/kv indptr and the page
queue. It does **not** clear the separately allocated model buffers:
`swa_cache`, `kv_cache_c`, `kv_state`, `kv_c`, index `k`, and `k_scale`.

The index logits task scores a static context extent during prefill. Consequently
it can read index/cache rows that the current request has not yet written:
uninitialized cudaMalloc contents on launch 1, previous-request contents later.
The new attached buffers start at zero and are cleared before each request,
with their allocation addresses retained. On the default fixture at 2048/256,
these buffers total **2,831,872 bytes per request** (including the C2 state ring).
The existing static index extent is retained; this change does not establish
numerical parity of early-prefill attention with a dynamically masked reference.

Separately, `next_token(history)` caches a whole continuation. Previously a new
serving request with the same prompt could consume that continuation without
launching again. Prefill/free now invalidate that cache; decode within the live
request still consumes its own continuation. The smoke calls `generate`
directly, so continuation reuse alone does not explain its failure.

The wired MoE combine already sums its experts in a fixed loop rather than
using fp32 atomic adds. The smoke already selects the worker count for argmax
when it divides the vocabulary; the diagnostic shares that selection. A single
rank does not use the tensor-parallel argmax slot collective. None of these
observations rules out another device race without the H200 comparison.

## Three-way comparison and original logits

```sh
export TMPDIR=/data/tmp
.venv/bin/python -m superinfer.mpk.adapters.mirage.determinism \
  --fixture ~/.cache/superinfer/w4a8-fixture --output /data/tmp/w4a8-diff
```

This runs A/B on one runtime, destroys/rebuilds that runtime for A again, and
runs A in a separate process. It records all 256 IDs and the original bf16
logits as float32 `.npy` files. `comparison.json` reports the exact count of
different IDs, the first differing output position (zero-based, excluding the
prompt), and both requests' top-two logit margins at that position. It never
replays a divergent prefix to infer a margin. Missing/non-finite captures fail
the diagnostic. Identical outputs have a null position and null margin.

Logits capture is opt-in at compilation, copied from the argmax input without
changing the reduction. It is disabled in the normal smoke. Diagnostic timings
must not be used as the smoke's performance result. The smoke also reports
`drift_details` (count and first position) for its first eight mismatches, while
retaining its existing `deterministic`, `drift`, and failing verdict.

The device command here exits 2, `DETERMINISM: UNMEASURED ...`; no fixture or
kernel was launched. The full-fixture H200 three-way comparison, original
failure's drift size/margin, and device determinism after this fix remain open.

The completed CPU command was:

```sh
export TMPDIR=/data/tmp
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  -m superinfer.mpk.adapters.mirage.determinism --dry-run \
  --output /data/tmp/cx1-determinism-cpu
```

It retains the 2048/256 lengths but uses the tiny CPU synthetic. This exercises
the diagnostic, not the Mirage device fix. The saved report names the base HEAD
`60f0806517796010e511e0a38ce5c2c8dab3c99a`; it ran with these working-tree changes.
The compact evidence is [cpu-comparison.json](artifacts/w4a8-determinism/cpu-comparison.json).
Raw IDs and logits remain in `/data/tmp/cx1-determinism-cpu/`.

| Scope: tiny CPU synthetic, 2048/256 | Different IDs | First output position | Margin at divergence |
|---|---:|---|---|
| Same runtime, A vs B | 0/256 | none | n/a |
| Separate processes, A vs A | 0/256 | none | n/a |
| Rebuilt runtime, A vs A | 0/256 | none | n/a |

## Verification and cost

The CPU regression failed before the fix on stale-buffer reuse and now passes;
another verifies that a second identical serving request launches again.
The strict-smoke regression deliberately flips output position 200 in warmup 1
and requires a failing determinism verdict, preserving the original assertion
in `test_single_card.py` too.

The CPU suite (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m
pytest -q tests/mpk`) passed: **315 passed, 81 skipped**, all skips requiring
device access. Final focused request/wiring/smoke checks passed **66 tests,
2 device skips**. The native capture-binding compile test was also run explicitly
after it was added. Python lint (`E9,F,I,B`) on the new modules and
`git diff --check` passed.
The wrapper also completed `scripts/smoke-w4a8.sh --dry-run` with
`SMOKE-W4A8: DRY-RUN PASS`, `deterministic: true`, and an empty `drift_details`.

The direct CUDA task checks use the real local SM89 architecture and CUDA 12.8,
without CUDA-enabled PyTorch:

```sh
export TMPDIR=/data/tmp
SUPERINFER_RUN_GPU=1 CUDA_HOME=/data/cache/superinfer/cuda-12.8 \
  HOST_CXX=g++-14 MIRAGE_SRC=/home/ckl/projects/mirage-mpk \
  .venv/bin/python -m pytest -q -s tests/mpk/test_logits_capture_device.py
```

The existing index-logits, top-k, and gather task bodies execute on SM89:
poisoning a previous request's future cache changes gathered attention rows;
clearing the buffers restores fresh rows bit for bit. Argmax with capture off/on
compiles for **SM90a only** here; CUTLASS's named barrier rejects SM89, so those
executables are not run locally. The SM90 task test covers 1/128 partial tasks,
128/256-thread blocks, two sets of 256 IDs, and bitwise raw-logit capture when
executed on SM90. A further compile check covers the actual native emitter's
SM90 launcher plus the capture initialization binding.
The final combined SDK/device command passed **4 tests in 38.79 s**;
[device-checks.txt](artifacts/w4a8-determinism/device-checks.txt) records which
checks executed and which only compiled.

No reduction-order mode is needed for this request-boundary fix. **ITL cost in
percent per step is unmeasured.** Clearing occurs once per request, before the
existing measured launch, rather than per token. The instrumentation adds no
per-token instructions to a normal smoke build. The original H200 p50 of
8.804 ms is historical evidence, not a measurement of this change.

Tests ran in the existing worktree. Pre-existing TMA lifetime changes and their
untracked report/tests were preserved and excluded from this commit.

# KG-ATTN: FlashInfer sparse MLA decode under CUDA graphs

## 1. Planning and the replay hook

The pre-replay insertion point is `CudaGraphRunner.replay` at
`deepinfer/worker/cuda_graph_runner.py:150`, before `graph.replay()` at line 153.
It does **not** need an edit: the existing uncaptured model warmup in
`CudaGraphRunner.capture` at line 115 prepares each graph shape. An immutable
plan uses the graph query-row count and the full main-plus-extra index width
as upper bounds. Every captured invocation packs the live indices and clamps
the scheduled work bounds on device. No per-step host plan or replay hook is
needed, including when a row grows after having been empty.

FlashInfer is not installed here. The available RTX 4070 Ti SUPER is SM89,
so no real FA3 kernel execution or H200 graph replay can be verified here.

## 2. Implementation and limits

`attention_backend.py` now retains a graph wrapper per device, dtype, query
shape, combined index width, and scale. Its constructor uses
`use_cuda_graph=True` and persistent int32 CSR buffers. CPU planning metadata
is `qo_indptr=arange(B+1)`, `kv_indptr=arange(B+1)*K`, and `kv_len_arr=full(B,K)`;
it does not read live lengths. Uncaptured CUDA decode prepares this state once
and continues through the existing eager implementation. Captured decode uses
the prepared graph wrapper. Capability-absent decode stays on torch. A direct
capture without warmup also retains the torch fallback; the production runner
already warms every shape. No public symbols or signatures changed.

Inside capture, device operations dequantize the selected V4.1 FP8/UE8M0-32
records, compact valid indices into each fixed-width row, update persistent
lengths, clamp the scheduler's work ends, and call `run`. Masking covers negative
and out-of-range indices, holes, main/extra length truncation, and padding rows.
Empty rows return exactly zero output and `-inf` sink-free LSE. Empty batch or
zero-width direct decode needs no wrapper. Sink correction remains the eager
path's `sigmoid(lse-sink)` rescale.

**Private ABI dependency:** FlashInfer FA3 ignores live `kv_len_arr` during
execution. This implementation uses the recorded 18-field `MLAPlanInfo` and
`_planned_backend._int_workspace_buffer`, following the approach documented
in vLLM's sparse SM90 adapter. It checks the layout length, offset alignment,
buffer bounds, and active work count, and raises on incompatibility. The count
is read once outside capture; uninitialized unused schedule capacity is never
indexed. Every clamp starts from saved planned ends, so lengths can shrink and
grow without leaving stale bounds. For split work, `end=max(start,min(bound,live))`.

The following already-local sources were inspected read-only, without network
or installation:

- `/tmp/attn-fi-wheel/x/flashinfer/mla/_batch_mla/{_wrapper.py,_planning.py,_backends/_fa_common.py}`,
  the recorded FlashInfer 0.7.2.post1 wheel (`beabf50`).
- `/tmp/attn-src/flashinfer/include/flashinfer/attention/{scheduler.cuh,mla_hopper.cuh}`:
  `MLAPlanInfo` offsets, per-work row/start/end fields, and tail prefetch behavior.
- `/tmp/intent-vllm/vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py`:
  the saved-end/device-clamp approach referenced by `attn-sm90.md` (upstream
  issue `flashinfer#5559`). This change does not copy the vLLM backend.

FA3 may prefetch masked entries up to the planned width. Index tails therefore
contain safe page zero, and invalid dequantized pages are explicitly zeroed so
unwritten FP8 NaNs cannot contaminate masked PV operations. Graph wrappers
share one 128 MiB float scratch buffer per device; each shape retains its own
integer schedule and metadata. This follows the runner's serialized execution
contract; simultaneous replay on independent streams is not supported by these
shared buffers. Fixed full-width plans can schedule extra empty split work and
retain per-shape metadata: their performance and memory cost require H200
measurement. No speedup is claimed here.

## 3. Tests and commands

All commands ran from `/home/ckl/projects/superinfer-wt/KG-ATTN`.
The CUDA venv was used read-only. Its torch is `2.14.1+cu130`; device inspection
reported `NVIDIA GeForce RTX 4070 Ti SUPER`, capability `(8, 9)`, and
`FlashInfer installed: False`. New tests execute tensors on CPU and use a
signature-pinned FlashInfer double, including its private work schedule.
They do not simulate actual CUDA graph replay or FA3 partial-result merging.

| Command | Result / last line |
|---|---|
| `scripts/gate.sh` before edits | exit 0; `1161 passed, 224 skipped, 1 warning in 42.94s` |
| `.venv/bin/python -m pytest -q -p no:cacheprovider -rs tests/server/sm90/test_flashinfer_graph.py` | exit 0; `1 passed, 12 skipped, 1 warning in 0.06s`; skip reason: `CPU torch is needed for FlashInfer graph contract tests` |
| `PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -s -p no:cacheprovider -rs tests/server/sm90/test_flashinfer_graph.py` | exit 0; `13 passed, 1 warning in 1.14s` (final fresh process after mutation checks) |
| `.venv/bin/python scripts/check_test_uniqueness.py --worker KG-ATTN -v` | exit 0; `kernel test map: 72 option rows, 28 covered, 0 pending, 44 gap; 28 numerics test functions; 0 errors` |
| `scripts/gate.sh` after edits | exit 0; `1162 passed, 236 skipped, 1 warning in 40.50s` |
| `git diff --check` | exit 0; no output |

An additional AST scan of `tests/` found nine unique KG-ATTN test function
names with no collisions. The existing test-map checker only scans the kernel
test subtree; these SM90 contract tests require no map-row edit. The gate also
passes the public interface freeze; no lead declaration is needed.

The new stub pins the recorded constructor, `plan`, and `run` signatures and
rejects planning while the capture flag is set. Its execution reads planned
per-work row/page offsets and start/end bounds, **not** live `kv_len_arr`.
Each request has split work and unused allocation contains poisoned row IDs.
Tests cover buffer bounds and addresses, cache-key separation, all-empty
warmup, changed indices, empty/full/shrunk/grown lengths, masked NaN records,
extra caches, sink/no sink, value-dimension slicing, capability fallback,
missing-warmup planning refusal, and malformed private layouts.

Numerical comparisons use an independent float32 reference with scalar slot
selection and explicit UE8M0 group dequantization. The scaled max error is
`max(abs(actual-reference))/max(abs(reference))` over finite entries; empty
outputs and negative-infinity LSE are checked separately. The maximum observed
output error was **0.0029453551**, below **0.0078125** (two bf16 roundings: FA3
output then sink rescale). Maximum observed LSE error was **0**, below **2e-6**
(float32 score/reduction rounding). Each case prints its error and tolerance.

### Regression sensitivity

Two source-loader mutations were compiled only in memory; the production file
was never changed on disk. Both ran the replay test with and without sinks:

- Replace `torch.maximum(self._work_starts, torch.minimum(self._planned_ends, live_ends))`
  with `self._planned_ends`: **2 failed, 11 deselected**. Output errors were
  0.80424488 and 0.74463927 versus tolerance 0.0078125.
- Replace `torch.minimum(self._planned_ends, live_ends)` with
  `torch.minimum(self._work_ends, live_ends)`: **2 failed, 11 deselected**;
  stale bounds produced NaNs when lengths grew after an empty step.

The command for each mutation was the CUDA-venv Python with `PYTHONPATH=$PWD`
and this loader harness (set `old` and `new` to the replacements above):

```python
import importlib.machinery
from pathlib import Path
from unittest.mock import patch
import pytest

path = Path("deepinfer/model_executor/layers/attention_backend.py").resolve()
source = path.read_text()
assert old in source
source = source.replace(old, new, 1)
original = importlib.machinery.SourceFileLoader.get_code

def mutated(loader, fullname):
    if Path(loader.path).resolve() == path:
        return compile(source, str(path), "exec")
    return original(loader, fullname)

with patch.object(importlib.machinery.SourceFileLoader, "get_code", mutated):
    raise SystemExit(pytest.main([
        "-q", "--tb=short", "-p", "no:cacheprovider",
        "tests/server/sm90/test_flashinfer_graph.py", "-k", "replay_lengths",
    ]))
```

### Existing test defects outside this worker's paths

The unchanged `tests/server/sm90/test_flashinfer_attention.py` fails its raw
CUDA-venv invocation on this host:

```sh
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -p no:cacheprovider tests/server/sm90/test_flashinfer_attention.py
# 6 failed, 6 passed, 1 warning in 1.20s
```

Five failures occur before loading the adapter: its fixture instantiates
`PlatformGPU()` without hiding SM89, which the platform table does not support.
The sixth is `test_detection_needs_the_import_the_symbols_and_cuda_runtime`:
the installed Triton exposes `triton_fused_small`, which the old assertion
does not account for. Loading the original adapter from
`git show HEAD:deepinfer/model_executor/layers/attention_backend.py` through
the same in-memory loader harness and running this whole existing file gave
the **same six failures**, `6 failed, 6 passed, 1 warning in 1.27s`.
These are baseline fixture/expectation defects, not adapter regressions;
the file was not edited.

With only those environment assumptions isolated, all existing eager contracts
pass unchanged:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python - <<'PY'
import sys
import pytest
sys.modules['superinfer.kernels.fused'] = None
raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider',
                             'tests/server/sm90/test_flashinfer_attention.py']))
PY
# 12 passed, 1 warning in 1.48s
```

## 4. Required H200 validation

The implementation is validated against CPU doubles only. On H200 with the
recorded FlashInfer 0.7.2.post1 build, check all of the following:

1. Capability detection selects `flashinfer_mla_sparse_sm90`; the probe succeeds
   and FA3 JIT-builds bf16, `head_dim_ckv=512`, `head_dim_kpe=0`, page size 1.
   Confirm the actual 18-field schedule layout and active work-row mapping.
2. Run the real `CudaGraphRunner.capture`/`replay` path for its batch sizes,
   including all-empty padding during warmup. Count wrapper plans: all must
   occur before capture, with no additional plan calls during capture or
   replay. A trace must show FA3 attention in steady-state decode. Test both
   device-input and host-input runner modes.
3. Compare real captured outputs and sink-free LSE against float32 torch for
   64/128 heads, dimension 512, top-k 512 plus the configured SWA/extra width,
   per-group UE8M0 scales, main-only and extra caches, sinks on/off, and padded
   rows. Exercise holes, negative/out-of-range indices, lengths 0/1/full and
   lengths just below/at/above FA3 tile and split boundaries. Require zero
   output and `-inf` LSE for empty rows, no NaNs in live rows, and the stated
   output/LSE tolerances (report actual errors).
4. Replay after changing Q, KV records, indices, and main/extra lengths without
   changing buffer addresses. Include empty -> full -> short -> full and
   changed selections at the same length. Check actual FA3 split-result
   merging when work becomes empty; the CPU stub cannot prove this. Run memory
   checking for tail prefetches and masked unwritten records.
5. Alternate graph batch sizes, sequential layers sharing a shape, and eager
   calls between replays; verify no metadata/workspace contamination. Record
   peak memory for all retained plans and temporary dequantized pages.
6. Measure captured FA3 decode against captured torch decode, including the
   device packing/clamping/dequantization work, and measure served steady-state
   latency/throughput. Report timings and any regression; CPU contract tests
   establish no speed or memory benefit. Recheck eager prefill/decode parity
   and capability-absent torch behavior on that deployment.

The existing `test_flashinfer_h200.py` is useful for eager checks but does not
cover this new graph path. Passing it alone is insufficient for graph acceptance.

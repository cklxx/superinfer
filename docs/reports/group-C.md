# Group C — DeepInfer adapter

Worktree: `/home/ckl/projects/superinfer-wt/C`, based on `a96d390`. Python 3.12.13;
no torch, CUDA runtime, or H200 available. No native/vendor files, other groups'
implementations, or frozen signatures/dataclass fields were changed. No push or merge.

## Task status

| Task | Delivered | Remaining |
| --- | --- | --- |
| T-C1 | All finish mappings, unknown-reason errors, sampling/structured-output conversion, immutable delta/logprob conversion, native pointer cloning, tokenizer wrapper. CPU tests inject a sampling constructor rather than import DeepInfer. | Native sampling construction is an opt-in GPU test. |
| T-C2 | Every `Engine` method, spawn-per-local-DP-rank workers, private ZMQ IPC sockets, readiness/failure handling, policy dispatch, abort acknowledgements, iterator-close cancellation, coordinated flush/shutdown, load/health snapshots, process/session cleanup. Two fake processes execute the real worker loop/conversions and pass all six T-A1 checks. | None for CPU acceptance. |
| T-C3 | Native EngineArgs construction, environment/device setup before native imports, collective idle/step controls, multimodal forwarding, synchronous output conversion, lazy launcher/checkpoint/tokenizer wiring, unported-family rejection, opt-in conformance/greedy reference tests. | H200 model serving and eight-route integration are **unverified**. Existing A/E/D/F stubs in this base were not filled. |
| T-C4 | Explicit safe behavior: no retained prefixes, cached-token count zero, flush frees zero; enabling prefix reuse raises a diagnostic. | **Blocked by C-1:** no usable Python block-table/checkpoint retention bridge. PrefixIndex reuse is not wired or claimed. |
| T-C5 | Role validation, role subclasses with all named hooks and KVExport/KVImport conversions, explicit failure before real PD weight loading. Fake-role conformance is covered. | **Blocked by C-2:** the hooks cannot transfer live KV or bootstrap decode safely through the frozen backend/native APIs. Real PD is not implemented or claimed. |

Native `abort_request` removes sequences without emitting a terminal RequestOutput.
The worker therefore emits a synthetic ABORT DeltaBatch with a refreshed load
snapshot; frontend abort waits for that acknowledgement before returning. Each
output-producing native step otherwise sends one DeltaBatch. An idle rank still
calls the collective decision and steps while another rank has work.

`DPRankPolicy.choose(request, ranks)` uses the frozen signature. Tests use their
own policy double and never import a group D implementation. Queued prompt-token
counts are tracked until the first delta; KV token load is approximated from the
frozen block-usage snapshot. The launcher selects D's role-specific constructors
when integrated with main. It does not copy or modify D's implementation.

The shared T-A1 suite is absent from this base. `_contract_snapshot.py` is the
suite read from main `f4a7eb9a35bfd0fe8a89a84992e7d3ae303f32f1`, with formatting
only; tests prefer `tests.server.engine_contract.check_engine` when present.

## Owner decisions and configuration

D-17 is implemented inside the adapter. `DeepInferEngineConfig.force_unfused_attention=True`
(`--force-unfused-attention`) overrides the native attention selector with a descriptor before any
fused weight permutation, forcing the existing unfused branch. CP spawn entry
points repeat the override. A CPU construction test checks that the weight-layout
branch also observes false. Actual kernel execution still needs H200 validation.

D-18: `DeepInferEngineConfig.profile="/path/profile.json"` (`--profile /path/profile.json`)
reads an execution profile with `precision` and `force_unfused_attention` fields.
The explicit attention override defaults to `None`, preserving the profile choice;
the profile itself defaults to unfused attention. Example:

```json
{"precision": "checkpoint", "force_unfused_attention": true}
```

`checkpoint` preserves the checkpoint/native loader's precision; it makes no H200
compatibility promise. Other precision values, including `bf16_dequant`, fail with
a clear unbuilt-path error. The required H200 path is: decode FP4 weight payloads
with their declared scale/packing format into BF16 weights, write matching tensor
and quantization metadata, implement/select the corresponding loader and MoE
kernel path, and allocate a supported non-FP4 KV layout with matching cache-insert,
attention, and state-copy kernels. FP4 KV cannot be reinterpreted as BF16/FP8 bytes.
E/G must build and probe those paths, then compare logits/greedy outputs before
that precision profile can be enabled. This adapter does not perform that
conversion and does not claim FP4 weights or KV work on H200.

`DeepInferEngineConfig.prefix_cache=True` (`--prefix-cache`) raises C-1; the default
`False` retains no KV for reuse. `worker_start_timeout_s` (`--worker-start-timeout-s`)
defaults to 600 seconds. `draft_tokens` (`--draft-tokens`) defaults to 5 and is passed
to the substrate before worker construction. `log_settings` accepts one frozen
`LogSettings(level="info", format="text")` value; embedded callers may leave it
`None` to retain their logging sinks. These choices no longer read the environment.
Native zero-overhead
scheduling is explicitly disabled because this worker loop consumes synchronous
step outputs. IPC directories are unique per instance and removed on cleanup.

## Tests and acceptance

Before: 75 server tests, zero adapter tests. After: 150 server tests collected,
147 passed and 3 GPU tests skipped. Added: 72 CPU tests and 3 opt-in GPU tests.
Coverage includes conversions, first-delta usage, buffer copying, byte-split UTF-8,
launcher roles, device visibility, profile guards, CP override propagation,
collective control flags, concurrent streams/flushes, startup timeout/failure,
worker death, iterator cancellation, cache-flush cancellation and request-id reuse.

Executed exactly:

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/adapter && ! grep -rn 'NotImplementedError("group C")' superinfer/
```

Exit code: **0**. Real output tail:

```text
imported 33 modules
8 routes
147 passed, 3 skipped, 1 warning in 5.57s
72 passed, 3 skipped, 1 warning in 5.44s
```

The warning is Starlette's existing AnyIO BlockingPortal deprecation. The final
grep produced no matches. Production adapter/IPC Ruff checks and `git diff --check`
also passed. The venv was created from requirements-server.txt; a local venv .pth
points at this worktree so the mandated pytest executable can import the package.
No requirements file changed, and no torch was installed.

The adapter-specific GPU tests described in this historical acceptance section were
removed by the later black-box consolidation. Current tests use explicit engine
configuration; the report's earlier test counts are not the current suite.
Future H200 token-parity validation needs a local checkpoint and a token-id capture
from the same prompts/checkpoint using a greedy variant of examples/offline_inference.py.
The reference capture shape recorded here is:

```json
{"source":"examples/offline_inference.py","temperature":0,"model_path":"/absolute/checkpoint","max_new_tokens":128,"prompts":[{"input_ids":[1,2],"token_ids":[3,4]}]}
```

That capture must use examples/_prompts.py prompts and the same precision/kernel
profile. No capture was generated on this machine, and token parity is unverified.
The T-C4/T-C5 GPU acceptance checks are blocked rather than represented by passing
placeholder tests.

## Change requests and waiting on

C-1 (native prefix ownership), C-2 (PD device layout/first-token metadata and
process-safe loopback), and C-3 (A's import-guard traversal) are recorded in
`docs/CHANGE-REQUESTS.md`. No seam was changed without sign-off.

Waiting on D-3 (recurrent checkpoint cadence), D-6 (PD deployment details), D-12
(two-node Kimi layout), D-15 (KV dtype), and D-16 (chat-tokenizer decision), as
required by the brief. These deferred decisions did not block CPU acceptance.
Also waiting on C-1/C-2 owner-approved bridges and an H200 runtime/checkpoint for
T-C3–T-C5, plus E/G's built dequant/kernel path before claiming H200 support.

The skeleton defect caught during validation was A's module-level import guard:
it recursively scans function bodies and rejects the very lazy imports its
comment permits. Function-local import_module calls preserve lazy behavior and
pass the unchanged guard; C-3 requests the test correction from A.

## Files changed

Line counts below are additions/deletions relative to a96d390, not total sizes.

| File | + / - |
| --- | ---: |
| superinfer/engine/deepinfer_adapter.py | 772 / 35 |
| superinfer/engine/ipc.py | 51 / 0 |
| superinfer/server/launch.py (`_build_deepinfer` only) | 54 / 1 |
| tests/server/adapter/__init__.py | 1 / 0 |
| tests/server/adapter/_contract_snapshot.py | 98 / 0 |
| tests/server/adapter/fakes.py | 114 / 0 |
| tests/server/adapter/test_conversions.py | 126 / 0 |
| tests/server/adapter/test_engine_fake_worker.py | 251 / 0 |
| tests/server/adapter/test_runtime.py | 314 / 0 |
| tests/server/adapter/test_deepseek_unified.py | 92 / 0 |
| docs/CHANGE-REQUESTS.md | 7 / 0 |
| docs/reports/group-C.md | 147 / 0 |

Commits: `23b79b6` (implementation and core CPU tests), followed by the report and
additional runtime/GPU-entry-point tests commit containing this document.

# Group D implementation report

Worktree: `/home/ckl/projects/superinfer-wt/D`, branch `group-D`, base `a96d390`.
All implementation and test changes are in D-owned paths. The only shared-code edit
is the body of `superinfer/server/launch.py::_build_router`. The main checkout was
read only and its `git status --porcelain` remained empty. No push or merge.

## 1. Tasks done, by ID

- **T-D1:** Implemented all four policies. Round robin orders rank IDs consistently;
  prefill minimizes queued prompt tokens; decode uses prompt length plus decode
  budget, balancing concurrency then descending KV for short requests and ascending
  KV then concurrency for long requests. Instance selection minimizes running plus
  waiting requests, then KV utilization, with URL ties. Empty pools are rejected.
- **T-D2:** Implemented deterministic 64-bit full-block hash chains, both state-kind
  hit policies, margin 134, checkpoint fallback, reference-counted lookup leases,
  shared-prefix bookkeeping, leaf LRU, eviction and clear. Pinned entries survive
  eviction/clear. Insert is atomic, rejects conflicting physical mappings, and
  raises BufferError on capacity exhaustion: callers explicitly evict and release
  returned allocations first. Insert never silently frees device allocations.
- **T-D3:** Implemented pool validation, native async HTTP/SSE client, unified
  routing, load selection, background health/load polling, model/role validation,
  duplicate rejection, length guard, abort, early-close cleanup, shutdown and flush
  fan-out. `_build_router` discovers backend model metadata; stub backends use the
  byte tokenizer without a model download. Other backends use B's tokenizer loader.
- **T-D4:** Implemented separate prefill/decode selection and delegation to F's
  frozen `run_pd` seam, including both-backend abort and cleanup. Tests verify
  successful delegation and failure cleanup with a controlled orchestration seam.

Implementation is present for all four tasks, and the requested CPU acceptance
passes. Native generation over real HTTP and real PD orchestration remain dependent
on A/F implementations; those completion criteria are not claimed as verified.

## 2. Tests added, before and after

Before: **75** tests in `tests/server`, **0** in D's three directories.
After: **154** total, including **79** added D tests:

- Balance: 15, including decode-policy table cases and stable tie handling.
- Cache: 25, including cross-process hash stability, both StateKinds, checkpoint
  one block early, tail margin 134, overlapping pins, shared branches, leaf LRU,
  explicit capacity handling, invalid insertion atomicity and clear/free results.
- Router: 39 (16 HTTP client, 18 engine, 5 real-process tests). Coverage includes
  fragmented SSE, sampling/images/grammar/PD serialization, error propagation,
  cancellation of stalled streams, lifecycle cleanup, healthy-pool recovery,
  incompatible models/roles, PD delegation and late cache metadata rejection.

Real-process tests start two actual `python -m superinfer.server --engine stub`
instances plus one `--engine router`, on dynamically allocated loopback ports.
They verify `/health`, `/server_info`, `/v1/models` for unified and PD pools; kill
one unified backend and verify continued health; stop all unified backends or one
PD role and verify 503. Every child is terminated and waited for during cleanup.
A's native-route tests are absent in this worktree and its native handlers remain
501; no replacement implementation or end-to-end generation claim was made.

Environment: local Python 3.12 venv from `requirements-server.txt`. A venv-local
`.pth` points to this worktree so the exact direct `pytest` executable can import
the unpackaged source tree. No dependency pins, packaging files or GPU code changed.

## 3. Acceptance command, exit code and output tail

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/balance tests/server/cache tests/server/router && ! grep -rn 'NotImplementedError("group D")' superinfer/
```

**Exit code: 0.** Gate imports 33 modules, lists all 8 routes and passes the full
server suite. The targeted suite then passes, and the final grep has no matches.

```text
154 passed, 1 warning in 7.57s
...
79 passed, 1 warning in 6.67s
```

The warning is Starlette's existing deprecated AnyIO BlockingPortal alias.
`git diff --check` also passes. Other groups' NotImplementedError bodies are intact.

## 4. Files changed, with line counts

Counts are final file lengths; launch.py changes only `_build_router`.

| File | Lines |
| --- | ---: |
| superinfer/balance/policy.py | 86 |
| superinfer/cache/prefix_index.py | 160 |
| superinfer/router/client.py | 129 |
| superinfer/router/engine.py | 241 |
| superinfer/server/launch.py | 92 |
| tests/server/balance/test_policy.py | 59 |
| tests/server/cache/test_prefix_index.py | 141 |
| tests/server/router/test_client.py | 183 |
| tests/server/router/test_engine.py | 257 |
| tests/server/router/test_processes.py | 151 |
| docs/CHANGE-REQUESTS.md | 1 |
| docs/reports/group-D.md | 133 |

Implementation commits: `2c3cda8` (T-D1), `aeb5b5f` (T-D2), `10181d1`
(T-D3/T-D4; see branch history if amended). The report is committed separately.

## 5. CHANGE-REQUESTS.md entries

**D-CR1:** Native SSE exposes usage only at completion, whereas Engine requires
cache metadata on the first delta. Proposed first-chunk usage needs A/D/B/F sign-off.
No frozen signature, dataclass, route or OpenAPI file changed. Zero-cache streaming
works; early cache metadata is supported if supplied; terminal-only nonzero cache
usage raises a clear error instead of silently reporting an inaccurate cache hit.

## 6. Waiting on

- **A:** Native `/generate`, abort and flush handlers and native-route tests are
  still stubs/absent in this checkout. Real subprocess verification uses the three
  existing info routes, as the worker instruction allows. Native forwarding is
  separately tested through controlled HTTP transport and engine backends.
- **F:** Actual `run_pd` is still `NotImplementedError("group F")`. D's PD routing
  wiring is tested without filling that stub; full PD generation awaits F.
- **B/C:** Non-stub tokenizer loading and actual engine KV retention remain theirs.
  D-11 is respected: the index owns metadata and does not claim device reuse.
- **D-CR1:** Nonzero terminal-only cache usage cannot satisfy both frozen streaming
  contracts. Accurate cached streaming awaits an approved metadata contract fix.
- **D-3:** Real recurrent checkpoint cadence remains deferred; tests explicitly
  supply checkpoints, without assuming an H200 cadence.
- **D-6, D-12, D-15, D-16:** Deferred to the H200 round; none blocks these CPU
  implementations. No RDMA, multi-node model or GPU support is claimed.

## 7. Skeleton defect caught by D's tests

`GenerateChunk.usage` is documented as terminal-only, but
`TokenDelta.cached_tokens` must occur on the first delta. The regression test
`test_terminal_only_cache_usage_is_explicitly_rejected` demonstrates that a real
nonzero cache hit is unrepresentable during incremental forwarding under both
frozen rules. The fix within owned code prevents silent accounting corruption:
the client accepts known early metadata and rejects cache usage first supplied
late. D-CR1 records the required upstream contract resolution; no seam was changed.

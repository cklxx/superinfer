# Group F report — D-1 CPU loopback scope

## 1. Tasks done

- **T-F1:** implemented every `LoopbackTransfer` method and `make_kv_transfer`.
  Registered host blocks and optional state slots move to remapped destination
  slots. Pull is deferred, can precede publish, and polls progress from PENDING
  to DONE. Invalid layouts/IDs fail before copying; incompatible requests and
  lost/cancelled peers fail without writing. Release clears local bookkeeping
  and cancels pending work. Endpoints use a process-local weak registry.
- **T-F2:** implemented `mint_room` and `run_pd` against the frozen client seam.
  Active rooms cannot collide; requests retain their original IDs, images,
  arrival times and sampling settings except for the prefill budget of one.
  Prefill drains concurrently with decode. Only decode deltas reach the caller.
  Setup failures, early backend failures, errors after streaming starts, early
  close and task cancellation abort both sides and close/join outstanding reads.
  Two distinct role-emulating `StubEngine` instances transfer prompt/state/first
  token bytes through loopback and match unified output, including stop tokens,
  log probabilities and concurrent requests.
- **PD role integration:** documented C's register/publish/pull/poll/release hook
  lifecycle in `superinfer/disagg/README.md`; the test role implementation uses
  that lifecycle without importing DeepInfer or changing C's subclass.
- **T-F3:** applied the current D-1 decision: loopback is the only implementation;
  Mooncake, NIXL and unknown kinds raise `ValueError`. The original RDMA/device
  backend milestone is deferred, not represented as completed or GPU-tested.
- **T-F4:** the current round's CPU equivalence and failure-cleanup proof is
  covered by T-F2. Real DeepSeek, router-over-HTTP and two-node GPU equivalence
  remain deferred. C's and D's stubs were not implemented or edited.

Implementation commits: `5ec8fd5` (T-F1), `e056b2e` (T-F2 and integration guide).
All changes are local to `group-F`; nothing was pushed or merged. A read-only
status check of the main checkout returned no changes.

## 2. Tests added and counts

| Suite | Before | After | Added |
| --- | ---: | ---: | ---: |
| `scripts/gate.sh` / `tests/server` | 75 | 136 | 61 |
| `tests/server/disagg` | 0 | 61 | 61 |
| `test_loopback.py` | 0 | 35 | 35 |
| `test_orchestrate.py` | 0 | 26 | 26 |

Loopback tests cover remapping, optional payloads, delayed publication, pending
release on either side, metadata/layout mismatches, bounds, duplicate IDs,
single-consumer rooms, missing/destroyed peers, overlapping arenas, endpoint
uniqueness and the factory's D-1 rejection behavior. Orchestration tests cover
output equality, room collision retries/isolation, setup/stream failures,
simultaneous completions, both sides hanging during cancellation, early close,
late prefill/decode failures and cleanup errors preserving the original failure.

## 3. Acceptance command and actual result

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/disagg && ! grep -rn 'NotImplementedError("group F")' superinfer/
```

**Actual exit code: 0.** Gate imported 33 modules and listed the frozen eight
routes. Output tail (progress bars and repeated warning body omitted):

```text
136 passed, 1 warning in 0.95s
61 passed, 1 warning in 0.08s
```

The final grep returned no matches. The warning is Starlette TestClient's
pre-existing AnyIO `BlockingPortal` deprecation. No GPU tests or real-model
checks were run, and no GPU dependencies were installed.

Environment: created the missing Python 3.12 `.venv` from the unchanged
`requirements-server.txt`. Added an ignored venv-local `superinfer-worktree.pth`
pointing to this worktree so the exact `.venv/bin/pytest` executable can import
the uninstalled source tree. No project build, editable install or shared pytest
configuration change was needed.

## 4. Files changed, with line counts

Counts are relative to the starting commit `a96d390`; additions include new files.

| File | Added | Removed | Final lines |
| --- | ---: | ---: | ---: |
| `superinfer/disagg/transfer.py` | 152 | 11 | 246 |
| `superinfer/disagg/orchestrate.py` | 92 | 3 | 115 |
| `superinfer/disagg/README.md` | 61 | 0 | 61 |
| `tests/server/disagg/test_loopback.py` | 201 | 0 | 201 |
| `tests/server/disagg/test_orchestrate.py` | 281 | 0 | 281 |
| `tests/server/disagg/stub_roles.py` | 89 | 0 | 89 |
| `docs/CHANGE-REQUESTS.md` | 1 | 0 | 1 |
| `docs/reports/group-F.md` | 131 | 0 | 131 |

No files in `engine/`, `router/`, `server/`, `deepinfer/`, vendor, build/config
manifests or the main checkout were edited. Public signatures, dataclass fields,
enum variants and HTTP routes are unchanged. F's ten tagged stubs are gone;
other groups' tagged stubs remain.

## 5. Change requests

One entry in `docs/CHANGE-REQUESTS.md`: `KVLayout` lacks independent state pointers
and per-pool strides, and the backend protocol cannot return `KVExport` metadata.
Heterogeneous/device pools need an agreed layout and metadata channel with C/F
sign-off before a future seam change. This round leaves the seam intact: one
packed host arena contains all blocks followed by state slots, and the role
adapter writes continuation metadata into opaque transferred bytes. Multiple
pointers are rejected explicitly. The example role transports the first token
and prompt length in the state slot and reads them only after DONE.

## 6. Waiting on

Nothing blocks the delivered D-1 CPU acceptance. Loopback endpoints are valid
only inside one process; this is not an inter-process or network transport.

- **D-1:** the current owner decision excludes RDMA; original T-F3 is deferred.
- **D-6:** multi-node request intake and C's real PD hooks plus D's router/HTTP client
  are required for the original T-F4 multi-node milestone, along with H200 access.
- **D-3, D-12, D-15, D-16:** remain owner-deferred as required by the common brief.
  Recurrent checkpoint cadence, Kimi multi-node launch, device KV precision and
  DeepSeek encoding do not block the host-buffer/stub proof and were not guessed.

## 7. Skeleton defect and regression caught

The skeleton's layout described device KV-pool addresses but supplied neither a
state-pool address nor pool strides, despite T-F1 requiring host block and state
transfer. It also supplied no way to read the first-token metadata on decode.
The owned-path fix documents and implements the packed host representation above;
host tests transfer both regions and the role test recovers the first token from
state bytes. Unsupported native multi-pool layouts fail clearly instead of
guessing offsets. The future generalization is recorded in the change request.

The new cancellation test also caught an implementation regression: after a
prefill room was released, decode's first poll initially reported PENDING before
checking the source's failure. Poll now observes that failure immediately. This
was fixed in F's implementation before the successful acceptance run.

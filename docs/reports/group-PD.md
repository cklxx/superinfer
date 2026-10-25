# PD hardening report

Implemented PD brief items 1–5 on branch `pd`, implementation commit `2146716`.
T-F1 (loopback transfer) and T-F2 (orchestration) are hardened. T-F3/T-F4 remain deferred
under D-1: no Mooncake, NIXL, cross-process KV transport, or two-node deployment is claimed.

## Behavior and configuration

* **PD-1, lifecycle:** `ServerArgs.pd_room_timeout_s` (`--pd-room-timeout-s`) defaults to 30 seconds in both the
  router and loopback. The router deadline covers discovery, publication wait, streaming,
  and prefill completion. `ServerArgs.pd_lease_s` (`--pd-lease-s`) defaults to the room timeout; loopback
  leases are fixed, without renewal. `ServerArgs.pd_cleanup_timeout_s` (`--pd-cleanup-timeout-s`) defaults to 1 second.
  The launcher passes these values to the transfer and router constructors; direct callers
  use `room_timeout_s`, `lease_s` and `cleanup_timeout_s` keyword arguments.
  Values must be positive and finite. Abort and stream closure run concurrently so a hung
  abort does not prevent local stream/slot release.
* **PD-2, crash reclamation:** endpoints and rooms record their owner PID. Every registry
  operation checks liveness; a missing owner marks both linked room records FAILED before
  any copy. A live PID owned by another uid is treated as alive. This is local PID liveness,
  not a distributed failure detector or protection against PID reuse.
* **PD-3, capability honesty:** `/server_info` returns `disagg: false` and `disagg_reason`.
  DeepInfer's reason is exactly its existing native startup refusal:
  `DeepInfer PD requires the native KV layout and first-token metadata bridge (C-2)`.
  `_make_native_engine()` and its non-UNIFIED rejection are unchanged. Other engines report
  that only same-process host loopback exists. The route table and frozen response model
  fields are unchanged; the capability is an additive JSON response extension.
* **PD-4, failure tests:** all three requested fault scenarios are covered below.
* **PD-5, fingerprint:** PD-CR1 was recorded before implementation. `KVLayout` and `KVExport`
  now carry `fingerprint`, encoded as `v<format>:<model-id>:<kv-dtype>:<block-bytes>`.
  Registration checks the format and byte stride. Empty defaults let native scaffolding
  construct descriptors, but cannot register/publish transferable data. Descriptor, source
  layout, and destination layout must agree before any payload read or write. There are no
  changes to KVImport, TransferState, transfer method signatures, or EngineInfo.

## Room state machine

RELEASED is an internal tombstone, preserving the frozen PENDING/DONE/FAILED enum.
Source and consumer observe release through a coded KeyError after completed consumption;
an interrupted peer observes FAILED with `PD_ROOM_RELEASED` in room diagnostics/logs.

| Current state | Trigger | Local observation | Linked peer observation |
| --- | --- | --- | --- |
| Absent | publish or pull, including pull before publish | PENDING | PENDING source reservation on pull |
| PENDING | first valid consumer poll | PENDING, no payload copy | PENDING |
| PENDING | compatible published descriptor, successful copy | DONE | DONE |
| PENDING | model/dtype/format fingerprint or metadata mismatch | FAILED, coded diagnostic | FAILED, same code |
| PENDING | copy interrupted after any block | FAILED, `PD_COPY_INTERRUPTED` | FAILED, same code; never DONE |
| PENDING | deadline or lease expires | FAILED, deadline/lease code | FAILED, same code |
| PENDING or DONE | owner PID disappears | FAILED, `PD_OWNER_DEAD` | FAILED, same code |
| PENDING | either side releases | RELEASED locally, coded KeyError | FAILED, `PD_ROOM_RELEASED` |
| DONE | either side releases | RELEASED locally, coded KeyError | coded release KeyError; completed bytes remain valid |
| DONE, not released | lease expires | FAILED, `PD_LEASE_EXPIRED` | FAILED, same code |
| FAILED | release | RELEASED, original failure retained | FAILED, original failure retained |
| Terminal record/tombstone | diagnostic retention expires, next registry operation | Absent; bookkeeping reclaimed | linked terminal record retained until its own sweep |

Release is idempotent. It frees bookkeeping, not the caller-owned host allocation. Failed
records retain diagnostics for one lease after failure. Other terminal records/tombstones
have a finite retirement time fixed at creation. Sweeps run on register/publish/pull/poll/release;
there is no background scavenger. A resumed router generator also checks its original deadline.

## Error codes and producing tests

The frozen `poll()` returns FAILED without a reason field. Transfer failures store a private
room code and emit a bounded warning on the failure transition. Immediate validation failures
include the code in the exception message. Router failures use RuntimeError-compatible
`PDError` with `.code`. PD-CR2 records the deferred typed error/status/capability extensions.

| Code | Producing test in `tests/server/disagg/` |
| --- | --- |
| `PD_INVALID_LIMIT` | `test_loopback.py::test_invalid_limit_has_code` |
| `PD_FINGERPRINT_REQUIRED` | `test_loopback.py::test_unidentified_layout_refused` (empty) |
| `PD_FINGERPRINT_INVALID` | `test_loopback.py::test_unidentified_layout_refused` (syntax/stride) |
| `PD_FINGERPRINT_MISMATCH` | `test_loopback.py::test_metadata_skew_refused_before_any_bytes_move`; `test_export_fingerprint_must_match_registered_source` |
| `PD_METADATA_MISMATCH` | `test_loopback.py::test_incompatible_pull_fails_before_any_write` |
| `PD_ROOM_IN_USE` | `test_loopback.py::test_registration_duplicate_rooms_and_single_consumer` (duplicate publish/pull) |
| `PD_ROOM_CLAIMED` | `test_loopback.py::test_registration_duplicate_rooms_and_single_consumer` (third consumer) |
| `PD_PEER_UNAVAILABLE` | `test_loopback.py::test_missing_and_destroyed_peers_fail_without_retaining_backends` |
| `PD_OWNER_DEAD` | `test_failures.py::test_dead_owner_pid_fails_inherited_registry_rooms` (both roles) |
| `PD_ROOM_DEADLINE` | `test_loopback.py::test_unpublished_room_expires_and_reclaims_both_sides`; `test_failures.py::test_room_deadline_bounds_stalls` |
| `PD_LEASE_EXPIRED` | `test_loopback.py::test_unpublished_room_expires_and_reclaims_both_sides`; `test_completed_but_unreleased_room_lease_expires` |
| `PD_ROOM_RELEASED` | `test_loopback.py::test_release_has_tombstone_and_peer_observes_failure`; `test_completed_release_is_observed_by_both_sides` |
| `PD_COPY_INTERRUPTED` | `test_loopback.py::test_partial_copy_never_reports_done` |
| `PD_PREFILL_FAILED` | `test_orchestrate.py::test_failure_before_decode_aborts_both_even_when_other_side_hangs` (prefill) |
| `PD_DECODE_FAILED` | `test_failures.py::test_real_decode_process_death_mid_stream_reclaims_request` |
| `PD_DECODE_INCOMPLETE` | `test_orchestrate.py::test_failure_before_decode_aborts_both_even_when_other_side_hangs` (empty decode) |
| `PD_PEER_FAILED` | `test_orchestrate.py::test_setup_failure_aborts_both_and_releases_room` |
| `PD_CLEANUP_TIMEOUT` | `test_failures.py::test_cleanup_deadline_does_not_leak_router_room`; `test_hung_abort_does_not_prevent_stream_release` |

## Three requested fault scenarios

1. **Partial transfer:** inject OSError on the second memmove after actually copying one
   block. Assert the first block changed, the second block and continuation state did not,
   both rooms remain FAILED on repeated polls, and `PD_COPY_INTERRUPTED` survives release.
   Torn destination bytes are rejected, not rolled back. Skeleton defect covered: the old
   unguarded copy loop could leave both rooms PENDING after a partial write.
2. **Decode process death mid-stream:** launch a real Uvicorn subprocess, receive one
   nonterminal delta through InstanceClient, SIGKILL and reap it, then assert
   `PD_DECODE_FAILED`, prefill abort, closed/released prefill stream/room, all 32 slots
   returned, and router reservation reclamation. This tests real HTTP control-stream death;
   it does not pretend that loopback transfers KV to that subprocess. Separately, real
   fork/reap tests retain an inherited registry snapshot and assert both source and consumer
   become FAILED/`PD_OWNER_DEAD` when the actual owner disappears, for each role. No PID
   liveness function or process-death exception is mocked.
3. **Prefill/decode skew:** parameterize model id, KV dtype, and format version, both with
   publication before pull and publication after pull. Assert both rooms FAILED with
   `PD_FINGERPRINT_MISMATCH`, zero calls to payload read/write functions, and unchanged
   destination bytes. Separate tests refuse an empty or source-inconsistent export fingerprint.

## Acceptance

PD baseline before edits: **61 passed**, 1 warning, in 0.12s. Final PD suite: **99 passed**
(38 additional cases). Python 3.12.13 environment created locally from requirements-server.txt.
The inherited PYTHON override pointed at the main checkout's environment; the final gate
explicitly selected this worktree's `.venv/bin/python`:

```sh
PYTHON=.venv/bin/python scripts/gate.sh && .venv/bin/pytest -q tests/server/disagg && ! grep -rn 'NotImplementedError("group F")' superinfer/
```

**Exit 0.** Output tail:

```text
imported 41 modules
8 routes
600 passed, 3 skipped, 1 warning in 22.24s
99 passed, 1 warning in 0.98s
```

The group-F stub grep had no matches. The warning is Starlette's deprecated BlockingPortal
alias; three existing GPU-only tests were skipped. CPU host buffers, process liveness, and
HTTP failures are verified; GPU KV layout/correctness and two-node transport are unverified.

## Files changed

Implementation commit line counts (`+added / -removed`), followed by this report:

| File | Lines |
| --- | --- |
| `docs/CHANGE-REQUESTS.md` | +13 / -0 |
| `docs/api.md` | +8 / -2 |
| `docs/internal-api.md` | +16 / -2 |
| `superinfer/disagg/_lifecycle.py` | +22 / -0 |
| `superinfer/disagg/orchestrate.py` | +59 / -23 |
| `superinfer/disagg/transfer.py` | +179 / -38 |
| `superinfer/server/app.py` | +9 / -2 |
| `tests/server/disagg/process_peer.py` | +85 / -0 |
| `tests/server/disagg/stub_roles.py` | +4 / -2 |
| `tests/server/disagg/test_failures.py` | +203 / -0 |
| `tests/server/disagg/test_loopback.py` | +192 / -13 |
| `tests/server/disagg/test_orchestrate.py` | +7 / -2 |
| `docs/reports/group-PD.md` | +160 / -0 |

## Change requests and waiting on

PD-CR1 is implemented; PD-CR2 records deferred public RELEASED/error-read/typed-capability
seams. Planners can read the JSON capability now; the frozen InstanceClient conversion drops
extension keys, so preserving them through EngineInfo requires that later seam review. Remote
abort is attempted, not confirmed when the remote process is dead or cleanup times out.

No D-n decision blocks this scope. D-1 continues to prohibit other transports. Native PD is
still waiting on C-2/F-CR1 (device layout, block ownership, continuation metadata and transport).
D-3, D-6, D-12, D-15 and D-16 remain deferred to the H200 round; this work does not resolve them.

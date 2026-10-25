# Worker brief — PD: make the separation honest and survivable

Repo `~/projects/superinfer`, branch `pd`. Read `docs/brief-common.md` for rules.
Your specification is `docs/reviews/pd-logging.md` Part 1, which lists exact gaps with file:line.

## Your job

Do not attempt two-node KV transport this round. Make the existing separation correct, bounded, and
truthfully advertised:

1. **Room lifecycle.** `_run_pd()` and `LoopbackTransfer` have no deadline, lease or expiry. Add a
   room deadline (configurable, default 30s), lease expiry, and a released-room state that both the
   source and the consumer observe. A source that never publishes must fail the request with a
   specific error code, not hang.
2. **Crash reclamation.** When a peer's process disappears, its rooms must not keep a stale entry
   visible. Use the existing process-local registry's liveness: an owner pid that no longer exists
   marks its rooms FAILED on the next poll.
3. **Capability honesty.** `_make_native_engine()` rejects non-UNIFIED roles. Keep the rejection, and
   make it a declared capability: `/server_info` must report `disagg: false` plus the reason string,
   so a router can refuse to plan a PD deployment against an instance that cannot do it.
4. **The three missing failure tests** from `docs/reviews/pd-logging.md` §"Failure-test coverage":
   partial transfer (interrupt after one block, assert neither side reports DONE and the room ends
   FAILED), decode process death mid-stream (real subprocess, not a mocked exception), and
   prefill/decode metadata skew (a version or layout fingerprint mismatch must be refused with an
   error code, before any bytes move).
5. **Layout fingerprint.** `KVLayout` has no model/format version. Add a fingerprint field (model id +
   KV dtype + block bytes) carried in `KVExport`, and refuse a pull whose fingerprint differs. This
   is the one seam change you are allowed to make: record it in `docs/CHANGE-REQUESTS.md` first, then
   make it, because the audit shows no way to detect skew without it.

## Hard constraints

- Keep loopback as the only backend. `make_kv_transfer()` must still reject Mooncake and NIXL.
- No seam change other than the fingerprint; anything else goes to `docs/CHANGE-REQUESTS.md`.
- Every new failure path gets a specific error code, not a bare exception.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/disagg && ! grep -rn 'NotImplementedError("group F")' superinfer/
```

## Report

`docs/reports/group-PD.md`: the room state machine as a table, each new error code with the test that
produces it, the three failure tests and what they assert, and the gate line.

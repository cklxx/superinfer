# BOOT-V3 report — locally fixable O4 defects

Branch `boot-v3`, base `ac05d76` (brief named `b194c8c`; `ac05d76` only adds the briefs).
Everything here is CPU only and was not run on an H200. Native PD still refuses at startup (C-2).

## 1. Changes (`git diff --stat ac05d76`)

```
 docs/CHANGE-REQUESTS.md                    |  6 ++++
 superinfer/disagg/README.md                | 19 ++++++++----
 superinfer/engine/deepinfer_adapter.py     |  7 +++++
 superinfer/observability/__init__.py       | 45 +++++++++++++++++++++++-----
 tests/server/adapter/test_runtime.py       | 29 ++++++++++++++++++
 tests/server/observability/test_logging.py | 47 +++++++++++++++++++++++++++++-
 6 files changed, 140 insertions(+), 13 deletions(-)
```

- `superinfer/observability/__init__.py` (V3 defect 1). The module docstring is now the log schema
  for the stage fields. All values come from the existing Engine seam. No seam was changed.
  - `queue_ms` is filled. It runs from the earliest arrival this process knows about (the observer
    start or `EngineRequest.arrival_time`, whichever is earlier) to submission at `Engine.generate`.
    It covers frontend parsing, tokenization and admission only.
  - `prefill_ms` is filled. It runs from submission to the first output token, so it includes the
    engine-internal scheduler wait, which this seam cannot separate. It is null on the decode role
    and when no token was produced.
  - `batch_size_max` is filled. It is the largest `Engine.load().num_running` sampled at submission
    and after every delta. That is the instance-wide running count, an upper bound on any single
    device batch. For a router it is the last backend poll, so it lags. It is null if the request
    never reached the engine.
  - `handoff_ms` is unchanged: 0.0 on the unified role, null otherwise. The seam carries no
    KV-transfer timestamps.
  - The same sampling runs in the frontend `ObservedEngine` and in `log_stage` (router and
    DeepInfer adapter stage records).
- `superinfer/engine/deepinfer_adapter.py` (defect 2, `_export` only).
  - `DisaggregatedEngine` gains `kv_layout`, the `KVLayout` the engine registers with its backend.
    `init_pd_split` sets it once the C-2 bridge exists.
  - `_export` copies `kv_layout.fingerprint` into the `KVExport`. If no layout is registered it
    raises `PD_FINGERPRINT_REQUIRED` instead of emitting `fingerprint=''`.
- `superinfer/disagg/README.md` (defect 3, docs only).
  - Replaces "client timeouts remain the timeout mechanism" with `run_pd`'s per-room deadline
    (`room_timeout_s`, `PD_ROOM_DEADLINE`) and the cleanup bound
    (`cleanup_timeout_s`, `PD_CLEANUP_TIMEOUT`), now supplied as explicit arguments
    from `ServerArgs.pd_room_timeout_s` and `ServerArgs.pd_cleanup_timeout_s`.
  - Replaces "InstanceClient transport is emulated" with what actually runs: the in-process
    `EngineClient`, plus the real `InstanceClient` against a SIGKILLed decode subprocess.
- `docs/CHANGE-REQUESTS.md`: one BOOT-V3 entry. Engine-internal scheduler wait (splitting
  `prefill_ms`) and `handoff_ms` need new seam fields.
- Tests: see section 2. `test_completed_request_json_schema` now asserts non-null `queue_ms`,
  `prefill_ms` and `batch_size_max == 1` instead of null. `test_role_class_hooks` now sets a layout
  before calling `_export`.

## 2. New tests and their failures with the fix stashed

| Test node id | Failure line with the fix stashed |
| --- | --- |
| `tests/server/observability/test_logging.py::test_live_stage_telemetry_is_measured` | `TypeError: '>=' not supported between instances of 'NoneType' and 'int'` |
| `tests/server/observability/test_logging.py::test_router_stage_queue_starts_at_frontend_arrival` | `TypeError: '>' not supported between instances of 'NoneType' and 'int'` |
| `tests/server/observability/test_logging.py::test_decode_role_has_no_prefill_time` | `TypeError: '>=' not supported between instances of 'NoneType' and 'int'` |
| `tests/server/observability/test_logging.py::test_completed_request_json_schema[*]` (6, updated) | `TypeError: '<=' not supported between instances of 'int' and 'NoneType'` |
| `tests/server/adapter/test_runtime.py::test_native_export_carries_registered_layout_fingerprint[None]` | `AssertionError: assert '' == 'v1:probe:fp16:8'` |
| `tests/server/adapter/test_runtime.py::test_native_export_carries_registered_layout_fingerprint[v2:probe:fp16:8]` / `[v1:other:fp16:8]` / `[v1:probe:bf16:8]` | `AssertionError: assert '' == 'v2:probe:fp16:8'` (and likewise for the others) |
| `tests/server/adapter/test_runtime.py::test_role_class_hooks[prefill]` / `[decode]` (updated) | `Failed: DID NOT RAISE <class 'RuntimeError'>` |

`test_live_stage_telemetry_is_measured` sends two overlapping streaming requests to a live stub app
and checks that each terminal JSON line has `queue_ms >= 0`, `prefill_ms > 0`,
`queue_ms + prefill_ms <= ttft_ms` and `batch_size_max == 2`.

The fingerprint test registers a fake native host layout with `LoopbackTransfer`. With the matching
layout, `publish(engine._export(...))` is accepted and the room is PENDING. With version, model or
dtype skew, publish raises `PD_FINGERPRINT_MISMATCH` and the room is FAILED.

## 3. Acceptance

```
$ PYTHON=/home/ckl/projects/superinfer/.venv/bin/python bash scripts/gate.sh   # exit 0
732 passed, 72 skipped, 1 warning in 25.22s
$ TORCH_PY -m pytest -q -p no:cacheprovider tests/server/adapter tests/server/observability tests/server/disagg   # exit 0
203 passed, 3 skipped, 1 warning in 7.20s
```

## 4. Not done, and what it needs

- Engine-internal scheduler wait (splitting it out of `prefill_ms`) and `handoff_ms` off the unified
  role need per-request scheduler-admission and KV-transfer timestamps on the Engine seam (CHANGE-REQUESTS
  BOOT-V3). Until then they stay as described above.
- Nothing in production sets `kv_layout` yet. Native PD startup still refuses, and the C-2 layout
  bridge must register the device pools and set it. Unverified on H200.
- Native prefix reuse (C-1), cross-process or cross-node transport (C-2, D-1), and Mooncake/NIXL
  are out of scope and untouched.

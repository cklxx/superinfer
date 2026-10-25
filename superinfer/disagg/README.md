# Loopback role integration (D-1)

`LoopbackTransfer` is a same-process host-memory backend. Its endpoints are unique
process-local identifiers, not network addresses. Two worker processes cannot
exchange memory through it. `make_kv_transfer` rejects Mooncake, NIXL and unknown
kinds with `ValueError`; `bind_host` has no effect on loopback.
`LoopbackTransfer` and `make_kv_transfer` accept `room_timeout_s` (default 30 s)
and `lease_s` (defaults to the room timeout). Serving passes these from
`ServerArgs.pd_room_timeout_s` and `ServerArgs.pd_lease_s`; limits must be positive
finite numbers. The lease bounds both pending transfers and completed rooms
whose consumer has not released them.

The frozen `KVLayout` does not describe independent state pointers or per-pool
strides. This backend therefore accepts exactly one pointer to a packed arena:

```
base_ptrs[0]
  | num_blocks * block_bytes bytes of KV
  | num_state_slots * state_bytes bytes of sequence state
```

The adapter must pack native pools into this host layout and keep the allocation
alive for every outstanding room. `block_bytes` is the size of a whole packed
block on this rank. Block and state counts may differ between peers; the byte
strides for transferred data must match. An optional state slot may include the
first sampled token, prompt length and other continuation metadata. `publish`
does not serialize the fields of `KVExport` into the payload: the role adapter
must write them when needed. A portable metadata channel and heterogeneous
device-pool layouts remain the change request in `docs/CHANGE-REQUESTS.md`.

C's `engine_class_for_role` owns the DeepInfer subclass. Its hooks can use the
existing backend methods as follows, without importing DeepInfer here:

1. `init_pd_split`: create/register a backend after allocating the packed host
   arena; advertise `backend.endpoint` from the prefill instance's `EngineInfo`.
2. Prefill hooks: after the engine has produced and synchronized the prompt KV,
   state and first sampled token, pack them and call `publish(KVExport(...))`.
   Yield one terminal prefill delta. Keep the allocation pinned until the
   transfer is DONE, fails, or the request is aborted.
3. Decode hooks: allocate destination block IDs and a state slot, then call
   `pull(disagg.prefill_endpoint, KVImport(...))`. Pull may arrive before publish.
   Poll without blocking the engine loop; PENDING means retry on a later step,
   FAILED means abort, and DONE means the host bytes may be unpacked. The decode
   engine emits the transferred first token and then continues generation.
4. `finalize_seq` / abort / timeout: release the room on each backend. Release is
   idempotent and cancels pending transfers. A released room is unknown to poll
   (`KeyError`). Neither side's allocation may be recycled before release.

`pull` does no copying. The first successful poll reports PENDING; a subsequent
poll copies all selected ranges and reports DONE on both peers. Invalid local
layouts/IDs raise `ValueError` before copying; unavailable peers and incompatible
transfers report FAILED. Destination bytes stay untouched on those failures.
The registry holds weak references, and one prefill room permits one consumer.

`run_pd` uses only the frozen `InstanceClient` operations. It reads the prefill
endpoint, sends identical room/spec values to both instances, forces only the
prefill token budget to one, drains that stream concurrently and forwards the
decode deltas unchanged. It aborts both sides on failure, cancellation or early
close and joins pending stream reads before closing the iterators. Each request
gets its own room deadline, `room_timeout_s` (default 30 s), covering
prefill discovery and every wait for the next decode delta or prefill completion;
when it elapses `run_pd` raises `PDError("PD_ROOM_DEADLINE")`. Cleanup (abort both
sides, close both streams) is bounded by `cleanup_timeout_s` (default
1 s) and logs `PD_CLEANUP_TIMEOUT` instead of leaking the router room. Each
`InstanceClient`'s own HTTP timeout still applies underneath.
The router receives these explicit limits from `ServerArgs.pd_room_timeout_s`
and `ServerArgs.pd_cleanup_timeout_s`.

`tests/server/test_disagg_transfer.py` exercises the public transfer boundary with
ctypes host buffers: KV and state bytes move together, explicit deadline and
lease settings reject stale rooms, and failed transfers leave destination bytes
untouched. This proves the CPU contract; it does not prove GPU, cross-process KV
transfer or multi-node PD.

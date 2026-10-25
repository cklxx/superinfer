"""KV transfer between a prefill instance and a decode instance.

What moves per request (doc/inference_deployment_qa.md "KV cache storage"): the paged block KV
(main KV + indexer K for DeepSeek-V4.1) and the per-sequence state slot (SWA window / recurrent
state). Block and state transfer share one path. The engine adapter converts DeepInfer `Sequence`
objects into `KVExport` / `KVImport` before calling a backend, so backends never see deepinfer types.
"""

from __future__ import annotations

import ctypes
import enum
import logging
import os
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from typing import Protocol

from superinfer.disagg._lifecycle import seconds

_log = logging.getLogger(__name__)


class KVTransferKind(enum.StrEnum):
    LOOPBACK = "loopback"  # same process, memcpy; tests and single-node smoke runs
    MOONCAKE = "mooncake"  # unavailable under the round's loopback-only decision D-1
    NIXL = "nixl"  # unavailable under D-1


@dataclass(frozen=True, slots=True)
class KVLayout:
    """Memory a backend registers once at startup; the backend defines its supported packing."""

    block_bytes: int  # bytes of one KV block across all layers on this rank
    num_blocks: int
    state_bytes: int  # bytes of one state slot that must be transferred (state_size_to_disk)
    num_state_slots: int
    base_ptrs: tuple[int, ...]  # device pointers of the KV pools, one per pool
    fingerprint: str = ""  # model id + KV dtype + block bytes + format version; empty is refused


@dataclass(frozen=True, slots=True)
class KVExport:
    room: int
    request_id: str
    block_ids: tuple[int, ...]
    state_slot: int | None
    num_tokens: int
    first_token_id: int  # the token prefill sampled; decode starts from it
    fingerprint: str = ""  # must equal both registered layout fingerprints before any bytes move


@dataclass(frozen=True, slots=True)
class KVImport:
    room: int
    request_id: str
    block_ids: tuple[int, ...]  # decode-side destination blocks, already allocated
    state_slot: int | None


class TransferState(enum.StrEnum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


class KVTransferBackend(Protocol):
    @property
    def endpoint(self) -> str:
        """Address peers use to reach this backend; published in EngineInfo.kv_transfer_endpoint."""
        ...

    def register(self, layout: KVLayout) -> None: ...

    def publish(self, export: KVExport) -> None:
        """Prefill side: make `export` pullable under `export.room`. Non-blocking."""
        ...

    def pull(self, peer_endpoint: str, target: KVImport) -> None:
        """Decode side: start copying room `target.room` from `peer_endpoint` into `target`. Non-blocking."""
        ...

    def poll(self, room: int) -> TransferState: ...

    def release(self, room: int) -> None:
        """Free bookkeeping for `room` on this side (prefill: after DONE or timeout)."""
        ...


@dataclass(slots=True)
class _Room:
    owner_pid: int
    deadline: float
    lease_expires: float
    retire_at: float
    export: KVExport | None = None
    target: KVImport | None = None
    source: _Room | None = None
    peer: weakref.ReferenceType[LoopbackTransfer] | None = None
    consumer: weakref.ReferenceType[LoopbackTransfer] | None = None
    consumer_room: _Room | None = None
    state: TransferState = TransferState.PENDING
    claimed: bool = False
    polled: bool = False
    released: bool = False
    error_code: str | None = None


_backends: weakref.WeakValueDictionary[str, LoopbackTransfer] = weakref.WeakValueDictionary()
_lock = threading.RLock()


class LoopbackTransfer:
    """Deferred memcpy between two backends in the same process, for host memory only.

    Register one packed arena: ``num_blocks * block_bytes`` KV bytes followed by
    ``num_state_slots * state_bytes`` state bytes. ``base_ptrs`` contains its single
    address. The caller owns this allocation and must keep it alive until release.
    Multiple native pools must first be packed by the adapter; device pointers and
    cross-process endpoints are unsupported. Opaque state may include the first
    sampled token and other metadata needed by the role hooks.

    C's hooks register once, publish after prefill, pull into allocated decode slots,
    poll until DONE/FAILED, and release on both sides after consumption or abort.
    Pull may precede publish. Poll drives the copy without waiting for publication;
    its first call reports PENDING unless preflight already failed. Deadlines and leases
    expire on the next registry operation. No worker threads or GPU imports are needed.
    """

    def __init__(self, *, room_timeout_s: float = 30.0, lease_s: float | None = None) -> None:
        self._endpoint = f"loopback://{uuid.uuid4().hex}"
        self._layout: KVLayout | None = None
        self._rooms: dict[int, _Room] = {}
        self._released: dict[int, _Room] = {}
        self._owner_pid = os.getpid()
        self._timeout = seconds("room_timeout_s", room_timeout_s)
        self._lease = seconds("lease_s", self._timeout if lease_s is None else lease_s)
        with _lock:
            _backends[self._endpoint] = self

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def register(self, layout: KVLayout) -> None:
        with _lock:
            self._reap()
            if self._rooms:
                raise ValueError("cannot replace a layout with active rooms")
            if min(layout.block_bytes, layout.num_blocks, layout.state_bytes, layout.num_state_slots) < 0:
                raise ValueError("layout sizes must be nonnegative")
            if layout.num_blocks and not layout.block_bytes:
                raise ValueError("blocks require a positive byte stride")
            if layout.num_state_slots and not layout.state_bytes:
                raise ValueError("state slots require a positive byte stride")
            if len(layout.base_ptrs) != 1 or layout.base_ptrs[0] <= 0:
                raise ValueError("loopback requires one non-null packed host-arena pointer")
            if not layout.fingerprint.strip():
                raise ValueError("PD_FINGERPRINT_REQUIRED: register a model/dtype/block-bytes/format fingerprint")
            try:
                identity, dtype, block_bytes = layout.fingerprint.rsplit(":", 2)
                version, model_id = identity.split(":", 1)
                valid = version.startswith("v") and version[1:].isdigit() and model_id.strip() and dtype.strip()
                valid = valid and int(block_bytes) == layout.block_bytes
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("PD_FINGERPRINT_INVALID: expected v<format>:<model-id>:<kv-dtype>:<block-bytes>")
            self._layout = layout

    def publish(self, export: KVExport) -> None:
        with _lock:
            self._reap()
            self._validate(export.room, export.block_ids, export.state_slot)
            if export.num_tokens < 0:
                raise ValueError("num_tokens must be nonnegative")
            room = self._rooms.setdefault(export.room, self._new_room())
            assert self._layout is not None
            if room.export is not None or room.target is not None or room.state != TransferState.PENDING:
                raise ValueError(f"{room.error_code or 'PD_ROOM_IN_USE'}: room {export.room} is already in use")
            if not export.fingerprint or export.fingerprint != self._layout.fingerprint:
                self._fail(export.room, room, "PD_FINGERPRINT_MISMATCH")
                raise ValueError("PD_FINGERPRINT_MISMATCH: export differs from registered source layout")
            room.export = export

    def pull(self, peer_endpoint: str, target: KVImport) -> None:
        with _lock:
            self._reap()
            self._validate(target.room, target.block_ids, target.state_slot)
            if target.room in self._rooms:
                raise ValueError(f"PD_ROOM_IN_USE: room {target.room} is already in use")
            if peer_endpoint == self.endpoint:
                raise ValueError("source and destination must be different backends")
            room = self._new_room()
            room.target = target
            self._rooms[target.room] = room
            peer = _backends.get(peer_endpoint)
            if peer is None or peer._layout is None:
                self._fail(target.room, room, "PD_PEER_UNAVAILABLE")
                return
            peer._reap()
            source = peer._rooms.get(target.room) or peer._released.get(target.room)
            if source is None:
                source = peer._new_room()
                peer._rooms[target.room] = source
            if source.released:
                self._fail(target.room, room, "PD_ROOM_RELEASED")
                return
            if source.claimed or source.target is not None:
                self._fail(target.room, room, "PD_ROOM_CLAIMED")
                return
            source.claimed = True
            room.source = source
            room.peer = weakref.ref(peer)
            source.consumer = weakref.ref(self)
            source.consumer_room = room
            # Preflight known metadata immediately, even before the first poll.
            self._refresh(target.room, room)
            if source.export is not None:
                self._compatible(target.room, room, peer)

    def poll(self, room: int) -> TransferState:
        with _lock:
            self._reap()
            entry = self._rooms.get(room)
            if entry is None:
                if room in self._released:
                    raise KeyError(f"PD_ROOM_RELEASED: room {room} was released")
                raise KeyError(f"unknown room {room}")
            self._refresh(room, entry)
            linked = entry.source or entry.consumer_room
            if entry.state == TransferState.DONE and linked is not None and linked.released:
                raise KeyError(f"PD_ROOM_RELEASED: peer released completed room {room}")
            if entry.state != TransferState.PENDING or entry.target is None:
                return entry.state
            peer = entry.peer() if entry.peer is not None else None
            source = entry.source
            assert peer is not None and source is not None
            if not entry.polled:
                entry.polled = True
                return TransferState.PENDING
            if source.export is None:
                return TransferState.PENDING
            export, target = source.export, entry.target
            src, dst = peer._layout, self._layout
            assert src is not None and dst is not None
            if not self._compatible(room, entry, peer):
                return entry.state
            # Snapshot all selected ranges before writing, including for overlapping arenas.
            try:
                copies = [
                    (dst.base_ptrs[0] + dst_id * dst.block_bytes,
                     ctypes.string_at(src.base_ptrs[0] + src_id * src.block_bytes, src.block_bytes))
                    for src_id, dst_id in zip(export.block_ids, target.block_ids, strict=True)
                ]
                if export.state_slot is not None:
                    assert target.state_slot is not None
                    copies.append((
                        dst.base_ptrs[0] + dst.num_blocks * dst.block_bytes + target.state_slot * dst.state_bytes,
                        ctypes.string_at(
                            src.base_ptrs[0] + src.num_blocks * src.block_bytes + export.state_slot * src.state_bytes,
                            src.state_bytes,
                        ),
                    ))
                for address, data in copies:
                    ctypes.memmove(address, data, len(data))
                self._refresh(room, entry)
                if entry.state == TransferState.FAILED:
                    return entry.state
            except Exception:
                self._fail(room, entry, "PD_COPY_INTERRUPTED")
                return entry.state
            source.state = entry.state = TransferState.DONE
            return entry.state

    def release(self, room: int) -> None:
        with _lock:
            self._reap()
            entry = self._rooms.pop(room, None)
            if entry is None:
                return
            entry.released = True
            self._released[room] = entry
            if entry.state == TransferState.PENDING:
                self._fail(room, entry, "PD_ROOM_RELEASED")

    def _new_room(self) -> _Room:
        now = time.monotonic()
        return _Room(self._owner_pid, now + self._timeout, now + self._lease,
                     now + min(self._timeout, self._lease) + self._lease)

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass  # A live process owned by another uid is still alive.
        return True

    def _fail(self, number: int, entry: _Room, code: str) -> None:
        # Source and destination share room objects only inside this local registry.
        changed = False
        for item in (entry, entry.source, entry.consumer_room):
            if item is not None and item.state != TransferState.FAILED:
                item.state = TransferState.FAILED
                item.error_code = code
                item.retire_at = time.monotonic() + self._lease
                changed = True
        if changed:
            _log.warning("%s room=%s endpoint=%s", code, number, self.endpoint)

    def _refresh(self, number: int, entry: _Room) -> None:
        if entry.state == TransferState.FAILED:
            return
        linked = entry.source or entry.consumer_room
        if not self._alive(entry.owner_pid) or (linked is not None and not self._alive(linked.owner_pid)):
            self._fail(number, entry, "PD_OWNER_DEAD")
        elif entry.state == TransferState.DONE and linked is not None and linked.released:
            return  # Consumption completed; expose the peer's release without invalidating its bytes.
        elif linked is not None and linked.state == TransferState.FAILED:
            self._fail(number, entry, linked.error_code or "PD_PEER_UNAVAILABLE")
        elif entry.target is not None and (entry.peer is None or entry.peer() is None):
            self._fail(number, entry, "PD_PEER_UNAVAILABLE")
        elif entry.consumer is not None and entry.consumer() is None:
            self._fail(number, entry, "PD_PEER_UNAVAILABLE")
        elif entry.state == TransferState.DONE and time.monotonic() >= entry.lease_expires:
            self._fail(number, entry, "PD_LEASE_EXPIRED")
        elif entry.state == TransferState.PENDING:
            rooms = (entry,) if linked is None else (entry, linked)
            now = time.monotonic()
            if any(now >= item.deadline and item.deadline <= item.lease_expires for item in rooms):
                self._fail(number, entry, "PD_ROOM_DEADLINE")
            elif any(now >= item.lease_expires for item in rooms):
                self._fail(number, entry, "PD_LEASE_EXPIRED")
            elif any(now >= item.deadline for item in rooms):
                self._fail(number, entry, "PD_ROOM_DEADLINE")

    def _reap(self) -> None:
        now = time.monotonic()
        for number, entry in list(self._rooms.items()):
            self._refresh(number, entry)
            if now >= entry.retire_at and entry.state != TransferState.PENDING:
                del self._rooms[number]
        for number, entry in list(self._released.items()):
            if now >= entry.retire_at:
                del self._released[number]

    def _compatible(self, number: int, entry: _Room, peer: LoopbackTransfer) -> bool:
        source = entry.source
        assert source is not None and source.export is not None and entry.target is not None
        export, target = source.export, entry.target
        src, dst = peer._layout, self._layout
        assert src is not None and dst is not None
        if export.fingerprint != src.fingerprint or export.fingerprint != dst.fingerprint:
            self._fail(number, entry, "PD_FINGERPRINT_MISMATCH")
        elif (
            export.request_id != target.request_id
            or len(export.block_ids) != len(target.block_ids)
            or (export.state_slot is None) != (target.state_slot is None)
            or src.block_bytes != dst.block_bytes
            or (export.state_slot is not None and src.state_bytes != dst.state_bytes)
        ):
            self._fail(number, entry, "PD_METADATA_MISMATCH")
        return entry.state != TransferState.FAILED

    def _validate(self, room: int, blocks: tuple[int, ...], state: int | None) -> None:
        layout = self._layout
        if layout is None:
            raise ValueError("register a host layout before transferring")
        if not 0 <= room < 1 << 63:
            raise ValueError("room must fit in an unsigned 63-bit integer")
        if len(set(blocks)) != len(blocks) or any(not 0 <= block < layout.num_blocks for block in blocks):
            raise ValueError("block ids must be distinct and within the registered layout")
        if state is not None and not 0 <= state < layout.num_state_slots:
            raise ValueError("state slot is outside the registered layout")


def make_kv_transfer(
    kind: KVTransferKind,
    bind_host: str,
    *,
    room_timeout_s: float = 30.0,
    lease_s: float | None = None,
) -> KVTransferBackend:
    """Build the D-1 backend; loopback has no listening socket, so bind_host is unused."""
    if kind == KVTransferKind.LOOPBACK:
        return LoopbackTransfer(room_timeout_s=room_timeout_s, lease_s=lease_s)
    raise ValueError(f"KV transfer backend {kind!r} is unavailable: D-1 permits loopback only")

"""KV transfer between a prefill instance and a decode instance.

What moves per request (doc/inference_deployment_qa.md "KV cache storage"): the paged block KV
(main KV + indexer K for DeepSeek-V4.1) and the per-sequence state slot (SWA window / recurrent
state). Block and state transfer share one path. The engine adapter converts DeepInfer `Sequence`
objects into `KVExport` / `KVImport` before calling a backend, so backends never see deepinfer types.
"""

from __future__ import annotations

import ctypes
import enum
import threading
import uuid
import weakref
from dataclasses import dataclass
from typing import Protocol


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


@dataclass(frozen=True, slots=True)
class KVExport:
    room: int
    request_id: str
    block_ids: tuple[int, ...]
    state_slot: int | None
    num_tokens: int
    first_token_id: int  # the token prefill sampled; decode starts from it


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
    export: KVExport | None = None
    target: KVImport | None = None
    source: _Room | None = None
    peer: weakref.ReferenceType[LoopbackTransfer] | None = None
    state: TransferState = TransferState.PENDING
    claimed: bool = False
    polled: bool = False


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
    its first call reports PENDING. No worker threads or GPU imports are needed.
    """

    def __init__(self) -> None:
        self._endpoint = f"loopback://{uuid.uuid4().hex}"
        self._layout: KVLayout | None = None
        self._rooms: dict[int, _Room] = {}
        with _lock:
            _backends[self._endpoint] = self

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def register(self, layout: KVLayout) -> None:
        with _lock:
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
            self._layout = layout

    def publish(self, export: KVExport) -> None:
        with _lock:
            self._validate(export.room, export.block_ids, export.state_slot)
            if export.num_tokens < 0:
                raise ValueError("num_tokens must be nonnegative")
            room = self._rooms.setdefault(export.room, _Room())
            if room.export is not None or room.target is not None or room.state != TransferState.PENDING:
                raise ValueError(f"room {export.room} is already in use")
            room.export = export

    def pull(self, peer_endpoint: str, target: KVImport) -> None:
        with _lock:
            self._validate(target.room, target.block_ids, target.state_slot)
            if target.room in self._rooms:
                raise ValueError(f"room {target.room} is already in use")
            if peer_endpoint == self.endpoint:
                raise ValueError("source and destination must be different backends")
            room = _Room(target=target)
            self._rooms[target.room] = room
            peer = _backends.get(peer_endpoint)
            if peer is None or peer._layout is None:
                room.state = TransferState.FAILED
                return
            source = peer._rooms.setdefault(target.room, _Room())
            if source.claimed or source.target is not None:
                room.state = TransferState.FAILED
                return
            source.claimed = True
            room.source = source
            room.peer = weakref.ref(peer)

    def poll(self, room: int) -> TransferState:
        with _lock:
            entry = self._rooms.get(room)
            if entry is None:
                raise KeyError(f"unknown room {room}")
            if entry.state != TransferState.PENDING or entry.target is None:
                return entry.state
            peer = entry.peer() if entry.peer is not None else None
            source = entry.source
            if peer is None or source is None or source.state == TransferState.FAILED:
                entry.state = TransferState.FAILED
                return entry.state
            if not entry.polled:
                entry.polled = True
                return TransferState.PENDING
            if source.export is None:
                return TransferState.PENDING
            export, target = source.export, entry.target
            src, dst = peer._layout, self._layout
            assert src is not None and dst is not None
            if (
                export.request_id != target.request_id
                or len(export.block_ids) != len(target.block_ids)
                or (export.state_slot is None) != (target.state_slot is None)
                or src.block_bytes != dst.block_bytes
                or (export.state_slot is not None and src.state_bytes != dst.state_bytes)
            ):
                source.state = entry.state = TransferState.FAILED
                return entry.state
            # Snapshot all selected ranges before writing, including for overlapping arenas.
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
            source.state = entry.state = TransferState.DONE
            return entry.state

    def release(self, room: int) -> None:
        with _lock:
            entry = self._rooms.pop(room, None)
            if entry is None:
                return
            if entry.state == TransferState.PENDING:
                entry.state = TransferState.FAILED
                if entry.source is not None:
                    entry.source.state = TransferState.FAILED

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


def make_kv_transfer(kind: KVTransferKind, bind_host: str) -> KVTransferBackend:
    """Build the D-1 backend; loopback has no listening socket, so bind_host is unused."""
    if kind == KVTransferKind.LOOPBACK:
        return LoopbackTransfer()
    raise ValueError(f"KV transfer backend {kind!r} is unavailable: D-1 permits loopback only")

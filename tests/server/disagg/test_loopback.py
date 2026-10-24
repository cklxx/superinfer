from __future__ import annotations

import ctypes
import gc
import weakref
from dataclasses import replace

import pytest

from superinfer.disagg.transfer import (
    KVExport,
    KVImport,
    KVLayout,
    KVTransferKind,
    LoopbackTransfer,
    TransferState,
    make_kv_transfer,
)


def arena(blocks=4, block_bytes=8, states=3, state_bytes=5):
    buffer = ctypes.create_string_buffer(blocks * block_bytes + states * state_bytes)
    backend = LoopbackTransfer()
    layout = KVLayout(block_bytes, blocks, state_bytes, states, (ctypes.addressof(buffer),))
    backend.register(layout)
    return backend, buffer, layout


def test_remaps_blocks_and_state_and_preserves_other_bytes():
    source, src, _ = arena()
    target, dst, _ = arena(blocks=5, states=4)
    src.raw = bytes(range(len(src)))
    dst.raw = b"\xff" * len(dst)
    export = KVExport(19, "r", (3, 0, 2), 2, 17, 42)
    source.publish(export)
    target.pull(source.endpoint, KVImport(19, "r", (1, 4, 0), 1))
    assert source.poll(19) == TransferState.PENDING
    assert target.poll(19) == TransferState.PENDING
    assert dst.raw == b"\xff" * len(dst)
    assert target.poll(19) == source.poll(19) == TransferState.DONE
    expected = bytearray(b"\xff" * len(dst))
    for src_block, dst_block in zip((3, 0, 2), (1, 4, 0), strict=True):
        expected[dst_block * 8:(dst_block + 1) * 8] = src.raw[src_block * 8:(src_block + 1) * 8]
    expected[45:50] = src.raw[42:47]
    assert dst.raw == bytes(expected)
    src.raw = b"\x00" * len(src)
    assert target.poll(19) == TransferState.DONE
    assert dst.raw == bytes(expected)
    for backend in (source, target):
        backend.release(19)
        backend.release(19)
        with pytest.raises(KeyError, match="unknown room"):
            backend.poll(19)


@pytest.mark.parametrize("with_blocks,with_state", [(True, False), (False, True), (False, False)])
def test_optional_payloads(with_blocks, with_state):
    source, src, _ = arena()
    target, dst, _ = arena()
    src.raw = b"S" * len(src)
    blocks = (0,) if with_blocks else ()
    state = 1 if with_state else None
    source.publish(KVExport(1, "r", blocks, state, 1, 2))
    target.pull(source.endpoint, KVImport(1, "r", blocks, state))
    assert target.poll(1) == TransferState.PENDING
    assert target.poll(1) == TransferState.DONE
    expected = bytearray(len(dst))
    if with_blocks:
        expected[:8] = b"S" * 8
    if with_state:
        expected[37:42] = b"S" * 5
    assert dst.raw == bytes(expected)


def test_pull_can_arrive_before_publish():
    source, src, _ = arena()
    target, dst, _ = arena()
    target.pull(source.endpoint, KVImport(5, "r", (2,), None))
    assert target.poll(5) == target.poll(5) == TransferState.PENDING
    src.raw = b"A" * len(src)
    source.publish(KVExport(5, "r", (1,), None, 7, 9))
    assert target.poll(5) == TransferState.DONE
    assert dst.raw[16:24] == b"A" * 8


@pytest.mark.parametrize("release_side", ["source", "target"])
def test_release_pending_propagates_failure(release_side):
    source, src, _ = arena()
    target, dst, _ = arena()
    target.pull(source.endpoint, KVImport(7, "r", (0,), 0))
    releasing, survivor = (source, target) if release_side == "source" else (target, source)
    releasing.release(7)
    assert survivor.poll(7) == TransferState.FAILED
    survivor.release(7)
    source.publish(KVExport(7, "next", (0,), 0, 1, 1))
    target.pull(source.endpoint, KVImport(7, "next", (0,), 0))
    assert target.poll(7) == TransferState.PENDING
    assert target.poll(7) == TransferState.DONE


@pytest.mark.parametrize("mismatch", ["request_id", "blocks", "state", "block_stride", "state_stride"])
def test_incompatible_pull_fails_before_any_write(mismatch):
    source, src, _ = arena()
    target, dst, _ = arena(block_bytes=7 if mismatch == "block_stride" else 8,
                           state_bytes=6 if mismatch == "state_stride" else 5)
    src.raw = b"X" * len(src)
    export = KVExport(1, "r", (0, 1), 0, 10, 22)
    target_spec = KVImport(1, "wrong" if mismatch == "request_id" else "r",
                           (0,) if mismatch == "blocks" else (0, 1),
                           None if mismatch == "state" else 0)
    source.publish(export)
    target.pull(source.endpoint, target_spec)
    assert target.poll(1) == TransferState.PENDING
    assert target.poll(1) == source.poll(1) == TransferState.FAILED
    assert dst.raw == bytes(len(dst))


@pytest.mark.parametrize("changes", [
    {"block_bytes": -1}, {"num_blocks": -1}, {"state_bytes": -1}, {"num_state_slots": -1},
    {"block_bytes": 0}, {"state_bytes": 0}, {"base_ptrs": ()},
    {"base_ptrs": (0,)}, {"base_ptrs": (1, 2)},
])
def test_bad_layout(changes):
    backend, buffer, layout = arena()
    with pytest.raises(ValueError):
        backend.register(replace(layout, **changes))


@pytest.mark.parametrize("changes", [
    {"block_ids": (-1,)}, {"block_ids": (4,)}, {"block_ids": (0, 0)},
    {"state_slot": -1}, {"state_slot": 3}, {"room": -1}, {"room": 1 << 63},
])
def test_invalid_indices_rejected_on_both_sides(changes):
    backend, buffer, _ = arena()
    with pytest.raises(ValueError):
        backend.publish(replace(KVExport(1, "r", (0,), 0, 3, 1), **changes))
    with pytest.raises(ValueError):
        backend.pull("loopback://missing", replace(KVImport(1, "r", (0,), 0), **changes))


def test_registration_duplicate_rooms_and_single_consumer():
    backend = LoopbackTransfer()
    with pytest.raises(ValueError, match="register"):
        backend.publish(KVExport(1, "r", (), None, 0, 0))
    with pytest.raises(ValueError, match="register"):
        backend.pull("missing", KVImport(1, "r", (), None))
    source, src, layout = arena()
    target, dst, _ = arena()
    export = KVExport(1, "r", (0,), 0, 2, 1)
    source.publish(export)
    with pytest.raises(ValueError, match="already in use"):
        source.publish(export)
    with pytest.raises(ValueError, match="active rooms"):
        source.register(layout)
    with pytest.raises(ValueError, match="different backends"):
        target.pull(target.endpoint, KVImport(1, "r", (0,), 0))
    target.pull(source.endpoint, KVImport(1, "r", (0,), 0))
    with pytest.raises(ValueError, match="already in use"):
        target.pull(source.endpoint, KVImport(1, "r", (0,), 0))
    third, third_buffer, _ = arena()
    third.pull(source.endpoint, KVImport(1, "r", (0,), 0))
    assert third.poll(1) == TransferState.FAILED
    assert target.poll(1) == TransferState.PENDING
    assert target.poll(1) == TransferState.DONE


def test_missing_and_destroyed_peers_fail_without_retaining_backends():
    target, dst, _ = arena()
    target.pull("loopback://missing", KVImport(1, "r", (), None))
    assert target.poll(1) == TransferState.FAILED
    source, src, _ = arena()
    target.pull(source.endpoint, KVImport(2, "r", (), None))
    ref = weakref.ref(source)
    del source
    gc.collect()
    assert ref() is None
    assert target.poll(2) == TransferState.FAILED


def test_overlapping_host_arenas_snapshot_before_writing():
    source, buffer, layout = arena(blocks=3, states=0, state_bytes=0)
    target = LoopbackTransfer()
    target.register(layout)
    buffer.raw = b"A" * 8 + b"B" * 8 + b"C" * 8
    source.publish(KVExport(1, "r", (0, 1), None, 1, 1))
    target.pull(source.endpoint, KVImport(1, "r", (1, 0), None))
    assert target.poll(1) == TransferState.PENDING
    assert target.poll(1) == TransferState.DONE
    assert buffer.raw == b"B" * 8 + b"A" * 8 + b"C" * 8


def test_factory_loopback_endpoints_are_distinct():
    backends = [make_kv_transfer(KVTransferKind.LOOPBACK, "127.0.0.1") for _ in range(8)]
    assert all(isinstance(backend, LoopbackTransfer) for backend in backends)
    assert len({backend.endpoint for backend in backends}) == len(backends)


@pytest.mark.parametrize("kind", [KVTransferKind.MOONCAKE, KVTransferKind.NIXL, "unknown"])
def test_factory_rejects_nonloopback_backends(kind):
    with pytest.raises(ValueError, match="D-1 permits loopback only"):
        make_kv_transfer(kind, "127.0.0.1")

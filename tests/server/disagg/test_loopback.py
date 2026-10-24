from __future__ import annotations

import ctypes
import gc
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest
from superinfer.disagg import transfer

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
    layout = KVLayout(block_bytes, blocks, state_bytes, states, (ctypes.addressof(buffer),),
                      fingerprint=f"v1:model-a:fp16:{block_bytes}")
    backend.register(layout)
    return backend, buffer, layout


def test_remaps_blocks_and_state_and_preserves_other_bytes():
    source, src, _ = arena()
    target, dst, _ = arena(blocks=5, states=4)
    src.raw = bytes(range(len(src)))
    dst.raw = b"\xff" * len(dst)
    export = KVExport(19, "r", (3, 0, 2), 2, 17, 42, fingerprint="v1:model-a:fp16:8")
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
        with pytest.raises(KeyError, match="PD_ROOM_RELEASED"):
            backend.poll(19)


@pytest.mark.parametrize("with_blocks,with_state", [(True, False), (False, True), (False, False)])
def test_optional_payloads(with_blocks, with_state):
    source, src, _ = arena()
    target, dst, _ = arena()
    src.raw = b"S" * len(src)
    blocks = (0,) if with_blocks else ()
    state = 1 if with_state else None
    source.publish(KVExport(1, "r", blocks, state, 1, 2, fingerprint="v1:model-a:fp16:8"))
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
    source.publish(KVExport(5, "r", (1,), None, 7, 9, fingerprint="v1:model-a:fp16:8"))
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
    source.publish(KVExport(7, "next", (0,), 0, 1, 1, fingerprint="v1:model-a:fp16:8"))
    target.pull(source.endpoint, KVImport(7, "next", (0,), 0))
    assert target.poll(7) == TransferState.PENDING
    assert target.poll(7) == TransferState.DONE


@pytest.mark.parametrize("mismatch", ["request_id", "blocks", "state", "block_stride", "state_stride"])
def test_incompatible_pull_fails_before_any_write(mismatch, caplog):
    source, src, _ = arena()
    target, dst, _ = arena(block_bytes=7 if mismatch == "block_stride" else 8,
                           state_bytes=6 if mismatch == "state_stride" else 5)
    src.raw = b"X" * len(src)
    export = KVExport(1, "r", (0, 1), 0, 10, 22, fingerprint="v1:model-a:fp16:8")
    target_spec = KVImport(1, "wrong" if mismatch == "request_id" else "r",
                           (0,) if mismatch == "blocks" else (0, 1),
                           None if mismatch == "state" else 0)
    source.publish(export)
    target.pull(source.endpoint, target_spec)
    assert target.poll(1) == source.poll(1) == TransferState.FAILED
    assert dst.raw == bytes(len(dst))
    code = "PD_FINGERPRINT_MISMATCH" if mismatch == "block_stride" else "PD_METADATA_MISMATCH"
    assert target._rooms[1].error_code == source._rooms[1].error_code == code
    assert code in caplog.text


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
        backend.publish(replace(KVExport(1, "r", (0,), 0, 3, 1, fingerprint="v1:model-a:fp16:8"), **changes))
    with pytest.raises(ValueError):
        backend.pull("loopback://missing", replace(KVImport(1, "r", (0,), 0), **changes))


def test_registration_duplicate_rooms_and_single_consumer():
    backend = LoopbackTransfer()
    with pytest.raises(ValueError, match="register"):
        backend.publish(KVExport(1, "r", (), None, 0, 0, fingerprint="v1:model-a:fp16:8"))
    with pytest.raises(ValueError, match="register"):
        backend.pull("missing", KVImport(1, "r", (), None))
    source, src, layout = arena()
    target, dst, _ = arena()
    export = KVExport(1, "r", (0,), 0, 2, 1, fingerprint="v1:model-a:fp16:8")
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
    assert third._rooms[1].error_code == "PD_ROOM_CLAIMED"
    assert target.poll(1) == TransferState.PENDING
    assert target.poll(1) == TransferState.DONE


def test_missing_and_destroyed_peers_fail_without_retaining_backends():
    target, dst, _ = arena()
    target.pull("loopback://missing", KVImport(1, "r", (), None))
    assert target.poll(1) == TransferState.FAILED
    assert target._rooms[1].error_code == "PD_PEER_UNAVAILABLE"
    source, src, _ = arena()
    target.pull(source.endpoint, KVImport(2, "r", (), None))
    ref = weakref.ref(source)
    del source
    gc.collect()
    assert ref() is None
    assert target.poll(2) == TransferState.FAILED
    assert target._rooms[2].error_code == "PD_PEER_UNAVAILABLE"


def test_overlapping_host_arenas_snapshot_before_writing():
    source, buffer, layout = arena(blocks=3, states=0, state_bytes=0)
    target = LoopbackTransfer()
    target.register(layout)
    buffer.raw = b"A" * 8 + b"B" * 8 + b"C" * 8
    source.publish(KVExport(1, "r", (0, 1), None, 1, 1, fingerprint="v1:model-a:fp16:8"))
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


def test_partial_copy_never_reports_done(monkeypatch, caplog):
    source, src, _ = arena()
    target, dst, _ = arena()
    src.raw = b"X" * len(src)
    source.publish(KVExport(51, "r", (0, 1), 0, 2, 1, "v1:model-a:fp16:8"))
    target.pull(source.endpoint, KVImport(51, "r", (0, 1), 0))
    assert target.poll(51) == TransferState.PENDING
    memmove = ctypes.memmove
    calls = []

    def interrupt_after_one_block(address, data, size):
        calls.append(address)
        if len(calls) == 2:
            raise OSError("injected interruption after block one")
        return memmove(address, data, size)

    monkeypatch.setattr(ctypes, "memmove", interrupt_after_one_block)
    assert target.poll(51) == source.poll(51) == TransferState.FAILED
    assert len(calls) == 2
    assert dst.raw[:8] == b"X" * 8
    assert dst.raw[8:] == bytes(len(dst) - 8)  # second block and metadata were never written
    assert target.poll(51) == source.poll(51) == TransferState.FAILED
    assert source._rooms[51].error_code == target._rooms[51].error_code == "PD_COPY_INTERRUPTED"
    assert "PD_COPY_INTERRUPTED" in caplog.text
    for backend in (source, target):
        backend.release(51)
        assert backend._released[51].error_code == "PD_COPY_INTERRUPTED"


@pytest.mark.parametrize("fingerprint", ["v2:model-a:fp16:8", "v1:model-b:fp16:8", "v1:model-a:bf16:8"])
@pytest.mark.parametrize("publish_first", [True, False])
def test_metadata_skew_refused_before_any_bytes_move(monkeypatch, fingerprint, publish_first, caplog):
    source, src, layout = arena()
    target, dst, target_layout = arena()
    target.register(replace(target_layout, fingerprint=fingerprint))
    src.raw = b"X" * len(src)
    reads = []
    writes = []
    monkeypatch.setattr(ctypes, "string_at", lambda *args: reads.append(args))
    monkeypatch.setattr(ctypes, "memmove", lambda *args: writes.append(args))
    export = KVExport(52, "r", (0,), 0, 2, 1, layout.fingerprint)
    if publish_first:
        source.publish(export)
    target.pull(source.endpoint, KVImport(52, "r", (0,), 0))
    if not publish_first:
        assert target.poll(52) == TransferState.PENDING
        source.publish(export)
    assert target.poll(52) == source.poll(52) == TransferState.FAILED
    assert not reads and not writes
    assert dst.raw == bytes(len(dst))
    assert source._rooms[52].error_code == target._rooms[52].error_code == "PD_FINGERPRINT_MISMATCH"
    assert "PD_FINGERPRINT_MISMATCH" in caplog.text


@pytest.mark.parametrize("fingerprint,code", [
    ("", "PD_FINGERPRINT_REQUIRED"), ("unversioned", "PD_FINGERPRINT_INVALID"),
    ("v1:model-a:fp16:9", "PD_FINGERPRINT_INVALID"),
])
def test_unidentified_layout_refused(fingerprint, code):
    backend, buffer, layout = arena()
    with pytest.raises(ValueError, match=code):
        backend.register(replace(layout, fingerprint=fingerprint))


@pytest.mark.parametrize("fingerprint", ["", "v2:model-a:fp16:8"])
def test_export_fingerprint_must_match_registered_source(fingerprint):
    source, src, _ = arena()
    target, dst, _ = arena()
    target.pull(source.endpoint, KVImport(53, "r", (0,), 0))
    with pytest.raises(ValueError, match="PD_FINGERPRINT_MISMATCH"):
        source.publish(KVExport(53, "r", (0,), 0, 2, 1, fingerprint))
    assert source.poll(53) == target.poll(53) == TransferState.FAILED
    assert dst.raw == bytes(len(dst))


@pytest.mark.parametrize("limit,code", [
    ("SUPERINFER_PD_ROOM_TIMEOUT_S", "PD_ROOM_DEADLINE"),
    ("SUPERINFER_PD_LEASE_S", "PD_LEASE_EXPIRED"),
])
@pytest.mark.parametrize("poll_side", ["source", "target"])
def test_unpublished_room_expires_and_reclaims_both_sides(monkeypatch, limit, code, poll_side, caplog):
    clock = [100.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setenv("SUPERINFER_PD_ROOM_TIMEOUT_S", "30")
    monkeypatch.setenv("SUPERINFER_PD_LEASE_S", "30")
    monkeypatch.setenv(limit, "2")
    source, src, src_layout = arena()
    target, dst, dst_layout = arena()
    target.pull(source.endpoint, KVImport(54, "r", (0,), 0))
    assert target.poll(54) == TransferState.PENDING
    clock[0] += 3
    first, other = (source, target) if poll_side == "source" else (target, source)
    assert first.poll(54) == other.poll(54) == TransferState.FAILED
    assert source._rooms[54].error_code == target._rooms[54].error_code == code
    assert code in caplog.text
    assert dst.raw == bytes(len(dst))
    clock[0] += 31
    # Registry operations sweep terminal entries after their bounded diagnostic retention.
    source.register(src_layout)
    target.register(dst_layout)
    assert not source._rooms and not target._rooms


@pytest.mark.parametrize("side", ["source", "target"])
def test_release_has_tombstone_and_peer_observes_failure(monkeypatch, side):
    clock = [100.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    source, src, _ = arena()
    target, dst, _ = arena()
    target.pull(source.endpoint, KVImport(55, "r", (), None))
    released, peer = (source, target) if side == "source" else (target, source)
    released.release(55)
    released.release(55)
    with pytest.raises(KeyError, match="PD_ROOM_RELEASED"):
        released.poll(55)
    assert released._released[55].released
    assert peer.poll(55) == TransferState.FAILED
    assert peer._rooms[55].error_code == "PD_ROOM_RELEASED"
    clock[0] += 61
    released.release(999)
    assert not released._released


def test_defaults_are_thirty_seconds(monkeypatch):
    monkeypatch.delenv("SUPERINFER_PD_ROOM_TIMEOUT_S", raising=False)
    monkeypatch.delenv("SUPERINFER_PD_LEASE_S", raising=False)
    backend = LoopbackTransfer()
    assert backend._timeout == backend._lease == 30


@pytest.mark.parametrize("side", ["source", "target"])
def test_completed_release_is_observed_by_both_sides(side):
    source, src, _ = arena()
    target, dst, _ = arena()
    source.publish(KVExport(56, "r", (0,), None, 1, 17, "v1:model-a:fp16:8"))
    target.pull(source.endpoint, KVImport(56, "r", (0,), None))
    assert target.poll(56) == TransferState.PENDING
    assert target.poll(56) == source.poll(56) == TransferState.DONE
    released, peer = (source, target) if side == "source" else (target, source)
    released.release(56)
    for backend in (released, peer):
        with pytest.raises(KeyError, match="PD_ROOM_RELEASED"):
            backend.poll(56)
    # The peer can release its own allocation after observing that consumption completed.
    assert peer._rooms[56].state == TransferState.DONE
    peer.release(56)


def test_completed_but_unreleased_room_lease_expires(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setenv("SUPERINFER_PD_ROOM_TIMEOUT_S", "30")
    monkeypatch.setenv("SUPERINFER_PD_LEASE_S", "2")
    source, src, _ = arena()
    target, dst, _ = arena()
    source.publish(KVExport(57, "r", (0,), None, 1, 17, "v1:model-a:fp16:8"))
    target.pull(source.endpoint, KVImport(57, "r", (0,), None))
    assert target.poll(57) == TransferState.PENDING
    assert target.poll(57) == TransferState.DONE
    clock[0] += 3
    assert source.poll(57) == target.poll(57) == TransferState.FAILED
    assert source._rooms[57].error_code == target._rooms[57].error_code == "PD_LEASE_EXPIRED"


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_invalid_limit_has_code(monkeypatch, value):
    monkeypatch.setenv("SUPERINFER_PD_ROOM_TIMEOUT_S", value)
    with pytest.raises(RuntimeError, match="PD_INVALID_LIMIT"):
        LoopbackTransfer()

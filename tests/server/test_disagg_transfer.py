"""Public host-transfer boundary with explicit deadline and lease settings."""

import ctypes
import time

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


def test_transfer_limits_copy_and_refusal_boundaries() -> None:
    for value in (0, -1, float("inf"), float("nan"), "invalid"):
        for field in ("room_timeout_s", "lease_s"):
            with pytest.raises(RuntimeError, match=f"PD_INVALID_LIMIT: {field}"):
                LoopbackTransfer(**{field: value})
    for kind in (KVTransferKind.MOONCAKE, KVTransferKind.NIXL):
        with pytest.raises(ValueError, match="loopback only"):
            make_kv_transfer(kind, "127.0.0.1")

    source_bytes = ctypes.create_string_buffer(b"kvst", 4)
    target_bytes = ctypes.create_string_buffer(4)
    fingerprint = "v1:test:bytes:2"

    def backend(buffer: ctypes.Array, **limits: float):
        transfer = make_kv_transfer(KVTransferKind.LOOPBACK, "127.0.0.1", **limits)
        transfer.register(KVLayout(2, 1, 2, 1, (ctypes.addressof(buffer),), fingerprint))
        return transfer

    source = backend(source_bytes, room_timeout_s=1, lease_s=1)
    target = backend(target_bytes, room_timeout_s=1, lease_s=1)
    source.publish(KVExport(1, "copy", (0,), 0, 2, 7, fingerprint))
    target.pull(source.endpoint, KVImport(1, "copy", (0,), 0))
    assert target.poll(1) == TransferState.PENDING
    assert target.poll(1) == source.poll(1) == TransferState.DONE
    assert target_bytes.raw == source_bytes.raw
    target.release(1)
    source.release(1)
    with pytest.raises(KeyError, match="PD_ROOM_RELEASED"):
        target.poll(1)

    # A short deadline and a short lease independently refuse stale publication.
    for limits in ({"room_timeout_s": 0.05, "lease_s": 1}, {"room_timeout_s": 1, "lease_s": 0.05}):
        source = backend(source_bytes, **limits)
        source.publish(KVExport(2, "expired", (0,), 0, 2, 7, fingerprint))
        time.sleep(0.07)
        assert source.poll(2) == TransferState.FAILED
        target_bytes.raw = b"----"
        target = backend(target_bytes)
        target.pull(source.endpoint, KVImport(2, "expired", (0,), 0))
        assert target.poll(2) == TransferState.FAILED
        assert target_bytes.raw == b"----"
        target.release(2)
        source.release(2)

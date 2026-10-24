"""KV transfer between a prefill instance and a decode instance.

What moves per request (doc/inference_deployment_qa.md "KV cache storage"): the paged block KV
(main KV + indexer K for DeepSeek-V4.1) and the per-sequence state slot (SWA window / recurrent
state). Block and state transfer share one path. The engine adapter converts DeepInfer `Sequence`
objects into `KVExport` / `KVImport` before calling a backend, so backends never see deepinfer types.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Protocol


class KVTransferKind(enum.StrEnum):
    LOOPBACK = "loopback"  # same process, memcpy; tests and single-node smoke runs
    MOONCAKE = "mooncake"  # TODO(research): Mooncake TransferEngine over RDMA, as SGLang ships
    NIXL = "nixl"  # TODO(research): NVIDIA NIXL


@dataclass(frozen=True, slots=True)
class KVLayout:
    """Device memory a backend registers once at startup."""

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


class LoopbackTransfer:
    def __init__(self) -> None:
        raise NotImplementedError("group F")

    @property
    def endpoint(self) -> str:
        raise NotImplementedError("group F")

    def register(self, layout: KVLayout) -> None:
        raise NotImplementedError("group F")

    def publish(self, export: KVExport) -> None:
        raise NotImplementedError("group F")

    def pull(self, peer_endpoint: str, target: KVImport) -> None:
        raise NotImplementedError("group F")

    def poll(self, room: int) -> TransferState:
        raise NotImplementedError("group F")

    def release(self, room: int) -> None:
        raise NotImplementedError("group F")


def make_kv_transfer(kind: KVTransferKind, bind_host: str) -> KVTransferBackend:
    raise NotImplementedError("group F")

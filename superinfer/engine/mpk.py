"""Preliminary Mirage Persistent Kernel (MPK) engine.

MPK (mirage-project/mirage, branch `mpk`) compiles a model's whole decode step into one persistent
megakernel. Round-1 scope is deliberately narrow: an `Engine` implementation that serves decode for
one model on one GPU, UNIFIED role, prefill delegated to the MPK runtime's own prompt path, no PD,
no prefix cache. It exists to prove the `Engine` seam holds for a non-DeepInfer runtime and to
measure per-token latency against DeepInfer on the same GPU.

Which model MPK can compile, and whether its SM90 path covers it, is TODO(research) in docs/kernels.md.
`mirage` is imported only inside `start()`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from superinfer.engine.types import EngineHealth, EngineInfo, EngineLoad, EngineRequest, TokenDelta


@dataclass(frozen=True, slots=True)
class MPKEngineConfig:
    model_path: str
    served_model_name: str
    model_family: str
    max_model_len: int
    max_batch_size: int = 1
    device: int = 0
    kernel_cache_dir: str = "/tmp/superinfer/mpk"  # compiled megakernel artifacts


class MPKEngine:
    def __init__(self, config: MPKEngineConfig) -> None:
        raise NotImplementedError("group G")

    @property
    def info(self) -> EngineInfo:
        raise NotImplementedError("group G")

    async def start(self) -> None:
        """Import mirage, build or load the persistent kernel for `model_path`, warm up."""
        raise NotImplementedError("group G")

    async def shutdown(self) -> None:
        raise NotImplementedError("group G")

    def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        raise NotImplementedError("group G")

    async def abort(self, request_id: str) -> bool:
        raise NotImplementedError("group G")

    async def flush_cache(self) -> int:
        """No prefix cache in round-1 MPK; returns 0 once implemented."""
        raise NotImplementedError("group G")

    def health(self) -> EngineHealth:
        raise NotImplementedError("group G")

    def load(self) -> EngineLoad:
        raise NotImplementedError("group G")

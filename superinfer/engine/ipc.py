"""Messages between `DeepInferEngine` (HTTP process) and its per-DP-rank engine workers.

Transport is ZMQ over ipc:// sockets: one PUSH socket per rank for commands, one shared PULL socket
for events. Messages are pickled dataclasses; they never carry deepinfer types.
"""

from __future__ import annotations

from dataclasses import dataclass

from superinfer.engine.types import EngineLoad, EngineRequest, TokenDelta


@dataclass(frozen=True, slots=True)
class SubmitBatch:
    requests: tuple[EngineRequest, ...]


@dataclass(frozen=True, slots=True)
class AbortBatch:
    request_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FlushCache:
    pass


@dataclass(frozen=True, slots=True)
class Shutdown:
    pass


WorkerCommand = SubmitBatch | AbortBatch | FlushCache | Shutdown


@dataclass(frozen=True, slots=True)
class WorkerReady:
    dp_rank: int
    num_gpu_blocks: int
    block_size: int
    max_model_len: int


@dataclass(frozen=True, slots=True)
class DeltaBatch:
    """Everything one engine step produced on one rank, plus that rank's load after the step."""

    dp_rank: int
    deltas: tuple[TokenDelta, ...]
    load: EngineLoad


@dataclass(frozen=True, slots=True)
class CacheFlushed:
    dp_rank: int
    freed_blocks: int


@dataclass(frozen=True, slots=True)
class WorkerFailed:
    dp_rank: int
    traceback: str


WorkerEvent = WorkerReady | DeltaBatch | CacheFlushed | WorkerFailed


@dataclass(frozen=True, slots=True)
class IpcAddresses:
    commands: tuple[str, ...]  # indexed by dp_rank
    events: str

    @staticmethod
    def under(directory: str, data_parallel_size: int) -> IpcAddresses:
        return IpcAddresses(
            commands=tuple(f"ipc://{directory}/cmd-{rank}" for rank in range(data_parallel_size)),
            events=f"ipc://{directory}/events",
        )

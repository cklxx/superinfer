"""Messages between `DeepInferEngine` (HTTP process) and its per-DP-rank engine workers.

Transport is ZMQ over ipc:// sockets: one PUSH socket per rank for commands, one shared PULL socket
for events. Messages are pickled dataclasses; they never carry deepinfer types.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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


class IpcTransport:
    """Own a private ZMQ context and its sockets; close without a linger hang."""

    def __init__(self, context: Any, commands: dict[int, Any], events: Any) -> None:
        self.context = context
        self.commands = commands
        self.events = events

    def close(self) -> None:
        for socket in (*self.commands.values(), self.events):
            socket.close(linger=0)
        self.context.term()


def open_frontend(addresses: IpcAddresses, ranks: tuple[int, ...]) -> IpcTransport:
    """Bind before spawning so workers can connect immediately (async HTTP side)."""
    import zmq
    import zmq.asyncio

    context = zmq.asyncio.Context()
    commands = {}
    events = context.socket(zmq.PULL)
    try:
        events.bind(addresses.events)
        for rank in ranks:
            socket = context.socket(zmq.PUSH)
            commands[rank] = socket
            socket.bind(addresses.commands[rank])
    except BaseException:
        IpcTransport(context, commands, events).close()
        raise
    return IpcTransport(context, commands, events)


def open_worker(addresses: IpcAddresses, dp_rank: int) -> IpcTransport:
    """Connect a synchronous worker; these sockets never cross process boundaries."""
    import zmq

    context = zmq.Context()
    commands = {dp_rank: context.socket(zmq.PULL)}
    events = context.socket(zmq.PUSH)
    try:
        commands[dp_rank].connect(addresses.commands[dp_rank])
        events.connect(addresses.events)
    except BaseException:
        IpcTransport(context, commands, events).close()
        raise
    return IpcTransport(context, commands, events)

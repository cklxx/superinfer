"""An Engine backed by healthy native HTTP instances or prefill/decode pairs."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

import httpx

from superinfer.balance.policy import InstanceLoad, InstancePolicy
from superinfer.disagg._lifecycle import seconds
from superinfer.engine.types import (
    EngineHealth, EngineInfo, EngineLoad, EngineRequest, EngineRole,
    FinishReason, HealthStatus, TokenDelta,
)
from superinfer.router.client import InstanceClient
from superinfer.observability import log_stage


@dataclass(frozen=True, slots=True)
class BackendPools:
    unified: tuple[str, ...] = ()
    prefill: tuple[str, ...] = ()
    decode: tuple[str, ...] = ()

    def validate(self) -> None:
        if bool(self.unified) == bool(self.prefill or self.decode) or bool(self.prefill) != bool(self.decode):
            raise ValueError("use a unified pool or both prefill and decode pools")
        urls = self.unified + self.prefill + self.decode
        if len(set(url.rstrip('/') for url in urls)) != len(urls):
            raise ValueError("backend URLs must be distinct across pools")
        for url in urls:
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
                raise ValueError("backend must be an HTTP(S) base URL")


@dataclass(slots=True)
class _RequestState:
    clients: tuple[InstanceClient, ...]
    finished: bool = False
    abort_event: asyncio.Event = field(default_factory=asyncio.Event)


class RouterEngine:
    def __init__(
        self,
        pools: BackendPools,
        prefill_policy: InstancePolicy,
        decode_policy: InstancePolicy,
        poll_interval_s: float,
        *,
        pd_room_timeout_s: float = 30.0,
        pd_cleanup_timeout_s: float = 1.0,
    ) -> None:
        pools.validate()
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        self._pools = pools
        self._prefill_policy = prefill_policy
        self._decode_policy = decode_policy
        self._poll_interval_s = poll_interval_s
        self._pd_room_timeout_s = seconds("pd_room_timeout_s", pd_room_timeout_s)
        self._pd_cleanup_timeout_s = seconds("pd_cleanup_timeout_s", pd_cleanup_timeout_s)
        self._clients = {url: InstanceClient(url, 30.0) for url in self.backends}
        self._snapshots: dict[str, tuple[EngineInfo, EngineLoad]] = {}
        self._active: dict[str, _RequestState] = {}
        self._info: EngineInfo | None = None
        self._status = HealthStatus.STARTING
        self._poll_task: asyncio.Task | None = None

    @property
    def info(self) -> EngineInfo:
        if self._info is None:
            raise RuntimeError("router has not discovered a backend yet")
        return self._info

    def _compatible(self, url: str, info: EngineInfo) -> None:
        expected = EngineRole.UNIFIED if self._pools.unified else (
            EngineRole.PREFILL if url in self._pools.prefill else EngineRole.DECODE)
        if info.role != expected:
            raise ValueError(f"backend {url} has role {info.role}, expected {expected}")
        if self._info and (info.model_id, info.model_family, info.block_size) != (
                self.info.model_id, self.info.model_family, self.info.block_size):
            raise ValueError(f"backend {url} disagrees on model or block size")

    async def _refresh(self, *, initial: bool = False) -> None:
        async def probe(url: str, client: InstanceClient):
            try:
                if not await client.healthy():
                    return url, None
                return url, await client.server_info()
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, httpx.HTTPError):
                return url, None
        for url, snapshot in await asyncio.gather(*(probe(url, client) for url, client in self._clients.items())):
            if snapshot is None:
                self._snapshots.pop(url, None)
                continue
            try:
                self._compatible(url, snapshot[0])
            except ValueError:
                self._snapshots.pop(url, None)
                if initial:
                    raise
                continue
            if self._info is None:
                self._info = replace(snapshot[0], engine="router", role=EngineRole.ROUTER, kv_transfer_endpoint=None)
            else:
                self._info = replace(self._info, max_model_len=min(self.info.max_model_len, snapshot[0].max_model_len))
            self._snapshots[url] = snapshot

    async def start(self) -> None:
        if self._poll_task is not None:
            return
        if self._status == HealthStatus.DRAINING:
            raise RuntimeError("router is shut down")
        try:
            await self._refresh(initial=True)
            self._status = HealthStatus.READY
            if self.health().status != HealthStatus.READY:
                raise RuntimeError("no healthy complete backend serving path")
        except BaseException:
            self._status = HealthStatus.FAILED
            await asyncio.gather(*(client.close() for client in self._clients.values()))
            raise
        self._poll_task = asyncio.create_task(self._poll())

    async def _poll(self) -> None:
        while True:
            await asyncio.sleep(self._poll_interval_s)
            await self._refresh()

    async def shutdown(self) -> None:
        if self._status == HealthStatus.DRAINING:
            return
        self._status = HealthStatus.DRAINING
        if self._poll_task is not None:
            self._poll_task.cancel()
            await asyncio.gather(self._poll_task, return_exceptions=True)
            self._poll_task = None
        await asyncio.gather(*(self.abort(request_id) for request_id in tuple(self._active)), return_exceptions=True)
        self._active.clear()
        await asyncio.gather(*(client.close() for client in self._clients.values()))

    def _choose(self, request: EngineRequest, pool: tuple[str, ...], policy: InstancePolicy) -> InstanceClient:
        candidates = []
        for url in pool:
            if url not in self._snapshots:
                continue
            load = self._snapshots[url][1]
            local_running = sum(any(client is self._clients[url] for client in state.clients)
                                for state in self._active.values() if not state.finished)
            candidates.append(InstanceLoad(url, replace(load, num_running=max(load.num_running, local_running))))
        if not candidates:
            raise RuntimeError("no healthy backend in serving pool")
        chosen = policy.choose(request, candidates)
        if chosen not in {candidate.url for candidate in candidates}:
            raise ValueError("policy selected an unavailable backend")
        return self._clients[chosen]

    @log_stage
    async def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        if request.disagg is not None:
            raise ValueError("a router cannot receive a disaggregation request")
        if request.request_id in self._active:
            raise ValueError(f"duplicate request_id {request.request_id!r}")
        if self.health().status != HealthStatus.READY:
            raise RuntimeError("router has no healthy serving path")
        if len(request.input_ids) >= self.info.max_model_len:
            yield TokenDelta(request.request_id, (), finish_reason=FinishReason.PROMPT_TOO_LONG,
                             prompt_tokens=len(request.input_ids))
            return
        if self._pools.unified:
            client = self._choose(request, self._pools.unified, self._decode_policy)
            clients = (client,)
            stream = client.generate(request)
        else:
            from superinfer.disagg.orchestrate import run_pd
            prefill = self._choose(request, self._pools.prefill, self._prefill_policy)
            decode = self._choose(request, self._pools.decode, self._decode_policy)
            clients = (prefill, decode)
            stream = run_pd(request, prefill, decode, room_timeout_s=self._pd_room_timeout_s, cleanup_timeout_s=self._pd_cleanup_timeout_s)
        state = _RequestState(clients)
        self._active[request.request_id] = state
        abort_wait = asyncio.create_task(state.abort_event.wait())
        pending = None
        first = True
        try:
            while True:
                pending = asyncio.create_task(anext(stream))
                await asyncio.wait((pending, abort_wait), return_when=asyncio.FIRST_COMPLETED)
                if state.abort_event.is_set():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                    pending = None
                    state.finished = True
                    yield TokenDelta(request.request_id, (), finish_reason=FinishReason.ABORT,
                                     prompt_tokens=len(request.input_ids) if first else 0)
                    return
                try:
                    delta = pending.result()
                except StopAsyncIteration:
                    raise RuntimeError("backend ended without a terminal delta") from None
                pending = None
                first = False
                state.finished = delta.finished
                yield delta
                if delta.finished:
                    return
        finally:
            abort_wait.cancel()
            if pending is not None:
                pending.cancel()
            await asyncio.gather(abort_wait, *([pending] if pending is not None else []), return_exceptions=True)
            try:
                await stream.aclose()
            finally:
                if not state.finished:
                    await asyncio.gather(*(client.abort(request.request_id) for client in clients), return_exceptions=True)
                self._active.pop(request.request_id, None)

    async def abort(self, request_id: str) -> bool:
        state = self._active.get(request_id)
        if state is None or state.finished:
            return False
        state.abort_event.set()
        await asyncio.gather(*(client.abort(request_id) for client in state.clients), return_exceptions=True)
        return True

    async def flush_cache(self) -> int:
        if any(not state.finished for state in self._active.values()):
            raise RuntimeError("cannot flush cache while requests are running")
        results = await asyncio.gather(*(client.flush_cache() for client in self._clients.values()))
        return sum(results)

    def health(self) -> EngineHealth:
        if self._status != HealthStatus.READY:
            return EngineHealth(self._status)
        available = self._snapshots.keys()
        ready = any(url in available for url in self._pools.unified) if self._pools.unified else (
            any(url in available for url in self._pools.prefill) and any(url in available for url in self._pools.decode))
        return EngineHealth(HealthStatus.READY if ready else HealthStatus.FAILED,
                            "" if ready else "no healthy complete backend serving path")

    def load(self) -> EngineLoad:
        loads = [snapshot[1] for snapshot in self._snapshots.values()]
        return EngineLoad(sum(load.num_running for load in loads), sum(load.num_waiting for load in loads),
                          sum(load.kv_blocks_used for load in loads), sum(load.kv_blocks_total for load in loads),
                          tuple(rank for load in loads for rank in load.per_dp_rank_running))

    @property
    def backends(self) -> Sequence[str]:
        return self._pools.unified + self._pools.prefill + self._pools.decode

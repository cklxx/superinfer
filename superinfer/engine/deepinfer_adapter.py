"""The only module in superinfer that imports `deepinfer`.

Process model (one instance = one DeepInfer engine group):

    HTTP process                        engine worker process, one per DP rank (spawned)
    ------------                        -----------------------------------------------
    DeepInferEngine  --SubmitBatch-->   run_engine_worker(): owns one `LLMEngine` (engine_rank=dp_rank)
                     <--DeltaBatch---     loop: drain commands -> add_request / abort_request
                                                has_unfinished_requests()  (DP all-reduce: collective)
                                                step() or flush_inflight_reqs()
                                                RequestOutput -> TokenDelta

All DP ranks of a DeepInfer group step in lockstep: `LLMEngine.has_unfinished_requests` all-reduces
over the DP group and MoE EP dispatch is collective, so a rank with no work still steps (placeholder
step) while any rank has work. Idle sleeping is therefore decided by the collective, never locally.

Every `deepinfer` import happens inside the worker process, after CUDA_VISIBLE_DEVICES is set,
following examples/_config.py:create_llm. Importing this module never imports torch.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import multiprocessing
import os
import shutil
import signal
import tempfile
import time
import traceback
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from superinfer.disagg.transfer import KVTransferBackend
from superinfer.engine.ipc import (
    AbortBatch,
    CacheFlushed,
    DeltaBatch,
    FlushCache,
    IpcAddresses,
    Shutdown,
    SubmitBatch,
    WorkerFailed,
    WorkerReady,
    open_frontend,
    open_worker,
)
from superinfer.engine.types import (
    EngineHealth,
    EngineInfo,
    EngineLoad,
    EngineRequest,
    EngineRole,
    FinishReason,
    HealthStatus,
    ParallelLayout,
    SamplingSpec,
    TokenDelta,
    TopLogprob,
)
from superinfer.models.tokenizer import Tokenizer
from superinfer.observability import LogSettings, ServingError, configure_logging, emit, instance_id, log_stage

if TYPE_CHECKING:
    from superinfer.balance.policy import DPRankPolicy


@dataclass(frozen=True, slots=True)
class DeepInferEngineConfig:
    """Everything needed to build `deepinfer.engine.arg_utils.EngineArgs` on each rank."""

    model_path: str  # local HF checkpoint directory (resolved before spawning)
    served_model_name: str
    model_family: str
    role: EngineRole
    parallel: ParallelLayout
    node_rank: int = 0
    max_model_len: int | None = None
    max_num_seqs: int = 256
    max_num_batched_tokens: int | None = None
    gpu_memory_utilization: float = 0.85
    chunked_prefill: bool = True
    lookahead_tokens: int = 0
    trust_remote_code: bool = True
    ipc_dir: str = "/tmp/superinfer"
    worker_start_timeout_s: float = 600.0
    profile: str | None = None
    force_unfused_attention: bool | None = None  # None uses the profile's choice, defaulting to True
    prefix_cache: bool = False
    draft_tokens: int = 5
    log_settings: LogSettings | None = None  # Embedded callers may keep their own logging sinks.


class DeepInferEngine:
    """`Engine` over a group of DeepInfer `LLMEngine` workers, one per local DP rank."""

    def __init__(
        self,
        config: DeepInferEngineConfig,
        dp_policy: DPRankPolicy,
        kv_transfer: KVTransferBackend | None,
    ) -> None:
        """`kv_transfer` is required for PREFILL and DECODE roles and must be None for UNIFIED."""
        if config.role == EngineRole.ROUTER:
            raise ValueError("DeepInfer does not implement the router role")
        if (config.role != EngineRole.UNIFIED) != (kv_transfer is not None):
            raise ValueError("kv_transfer is required only for PREFILL and DECODE roles")
        parallel = config.parallel
        if min(parallel.data_parallel_size, parallel.context_parallel_size, parallel.expert_parallel_size, parallel.num_nodes) < 1:
            raise ValueError("parallel sizes must be positive")
        if parallel.data_parallel_size % parallel.num_nodes:
            raise ValueError("DP ranks must divide evenly over nodes")
        if not 0 <= config.node_rank < parallel.num_nodes:
            raise ValueError("node_rank is outside the parallel layout")
        if parallel.data_parallel_size * parallel.context_parallel_size % parallel.expert_parallel_size:
            raise ValueError("DP * CP must be divisible by EP")
        if (
            isinstance(config.worker_start_timeout_s, bool)
            or not isinstance(config.worker_start_timeout_s, (int, float))
            or not math.isfinite(config.worker_start_timeout_s)
            or config.worker_start_timeout_s <= 0
        ):
            raise ValueError("worker_start_timeout_s must be positive and finite")
        if not isinstance(config.draft_tokens, int) or isinstance(config.draft_tokens, bool) or config.draft_tokens < 0:
            raise ValueError("draft_tokens must be a nonnegative integer")
        if config.force_unfused_attention is not None and not isinstance(config.force_unfused_attention, bool):
            raise ValueError("force_unfused_attention must be a boolean or None")
        if not isinstance(config.prefix_cache, bool):
            raise ValueError("prefix_cache must be a boolean")
        if config.log_settings is not None and not isinstance(config.log_settings, LogSettings):
            raise ValueError("log_settings must be a LogSettings object or None")
        self._config = config
        self._policy = dp_policy
        self._transfer = kv_transfer
        per_node = parallel.data_parallel_size // parallel.num_nodes
        self._ranks = tuple(range(config.node_rank * per_node, (config.node_rank + 1) * per_node))
        self._info = EngineInfo(
            engine="deepinfer",
            role=config.role,
            model_id=config.served_model_name,
            model_family=config.model_family,
            max_model_len=config.max_model_len or 0,
            block_size=0,
            parallel=parallel,
            kv_transfer_endpoint=kv_transfer.endpoint if config.role == EngineRole.PREFILL else None,
        )
        # Draft length is process-wide in DeepInfer (deepinfer/environ.py:129, default 5); the sampler
        # sizes its verification for it at construction (deepinfer/model_executor/layers/sampler.py:105).
        self._draft_tokens = config.draft_tokens
        self._health = EngineHealth(HealthStatus.STARTING)
        self._loads = {rank: EngineLoad(0, 0, 0, 0) for rank in self._ranks}
        self._pending: dict[str, tuple[int, asyncio.Queue]] = {}
        self._waiting_tokens: dict[str, int] = {}
        self._processes: dict[int, Any] = {}
        self._transport = None
        self._directory: str | None = None
        self._reader: asyncio.Task | None = None
        self._flush_lock = asyncio.Lock()
        self._flush_waiters: dict[int, asyncio.Future] = {}
        self._closed = False
        self._abort_waiters: dict[str, asyncio.Future] = {}

    @property
    def info(self) -> EngineInfo:
        return self._info

    async def start(self) -> None:
        from superinfer.models.registry import ModelFamily, spec_for

        if self._health.status == HealthStatus.READY:
            return
        if self._closed or self._processes:
            raise RuntimeError("DeepInfer engine cannot be restarted")
        spec = spec_for(ModelFamily(self._config.model_family))
        if spec.engine_architecture is None:
            raise ValueError(f"model family {spec.family} has no DeepInfer engine architecture")
        Path(self._config.ipc_dir).mkdir(parents=True, exist_ok=True)
        self._directory = tempfile.mkdtemp(prefix="di-", dir=self._config.ipc_dir)
        addresses = IpcAddresses.under(self._directory, self._config.parallel.data_parallel_size)
        try:
            self._transport = open_frontend(addresses, self._ranks)
            ctx = multiprocessing.get_context("spawn")
            for rank in self._ranks:
                process = ctx.Process(
                    target=_worker_entry,
                    args=(run_engine_worker, self._config, rank, addresses, self._transfer),
                    name=f"deepinfer-dp{rank}",
                )
                process.start()
                self._processes[rank] = process
            ready = {}
            async with asyncio.timeout(self._config.worker_start_timeout_s):
                while len(ready) != len(self._ranks):
                    if not await self._transport.events.poll(100):
                        self._check_processes()
                        continue
                    event = await self._transport.events.recv_pyobj()
                    if isinstance(event, WorkerFailed):
                        raise RuntimeError(event.traceback)
                    if not isinstance(event, WorkerReady) or event.dp_rank not in self._ranks:
                        raise RuntimeError(f"unexpected startup event: {event!r}")
                    if event.dp_rank in ready:
                        raise RuntimeError(f"duplicate WorkerReady for rank {event.dp_rank}")
                    ready[event.dp_rank] = event
            facts = {(e.block_size, e.max_model_len) for e in ready.values()}
            if len(facts) != 1 or any(min(e.block_size, e.max_model_len) <= 0 for e in ready.values()):
                raise RuntimeError("workers disagree about block size / context limit")
            block_size, max_model_len = facts.pop()
            self._info = replace(self._info, block_size=block_size, max_model_len=max_model_len)
            for rank, event in ready.items():
                self._loads[rank] = EngineLoad(0, 0, 0, event.num_gpu_blocks)
            self._health = EngineHealth(HealthStatus.READY)
            self._reader = asyncio.create_task(self._read_events())
        except BaseException as exc:
            self._fail(f"DeepInfer startup failed: {exc}")
            await self._cleanup()
            raise

    async def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._health.status != HealthStatus.FAILED:
            self._health = EngineHealth(HealthStatus.DRAINING)
        for waiter in self._abort_waiters.values():
            if not waiter.done():
                waiter.set_result(False)
        for request_id in tuple(self._pending):
            self._end_request(request_id, FinishReason.ABORT)
        for waiter in self._flush_waiters.values():
            if not waiter.done():
                waiter.set_exception(RuntimeError("engine shut down during cache flush"))
        if self._transport is not None:
            for rank in self._ranks:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self._send(rank, Shutdown()), 0.2)
        await self._cleanup()

    @log_stage
    async def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]:
        if self.health().status != HealthStatus.READY:
            raise RuntimeError(f"engine is not ready: {self._health.detail}")
        if request.disagg is not None and self._config.role not in (EngineRole.PREFILL, EngineRole.DECODE):
            raise ValueError("disagg requires a PREFILL or DECODE engine")
        if request.request_id in self._pending:
            raise ValueError(f"duplicate request_id {request.request_id!r}")
        if len(request.input_ids) >= self.info.max_model_len:
            yield TokenDelta(request.request_id, (), finish_reason=FinishReason.PROMPT_TOO_LONG, prompt_tokens=len(request.input_ids))
            return
        if not request.input_ids:
            raise ValueError("prompt must not be empty")
        if request.speculation is not None and request.speculation.draft_tokens != self._draft_tokens:
            raise ValueError(
                f"speculation.draft_tokens={request.speculation.draft_tokens} is unavailable: DeepInfer's draft "
                f"length is process-wide (DEEPINFER_USE_NEXTN_DECODE={self._draft_tokens}); omit speculation "
                "or restart the server with the wanted value"
            )
        # Use the frozen DPRankPolicy.choose(request, ranks) signature. Importing
        # this module does not instantiate or depend on a concrete D policy.
        from superinfer.balance.policy import RankLoad

        snapshots = tuple(
            RankLoad(
                dp_rank=rank,
                num_running=max(load.num_running, sum(r == rank for r, _ in self._pending.values())),
                num_waiting_tokens=sum(self._waiting_tokens.get(rid, 0) for rid, (r, _) in self._pending.items() if r == rank),
                kv_tokens=load.kv_blocks_used * self.info.block_size,
            )
            for rank, load in self._loads.items()
        )
        rank = self._policy.choose(request, snapshots)
        if rank not in self._ranks:
            raise ValueError(f"DP policy selected non-local rank {rank}")
        queue = asyncio.Queue()
        self._pending[request.request_id] = (rank, queue)
        self._waiting_tokens[request.request_id] = len(request.input_ids)
        finished = False
        try:
            await self._send(rank, SubmitBatch((request,)))
            while True:
                event = await queue.get()
                if isinstance(event, Exception):
                    raise event
                finished = event.finished
                yield event
                if finished:
                    return
        finally:
            pending = self._pending.get(request.request_id)
            if pending is not None and pending[1] is queue:
                if not finished:
                    await self.abort(request.request_id)
                pending = self._pending.get(request.request_id)
                if pending is not None and pending[1] is queue:
                    self._pending.pop(request.request_id)
                    self._waiting_tokens.pop(request.request_id, None)

    async def abort(self, request_id: str) -> bool:
        pending = self._pending.get(request_id)
        if pending is None:
            return False
        waiter = self._abort_waiters.get(request_id)
        if waiter is not None:
            return await asyncio.shield(waiter)
        waiter = asyncio.get_running_loop().create_future()
        self._abort_waiters[request_id] = waiter
        try:
            await self._send(pending[0], AbortBatch((request_id,)))
            # Wait for the synthetic worker ABORT delta, which acknowledges KV
            # release and carries a fresh load snapshot before abort() returns.
            return await asyncio.shield(waiter)
        finally:
            self._abort_waiters.pop(request_id, None)

    async def flush_cache(self) -> int:
        async with self._flush_lock:
            if self.health().status != HealthStatus.READY:
                raise RuntimeError("engine is not ready")
            loop = asyncio.get_running_loop()
            self._flush_waiters = {rank: loop.create_future() for rank in self._ranks}

            async def flush_all() -> int:
                for rank in self._ranks:
                    await self._send(rank, FlushCache())
                return sum(await asyncio.gather(*self._flush_waiters.values()))

            operation = asyncio.create_task(flush_all())
            try:
                return await asyncio.shield(operation)
            except asyncio.CancelledError:
                # There are no operation ids in CacheFlushed. Finish consuming
                # this round before another caller may acquire the flush lock.
                with contextlib.suppress(Exception):
                    await operation
                raise
            finally:
                self._flush_waiters = {}

    def health(self) -> EngineHealth:
        if self._health.status == HealthStatus.READY:
            try:
                self._check_processes()
            except RuntimeError as exc:
                self._fail(str(exc), "worker_exit")
        return self._health

    def load(self) -> EngineLoad:
        loads = tuple(self._loads.values())
        return EngineLoad(
            sum(v.num_running for v in loads),
            sum(v.num_waiting for v in loads),
            sum(v.kv_blocks_used for v in loads),
            sum(v.kv_blocks_total for v in loads),
            tuple(v.num_running for v in loads),
        )

    async def _send(self, rank: int, command: Any) -> None:
        if self._transport is None:
            raise RuntimeError("engine transport is closed")
        await self._transport.commands[rank].send_pyobj(command)

    def _check_processes(self) -> None:
        for rank, process in self._processes.items():
            if process.exitcode is not None:
                raise ServingError("worker_exit", f"DeepInfer worker rank {rank} exited with code {process.exitcode}")

    def _end_request(self, request_id: str, reason: FinishReason) -> None:
        pending = self._pending.pop(request_id, None)
        self._waiting_tokens.pop(request_id, None)
        if pending is not None:
            queue = pending[1]
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(TokenDelta(request_id, (), finish_reason=reason))

    def _fail(self, detail: str, code: str = "worker_error") -> None:
        self._health = EngineHealth(HealthStatus.FAILED, detail)
        for _, queue in self._pending.values():
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(ServingError(code, detail))
        self._pending.clear()
        self._waiting_tokens.clear()
        for waiter in self._abort_waiters.values():
            if not waiter.done():
                waiter.set_exception(ServingError(code, detail))
        for waiter in self._flush_waiters.values():
            if not waiter.done():
                waiter.set_exception(ServingError(code, detail))

    async def _read_events(self) -> None:
        try:
            while True:
                if not await self._transport.events.poll(50):
                    self._check_processes()
                    continue
                event = await self._transport.events.recv_pyobj()
                if isinstance(event, WorkerFailed):
                    raise ServingError("worker_error", event.traceback)
                if isinstance(event, DeltaBatch):
                    self._loads[event.dp_rank] = event.load
                    for delta in event.deltas:
                        pending = self._pending.get(delta.request_id)
                        if pending is not None and pending[0] == event.dp_rank:
                            self._waiting_tokens.pop(delta.request_id, None)
                            abort_waiter = self._abort_waiters.get(delta.request_id)
                            if abort_waiter is not None:
                                if delta.finish_reason == FinishReason.ABORT:
                                    self._end_request(delta.request_id, FinishReason.ABORT)
                                    if not abort_waiter.done():
                                        abort_waiter.set_result(True)
                                    continue
                                if delta.finished and not abort_waiter.done():
                                    abort_waiter.set_result(False)
                            pending[1].put_nowait(delta)
                            if delta.finished:
                                self._pending.pop(delta.request_id)
                elif isinstance(event, CacheFlushed):
                    waiter = self._flush_waiters.get(event.dp_rank)
                    if waiter is not None and not waiter.done():
                        waiter.set_result(event.freed_blocks)
                else:
                    raise RuntimeError(f"unexpected worker event: {event!r}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail(str(exc), exc.error_code if isinstance(exc, ServingError) else "worker_error")

    @staticmethod
    def _signal_worker(process: Any, sig: int) -> None:
        # A CP subprocess can still be loading weights when its DP driver fails.
        # Kill only a session created by our own entry point, including its children.
        with contextlib.suppress(ProcessLookupError):
            if os.getpgid(process.pid) == process.pid:
                os.killpg(process.pid, sig)
            else:
                os.kill(process.pid, sig)

    async def _cleanup(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader
            self._reader = None
        for process in self._processes.values():
            await asyncio.to_thread(process.join, 0.5)
            if process.is_alive():
                self._signal_worker(process, signal.SIGTERM)
                await asyncio.to_thread(process.join, 0.5)
            if process.is_alive():
                self._signal_worker(process, signal.SIGKILL)
                await asyncio.to_thread(process.join)
            process.close()
        self._processes.clear()
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        if self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
            self._directory = None


class _Tokenizer:
    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def __getattr__(self, name: str) -> Any:
        # Chat encoders may need apply_chat_template and the HF special-token map.
        return getattr(self._tokenizer, name)

    @property
    def vocab_size(self) -> int:
        return len(self._tokenizer)

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        eos = self._tokenizer.eos_token_id
        if eos is None:
            return ()
        return (eos,) if isinstance(eos, int) else tuple(eos)

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str:
        return self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False)

    def token_to_bytes(self, token_id: int) -> bytes:
        raw = self._tokenizer.convert_ids_to_tokens(token_id)
        if raw is None:
            raise ValueError(f"unknown token id {token_id}")
        if raw.startswith("<0x") and raw.endswith(">"):
            try:
                return bytes([int(raw[3:-1], 16)])
            except ValueError:
                pass
        decoder = getattr(self._tokenizer, "byte_decoder", None)
        if decoder is not None and all(c in decoder for c in raw):
            return bytes(decoder[c] for c in raw)
        # Fast ByteLevel tokenizers expose their decoder in tokenizer.json,
        # rather than the Python byte_decoder map.
        backend = getattr(self._tokenizer, "backend_tokenizer", None)
        if backend is not None and '"ByteLevel"' in backend.to_str():
            byte_values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
            codepoints = list(byte_values)
            for byte in range(256):
                if byte not in byte_values:
                    byte_values.append(byte)
                    codepoints.append(256 + len(codepoints) - 188)
            mapping = dict(zip(map(chr, codepoints), byte_values, strict=True))
            if all(c in mapping for c in raw):
                return bytes(mapping[c] for c in raw)
        if "▁" in raw:
            return raw.replace("▁", " ").encode("utf-8")
        return self.decode([token_id], skip_special_tokens=False).encode("utf-8")


def load_tokenizer(model_path: str, trust_remote_code: bool) -> Tokenizer:
    """Load the release tokenizer and wrap its byte/token interface without CUDA."""
    return _Tokenizer(_get_hf_tokenizer(model_path, trust_remote_code))


def _get_hf_tokenizer(model_path: str, trust_remote_code: bool) -> Any:
    get_hf_tokenizer = import_module("deepinfer.hugging_face.tokenizer").get_hf_tokenizer

    return get_hf_tokenizer(model_path, trust_remote_code=trust_remote_code)


# A private entry point carries the backend through spawn without changing the
# frozen public worker signature.
_worker_transfer: KVTransferBackend | None = None


def _worker_entry(
    worker: Any, config: DeepInferEngineConfig, dp_rank: int, addresses: IpcAddresses, transfer: KVTransferBackend | None
) -> None:
    global _worker_transfer
    os.setsid()
    _worker_transfer = transfer
    worker(config, dp_rank, addresses)


def _configure_devices(config: DeepInferEngineConfig, dp_rank: int) -> None:
    cp = config.parallel.context_parallel_size
    local_dp = config.parallel.data_parallel_size // config.parallel.num_nodes
    local_rank = dp_rank % local_dp
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        offset = int(os.environ.get("DEVICE_OFFSET", "0"))
        devices = [str(offset + i) for i in range(local_dp * cp)]
    else:
        devices = [d.strip() for d in visible.split(",") if d.strip()]
    selected = devices[local_rank * cp : (local_rank + 1) * cp]
    if len(selected) != cp:
        raise ValueError(f"rank {dp_rank} needs {cp} visible devices, got {devices}")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
    # The simple step loop requires synchronous outputs, not a deferred ZOS step.
    os.environ["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] = "0"
    # DeepInfer owns these process-wide switches; supply the explicit serving choice.
    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = str(config.draft_tokens)


def _force_unfused_attention() -> None:
    """Force the existing branch before any fused weight permutation runs.

    The descriptor overrides the assignment in V4AttentionBase.__init__, so both
    weight layout and execution agree. It affects only this worker process.
    """
    V4AttentionBase = import_module("deepinfer.model_executor.models.v4_modules.attn").V4AttentionBase

    V4AttentionBase.use_fused_norm_rope_attn_rope_cast = property(
        lambda self: False,
        lambda self, value: None,
    )


def _spawn_context_worker(*args: Any) -> None:
    expose_all_gpus_to_cuda_driver = import_module("deepinfer.worker.runtime_config").expose_all_gpus_to_cuda_driver

    expose_all_gpus_to_cuda_driver()
    # This target is installed only when the resolved config selects unfused attention.
    _force_unfused_attention()
    Worker = import_module("deepinfer.worker.worker").Worker

    Worker(*args)


@dataclass(frozen=True, slots=True)
class _ExecutionProfile:
    precision: str = "checkpoint"
    force_unfused_attention: bool = True


def _execution_profile(config: DeepInferEngineConfig) -> _ExecutionProfile:
    """An optional JSON profile keeps precision a deployment decision (D-18)."""
    path = config.profile
    data = json.loads(Path(path).read_text()) if path else {}
    if not isinstance(data, dict) or set(data) - {"precision", "force_unfused_attention"}:
        raise ValueError("profile accepts only precision and force_unfused_attention fields")
    profile = _ExecutionProfile(**data)
    if not isinstance(profile.force_unfused_attention, bool):
        raise ValueError("profile force_unfused_attention must be a boolean")
    if profile.precision != "checkpoint":
        raise RuntimeError(
            f"precision profile {profile.precision!r} is not built: H200 requires offline FP4 "
            "weight dequantization plus a non-FP4 KV allocation/kernel path; see docs/reports/group-C.md (D-18)"
        )
    if config.force_unfused_attention is not None:
        profile = replace(profile, force_unfused_attention=config.force_unfused_attention)
    return profile


def _make_native_engine(config: DeepInferEngineConfig, dp_rank: int) -> Any:
    profile = _execution_profile(config)
    if config.prefix_cache:
        raise RuntimeError(
            "prefix reuse is unavailable: DeepInfer's Python Sequence binding does not expose "
            "the block table/checkpoints required by PrefixIndex; see docs/CHANGE-REQUESTS.md (C-1)"
        )
    if config.role != EngineRole.UNIFIED:
        raise RuntimeError("DeepInfer PD requires the native KV layout and first-token metadata bridge (C-2)")
    llm_engine = import_module("deepinfer.engine.llm_engine")
    EngineArgs = import_module("deepinfer.engine.arg_utils").EngineArgs
    EngineType = import_module("deepinfer.engine.engine_type").EngineType

    if profile.force_unfused_attention:
        _force_unfused_attention()
        # CP subprocesses use spawn too: repeat the override before loading weights.
        llm_engine._spawn_worker = _spawn_context_worker
    role_types = {EngineRole.UNIFIED: EngineType.NORMAL, EngineRole.PREFILL: EngineType.PROMPT, EngineRole.DECODE: EngineType.COMPLETION}
    args = EngineArgs(
        model=config.model_path,
        served_model_name=config.served_model_name,
        trust_remote_code=config.trust_remote_code,
        max_model_len=config.max_model_len,
        data_parallel_size=config.parallel.data_parallel_size,
        expert_parallel_size=config.parallel.expert_parallel_size,
        context_parallel_size=config.parallel.context_parallel_size,
        engine_rank=dp_rank,
        max_num_seqs=config.max_num_seqs,
        max_num_batched_tokens=config.max_num_batched_tokens,
        gpu_memory_utilization=config.gpu_memory_utilization,
        chunked_prefill=config.chunked_prefill,
        lookahead_tokens=config.lookahead_tokens,
        engine_type=role_types[config.role],
    )
    return engine_class_for_role(config.role, _worker_transfer).from_engine_args(args)


def _collective_controls(engine: Any, stopping: bool, flush: bool) -> tuple[bool, bool]:
    if engine.parallel_config.data_parallel_size == 1:
        return stopping, flush
    torch = import_module("torch")
    dist = import_module("torch.distributed")
    PG = import_module("deepinfer.model_executor.parallel_utils.parallel_state").PG

    # Every rank calls this even when idle. A broadcast flush is performed only
    # once all ranks have received it; shutdown of any rank stops the group.
    flags = torch.tensor([int(stopping), int(not flush)], dtype=torch.int32)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=PG.cpu_data_parallel_group())
    return bool(flags[0]), not bool(flags[1])


def _worker_load(engine: Any) -> EngineLoad:
    running, _ = engine.scheduler.get_sum_prompt_len_running()
    waiting, _ = engine.scheduler.get_sum_prompt_len_waiting()
    total = engine.cache_config.num_gpu_blocks
    free = engine.scheduler.get_num_free_gpu_blocks()
    return EngineLoad(running, waiting, total - free, total)


def _worker_loop(config: DeepInferEngineConfig, dp_rank: int, transport: Any, engine: Any) -> None:
    import zmq

    commands = transport.commands[dp_rank]
    active: dict[str, EngineRequest] = {}
    seen: set[str] = set()
    stopping = False
    flush_pending = False
    transport.events.send_pyobj(
        WorkerReady(dp_rank, engine.cache_config.num_gpu_blocks, engine.cache_config.block_size, engine.model_config.max_model_len)
    )
    while True:
        while commands.poll(0):
            command = commands.recv_pyobj(flags=zmq.NOBLOCK)
            if isinstance(command, SubmitBatch):
                for request in command.requests:
                    if request.request_id in active:
                        raise ValueError(f"duplicate worker request {request.request_id!r}")
                    seq = engine.add_request(
                        user_id="superinfer",
                        request_id=request.request_id,
                        sampling_params=to_sampling_params(request.sampling),
                        prompt_token_ids=_prompt_array(request.input_ids),
                        multi_modal_data={"image_bytes": list(request.images)} if request.images else None,
                        arrival_time=request.arrival_time or None,
                        extra={"disagg": request.disagg} if request.disagg is not None else None,
                    )
                    if seq is None:
                        raise ValueError(f"DeepInfer rejected request {request.request_id!r}")
                    active[request.request_id] = request
            elif isinstance(command, AbortBatch):
                engine.abort_request(command.request_ids)
                aborted = tuple(
                    TokenDelta(request_id, (), finish_reason=FinishReason.ABORT)
                    for request_id in command.request_ids
                    if request_id in active
                )
                for request_id in command.request_ids:
                    active.pop(request_id, None)
                    seen.discard(request_id)
                if aborted:
                    transport.events.send_pyobj(DeltaBatch(dp_rank, aborted, _worker_load(engine)))
            elif isinstance(command, FlushCache):
                flush_pending = True
            elif isinstance(command, Shutdown):
                stopping = True
            else:
                raise ValueError(f"unknown worker command: {command!r}")
        stopping, flush_now = _collective_controls(engine, stopping, flush_pending)
        if stopping:
            engine.abort_request(tuple(active))
            engine.flush_inflight_reqs()
            return
        if flush_now:
            # No KV is retained by this release's Python adapter (D-11).
            transport.events.send_pyobj(CacheFlushed(dp_rank, 0))
            flush_pending = False
        # has_unfinished_requests is a DP collective, never substitute a local check.
        unfinished = engine.has_unfinished_requests()
        outputs = engine.step() if unfinished else engine.flush_inflight_reqs()
        deltas = []
        for raw in outputs:
            # step() returns uint64 pointers; clone before reading or stepping again.
            output = _clone_output(raw)
            request_id = output.request_id
            request = active.get(request_id)
            if request is None:
                continue
            delta = to_token_delta(output, request_id, request_id not in seen)
            if not request.sampling.return_logprobs:
                delta = replace(delta, logprobs=None, top_logprobs=None)
            elif not request.sampling.top_logprobs:
                delta = replace(delta, top_logprobs=None)
            seen.add(request_id)
            deltas.append(delta)
            if delta.finished:
                active.pop(request_id)
                seen.discard(request_id)
        if deltas:
            transport.events.send_pyobj(DeltaBatch(dp_rank, tuple(deltas), _worker_load(engine)))
        if not unfinished:
            time.sleep(0.001)


def run_engine_worker(config: DeepInferEngineConfig, dp_rank: int, addresses: IpcAddresses) -> None:
    """Configure devices before native imports, report failures, and step collectively."""
    # Spawn does not inherit logging handlers. The parent passes its settings explicitly.
    if config.log_settings is not None:
        configure_logging(config.log_settings)
    transport = open_worker(addresses, dp_rank)
    engine = None
    fields = dict(request_id=None, instance_id=instance_id("deepinfer", dp_rank),
                  engine="deepinfer", role=str(config.role), model_id=config.served_model_name,
                  dp_rank=dp_rank)
    try:
        _configure_devices(config, dp_rank)
        engine = _make_native_engine(config, dp_rank)
        # Existing initialization/ready boundary, before entering the device loop.
        emit("worker_ready", **fields)
        _worker_loop(config, dp_rank, transport, engine)
    except BaseException:
        emit("worker_failed", error_code="worker_error", **fields)
        transport.events.send_pyobj(WorkerFailed(dp_rank, traceback.format_exc()))
    finally:
        if engine is not None:
            engine.close()
        # Ensure WorkerFailed / the final event reaches the already-bound receiver.
        import zmq

        transport.events.setsockopt(zmq.LINGER, 1000)
        transport.events.close()
        transport.close()


def engine_class_for_role(role: EngineRole, kv_transfer: KVTransferBackend | None) -> type:
    LLMEngine = import_module("deepinfer.engine.llm_engine").LLMEngine

    if role == EngineRole.UNIFIED:
        if kv_transfer is not None:
            raise ValueError("UNIFIED must not have a KV transfer backend")
        return LLMEngine
    if role not in (EngineRole.PREFILL, EngineRole.DECODE) or kv_transfer is None:
        raise ValueError("PREFILL and DECODE require a KV transfer backend")

    class DisaggregatedEngine(LLMEngine):
        def init_pd_split(self) -> None:
            # The native driver does not publish KV pointers/block tables to Python.
            # Refuse real PD startup rather than run decode on uninitialized KV.
            raise RuntimeError(
                "DeepInfer PD is unavailable: device KV layout, Sequence block table, and "
                "decode first-token metadata are not exposed by the frozen bindings/backend; "
                "see docs/CHANGE-REQUESTS.md (C-2)"
            )

        # The KVLayout this engine registered with `kv_transfer`. init_pd_split sets it once the
        # native layout bridge (C-2) exists; until then PD startup refuses above.
        kv_layout: Any = None

        def _export(self, seq: Any, room: int) -> Any:
            from superinfer.disagg.transfer import KVExport

            if self.kv_layout is None:
                raise RuntimeError("PD_FINGERPRINT_REQUIRED: no native KV layout is registered (C-2)")
            return KVExport(
                room,
                seq.request_id,
                tuple(seq.block_table),
                seq.state_id if seq.state_id >= 0 else None,
                seq.num_cached_tokens,
                seq.last_output_token,
                self.kv_layout.fingerprint,
            )

        def _import(self, seq: Any, room: int) -> Any:
            from superinfer.disagg.transfer import KVImport

            return KVImport(room, seq.request_id, tuple(seq.block_table), seq.state_id if seq.state_id >= 0 else None)

        def pe_prepare_save_kvcache(self, scheduled: list[Any], finished: list[Any]) -> None:
            if scheduled or finished:
                raise RuntimeError("PD KV staging requires the native layout bridge (C-2)")

        def pe_do_save_kvcache(self, scheduled: list[Any], finished: list[Any]) -> None:
            self.pe_prepare_save_kvcache(scheduled, finished)

        def do_save_kvcache(self, scheduled: list[Any], finished: list[Any]) -> None:
            self.pe_prepare_save_kvcache(scheduled, finished)

        def send_processed_prompts(self) -> None:
            raise RuntimeError("PD publication requires the native layout bridge (C-2)")

        def finalize_seq(self, seq: Any) -> None:
            super().finalize_seq(seq)

    return DisaggregatedEngine


def _sampling_params_class() -> type:
    SamplingParams = import_module("deepinfer.sampling_params").SamplingParams

    return SamplingParams


def _prompt_array(ids: tuple[int, ...]) -> Any:
    import numpy as np

    return np.asarray(ids, dtype=np.int32)


def to_sampling_params(spec: SamplingSpec) -> Any:
    structured = spec.structured_output
    return _sampling_params_class()(
        max_tokens=spec.max_new_tokens,
        temperature=spec.temperature,
        top_p=spec.top_p,
        top_k=spec.top_k,
        ignore_eos=spec.ignore_eos,
        logprobs=spec.return_logprobs,
        top_logprobs=spec.top_logprobs,
        seq_seed=spec.seed,
        so_args={"schema_type": structured.kind.value, "schema": structured.schema} if structured else None,
    )


def _clone_output(output: Any) -> Any:
    if hasattr(output, "token_id"):
        return output
    RequestOutput = import_module("deepinfer._C.engine").RequestOutput

    return RequestOutput.clone(int(output))


def to_token_delta(request_output: Any, request_id: str, first: bool) -> TokenDelta:
    """Copy native data into immutable Python values before its pool is recycled."""
    output = _clone_output(request_output)
    token_id = int(output.token_id)
    tokens = (token_id,) if token_id >= 0 else ()
    logprob = getattr(output, "token_logprobs", None)
    ids = tuple(int(t) for t in getattr(output, "top_token_ids", ()))
    probs = tuple(float(p) for p in getattr(output, "top_logprobs", ()))
    if len(ids) != len(probs):
        raise ValueError("native top_token_ids and top_logprobs have different lengths")
    # draft_tok/accept_tok sit on the last output of a step and count the bonus token too
    # (csrc/engine/outputs.hpp:215); every other output of the step carries the default 0.
    drafted = max(int(getattr(output, "draft_tok", 0)) - 1, 0)
    accepted = max(int(getattr(output, "accept_tok", 0)) - 1, 0)
    return TokenDelta(
        request_id=request_id,
        token_ids=tokens,
        logprobs=(float(logprob),) if tokens and logprob is not None else None,
        top_logprobs=(tuple(TopLogprob(t, p) for t, p in zip(ids, probs, strict=True)),) if tokens and ids else None,
        finish_reason=to_finish_reason(output.finish_reason) if output.finished else None,
        prompt_tokens=int(output.prompt_len) if first else 0,
        cached_tokens=int(getattr(output, "cached_tokens", 0)) if first else 0,
        drafted_tokens=drafted,
        accepted_tokens=accepted,
    )


def to_finish_reason(deepinfer_reason: str) -> FinishReason:
    mapping = {
        "stop": FinishReason.STOP,
        "length": FinishReason.LENGTH,
        "abort": FinishReason.ABORT,
        "prompt_length_exceeded": FinishReason.PROMPT_TOO_LONG,
        "insufficient_system_resource": FinishReason.OUT_OF_RESOURCES,
        "xgrammar runtime errors or timeout": FinishReason.GRAMMAR_ERROR,
        "ve_error": FinishReason.VISION_ERROR,
    }
    try:
        return mapping[deepinfer_reason]
    except KeyError:
        raise ValueError(f"unknown DeepInfer finish reason {deepinfer_reason!r}") from None

"""DeepSeek-V4.1 device backend for MPK: the V41BUILD graph, bound to a runtime, fed by one loader.

The builder lives at `superinfer/mpk/builders/deepseek_v4_1.py` (worker V41BUILD) and supplies
`build_v41_graph` (the GraphPlan). `bind_runtime` comes from `superinfer/mpk/builders/bind.py`
(I-1 in docs/mpk-v41-run.md §10): an adapter chosen through `superinfer.mpk.port` (I-8: an adapter serving CUDA
on a CUDA device, an adapter without an accelerator otherwise, never across the two). The
checkpoint is mapped onto the plan by `superinfer/mpk/builders/weights.py` (I-2). A missing
builder is a one-line _MPKUnavailable; nothing falls back. The runner interface this module calls:

    runner = bind_runtime(plan, device=int, max_batch_size=int, max_model_len=int, weights=pmap, config=dict)
    runner.load_weight(name, dtype, shape, data: memoryview) -> None   # the one copy, to the device
    runner.prefill(slot, input_ids) -> logits row                        # [vocab]
    runner.decode(slots, token_ids, positions) -> logits rows            # aligned with slots
    runner.free(slot) -> None
    runner.close() -> None

Runner calls are synchronous; they run one at a time in a worker thread so the event
loop never blocks and a cancelled batch still finishes before its slot is freed.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, TypeVar

from superinfer.engine._safetensors import LoadReport, load_checkpoint, shard_paths
from superinfer.engine.mpk import MPKEngineConfig, _MPKUnavailable, RequestState, _Unsupported
from superinfer.engine.types import EngineRequest
from superinfer.observability import emit

BUILDER_MODULE = "superinfer.mpk.builders.deepseek_v4_1"
_REPO = Path(__file__).resolve().parents[2]
_BUILDER_FILE = "superinfer/mpk/builders/deepseek_v4_1.py"
_WEIGHTS_FILE = "superinfer/mpk/builders/weights.py"

_T = TypeVar("_T")


def require_builder() -> ModuleType:
    """The V41BUILD builder module, or _MPKUnavailable in one line."""
    if str(_REPO) not in sys.path:
        sys.path.append(str(_REPO))
    try:
        builder = importlib.import_module(BUILDER_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name is None or not BUILDER_MODULE.startswith(exc.name):
            raise
        raise _MPKUnavailable(
            f"MPK V4.1: V41BUILD builder absent ({_BUILDER_FILE} not importable); no verified "
            "MPK model adapter for deepseek_v4_1, refusing to fall back"
        ) from None
    if not callable(getattr(builder, "build_v41_graph", None)):
        raise _MPKUnavailable(f"MPK V4.1: V41BUILD builder has no build_v41_graph() ({_BUILDER_FILE})")
    return builder


def require_bind() -> Callable[..., Any]:
    """`bind_runtime` from superinfer.mpk.builders.bind, looked up at call time."""
    from superinfer.mpk.builders import bind

    return bind.bind_runtime


def map_checkpoint(config: MPKEngineConfig, builder: ModuleType) -> tuple[Any, Any]:
    """Steps 2-5 of I-2: the plan and its ParameterMap, or _MPKUnavailable in one line.

    Runs in `_preflight` (before the tokenizer and server load) and again in `start`; it reads shard headers only.
    """
    root = Path(config.model_path)
    try:
        from superinfer.mpk.builders import weights  # MPKWEIGHT (I-2)
    except ImportError as exc:
        raise _MPKUnavailable(f"MPK V4.1: checkpoint mapper absent ({_WEIGHTS_FILE} not importable: "
                              f"{exc}); refusing to bind an unmapped plan") from None
    # The plan's context (seq_len + max_new) is max_model_len: prompt and output share it.
    plan = builder.build_v41_graph(
        json.loads((root / "config.json").read_text()), batch=config.max_batch_size,
        seq_len=max(config.max_model_len - 1, 1), max_new=1, device="cuda",
        drop_engram_layers=config.drop_engram_layers,
    )
    try:
        # the release's FP8/FP4 matrices stay packed; a tensor that cannot is refused by name, never widened
        pmap = weights.map_parameters(weights.open_checkpoint(root), plan, packed_weights=True)
    except weights.CheckpointError as exc:  # absent shard, unmapped op, dtype mismatch, packed refusal: one line
        raise _MPKUnavailable(f"MPK V4.1: {exc}") from exc
    if pmap.unmapped_ops:
        raise _MPKUnavailable(f"MPK V4.1: {len(pmap.unmapped_ops)} plan ops have no checkpoint tensor "
                              f"(first: {', '.join(pmap.unmapped_ops[:3])})")
    return plan, pmap


class V41Backend:
    """Batch device backend: one prefill per new row, one decode call for the rest."""

    def __init__(self, config: MPKEngineConfig) -> None:
        self._config = config
        self._runner: Any = None
        self._slots: dict[str, int] = {}
        self._free = list(range(config.max_batch_size))
        self._lock = asyncio.Lock()
        self._last: asyncio.Future | None = None
        self.load_report: LoadReport | None = None

    async def _device(self, call: Callable[[], _T]) -> _T:
        # Serialize runner calls; a caller cancelled mid-call does not stop the thread,
        # so the next call waits for it.
        async with self._lock:
            if self._last is not None:
                await asyncio.wait([self._last])
            self._last = asyncio.ensure_future(asyncio.to_thread(call))
        return await asyncio.shield(self._last)

    async def start(self) -> None:
        root = Path(self._config.model_path)
        shard_paths(root)
        builder = require_builder()
        bind_runtime = require_bind()

        def build() -> LoadReport:
            from superinfer.mpk.builders.shard import ShardError

            plan, pmap = map_checkpoint(self._config, builder)
            try:
                self._runner = bind_runtime(
                    plan, device=self._config.device, max_batch_size=self._config.max_batch_size,
                    max_model_len=self._config.max_model_len, weights=pmap,
                    config=json.loads((root / "config.json").read_text()), world=self._config.ranks,
                )
            except (NotImplementedError, RuntimeError, ShardError) as exc:  # no runtime here, or one that refuses this plan
                raise _MPKUnavailable(f"MPK V4.1: {exc}") from exc
            metrics = self._runner.metrics()
            emit("mpk_runtime_bound", runtime=metrics["runtime"], device=metrics["device"],
                 excluded_engram_layers=plan.dropped_engram_layers,
                 plan_ops=metrics["plan_ops"], plan_param_bytes=plan.param_bytes,
                 resident_param_bytes=pmap.resident_bytes(), packed_tensors=len(pmap.packed),
                 kernels={row["op"]: row["kernel"] for row in metrics["kernels"]})
            return load_checkpoint(root, self._runner.load_weight)

        self.load_report = await self._device(build)
        report = self.load_report
        emit("mpk_weights_loaded", shards=report.shards, tensors=report.tensors,
             bytes_read=report.bytes_read, seconds=round(report.seconds, 3))

    def metrics(self) -> dict[str, Any] | None:
        """The bound runtime's metrics (I-3), None before start."""
        return None if self._runner is None else self._runner.metrics()

    async def shutdown(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            await self._device(runner.close)

    async def submit(self, request: EngineRequest) -> None:
        if not request.input_ids:
            raise _Unsupported("MPK V4.1 prefill needs a nonempty prompt")
        vocab = self._runner.vocab
        outside = next((t for t in request.input_ids if not 0 <= t < vocab), None)
        if outside is not None:  # an embedding row that does not exist; refused before it reaches the runtime
            raise _Unsupported(f"MPK V4.1: token id {outside} is outside the model's vocab of {vocab}")
        if not self._free:
            raise RuntimeError("MPK V4.1 has no free batch slot; admission exceeded max_batch_size")
        self._slots[request.request_id] = self._free.pop(0)

    async def execute_step(self, batch: list[RequestState]) -> list[Any]:
        runner = self._runner
        slots = [self._slots[state.request.request_id] for state in batch]

        def run() -> list[Any]:
            rows: list[Any] = [None] * len(batch)
            decode = []
            for index, state in enumerate(batch):
                if state.token_ids:
                    decode.append(index)
                else:
                    rows[index] = runner.prefill(slots[index], state.request.input_ids)
            if decode:
                logits = runner.decode(
                    [slots[i] for i in decode],
                    [batch[i].token_ids[-1] for i in decode],
                    [batch[i].prompt_tokens + len(batch[i].token_ids) - 1 for i in decode],
                )
                for index, row in zip(decode, logits, strict=True):
                    rows[index] = row
            return rows

        return await self._device(run)

    async def release(self, request_id: str) -> None:
        slot = self._slots.pop(request_id, None)
        if slot is None:
            return
        runner = self._runner
        if runner is not None:
            await self._device(lambda: runner.free(slot))
        self._free.append(slot)

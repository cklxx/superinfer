"""Bind a V4.1 `GraphPlan` to the adapter that runs it, found through the port (I-1, I-8, docs/mpk-v41-run.md §10).

    runtime = bind_runtime(plan, device="auto", max_batch_size=1, max_model_len=4096, weights=pmap, config=cfg)
    runtime.load_weight(name, dtype, shape, data)       # one copy to the device (or host)
    runtime.prefill(slot, input_ids) -> row[vocab]      # float32 logits
    runtime.decode(slots, token_ids, positions) -> rows # aligned with slots
    runtime.free(slot); runtime.close()
    runtime.run_decode(token_ids) -> token_ids          # greedy, one decode over slots 0..n-1
    runtime.metrics() -> dict                           # runtime, device, plan_ops, steps, peak_hbm_bytes, kernels

`shard` (a `builders.shard.PlanShard`) and `link` (its `send(tensors)` / `receive()` to the next and previous rank)
bind one pipeline rank: `plan` is then the shard's plan. Only a CPU adapter whose binder sets `runs_shards` takes one;
any other refuses with RuntimeError rather than run a slice of the model as if it were all of it, and a forced adapter
refuses before its availability is checked, since no machine would let it run one.

`world=N` (N > 1) binds the (N, N, N) tensor- and expert-parallel cut of `plan` (`builders.tp_shard`) in this process:
only an adapter whose binder sets `runs_tp_world` takes it (the CPU adapter's `CPUGroupRuntime`). Any other refuses
by name, in the same order as a shard: a device adapter runs one rank of the cut per process (one NVSHMEM PE each),
which is a multi-process launch, not a bind.

`device="auto"` (or a CUDA index) asks `superinfer.mpk.port.select` (I-8): with a CUDA device visible, the first
adapter serving CUDA that can run here, and a refusal naming every reason when none can, never an adapter without an
accelerator; with no CUDA device, the first adapter without an accelerator that can run here. `device="<adapter name>"`
or SUPERINFER_MPK_RUNTIME=<adapter name> forces that adapter, `device="cuda[:N]"` forces an adapter serving CUDA; a
forced adapter that cannot start raises and never falls back. `config` (the checkpoint's config.json) reaches the
adapter; the CPU adapter reads its norms, RoPE and routing from it.

Importing this module imports neither torch nor any adapter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from superinfer.mpk import port

RUNTIME_ENV = port.RUNTIME_ENV


class BoundRuntime(ABC):
    """The runner `_mpk_v41.V41Backend` calls. Slots are batch rows; the runtime counts each row's tokens."""

    name = "unbound"
    device = "cpu"

    def __init__(self, plan: Any, *, max_batch_size: int, max_model_len: int, weights: Any = None) -> None:
        self.plan = plan
        self.max_batch_size = max_batch_size
        self.max_model_len = max_model_len
        self.weights = weights  # ParameterMap (I-2) or None: then every name is accepted
        self.vocab = plan.derived["vocab_size"][0]
        self._positions: dict[int, int] = {}  # slot -> tokens seen
        self._steps = 0

    # -- the subclass hooks --------------------------------------------------------------------------
    @abstractmethod
    def _logits(self, tokens: Sequence[int], positions: Sequence[int]) -> Any:
        """[rows, vocab] float32 logits of the token after each (token, position)."""

    def _upload(self, name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:  # noqa: B027
        """Copy one checkpoint tensor to the device; a runtime without a device keeps nothing."""

    def peak_hbm_bytes(self) -> int | None:
        return None

    # -- the runner protocol ---------------------------------------------------------------------------
    def load_weight(self, name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
        if self.weights is not None and name not in self.weights.entries:
            if name in self.weights.unused_tensors:  # streamed by the loader, used by no plan op (attn_sink, hc_* if hc=False)
                return
            raise KeyError(f"bound runtime: checkpoint tensor {name} is not in the parameter map")
        self._upload(name, dtype, tuple(shape), data)

    def prefill(self, slot: int, input_ids: Sequence[int]) -> Any:
        if not 0 <= slot < self.max_batch_size or slot in self._positions:
            raise RuntimeError(f"bound runtime: prefill slot {slot} is unavailable")
        if not input_ids:
            raise RuntimeError(f"bound runtime: prefill slot {slot} has an empty prompt")
        self._positions[slot] = len(input_ids)
        self._steps += 1
        return self._logits([int(input_ids[-1])], [len(input_ids) - 1])[0]

    def decode(self, slots: Sequence[int], token_ids: Sequence[int], positions: Sequence[int]) -> Any:
        if not len(slots) == len(token_ids) == len(positions):
            raise RuntimeError("bound runtime: decode inputs have mismatched row counts")
        for slot in slots:
            if slot not in self._positions:
                raise RuntimeError(f"bound runtime: decode slot {slot} has no prompt")
        rows = self._logits([int(t) for t in token_ids], [int(p) for p in positions])
        for slot in slots:
            self._positions[slot] += 1
        self._steps += 1
        return rows

    def run_decode(self, token_ids: list[int]) -> list[int]:
        """Greedy argmax of one decode over slots 0..n-1; a slot not yet seen starts at position 0."""
        slots = list(range(len(token_ids)))
        for slot in slots:
            self._positions.setdefault(slot, 0)
        rows = self.decode(slots, token_ids, [self._positions[slot] for slot in slots])
        return [int(row.argmax()) for row in rows]

    def free(self, slot: int) -> None:
        self._positions.pop(slot, None)

    def close(self) -> None:
        self._positions.clear()

    def metrics(self) -> dict[str, Any]:
        launches: dict[str, dict[str, Any]] = {}
        for op in self.plan.ops:
            row = launches.setdefault(op.name, {"op": op.name, "role": op.stage, "kernel": op.kernel,
                                                "launches": 0, "total_us": None})
            row["launches"] += op.repeat * self._steps
        return {"runtime": self.name, "device": self.device, "plan_ops": len(self.plan.ops), "steps": self._steps,
                "peak_hbm_bytes": self.peak_hbm_bytes(), "kernels": list(launches.values())}


def _refuse_shard(binder: port.RuntimeBinder, shard: Any) -> None:
    if binder.accelerators:
        raise RuntimeError(
            f"bind_runtime: --mpk-pipeline-ranks is a CPU-only pipeline tool; pipeline sharding is refused for the "
            f"device path ({binder.name}, rank {shard.rank} of {shard.ranks})")
    if not getattr(binder, "runs_shards", False):
        raise RuntimeError(
            f"bind_runtime: the {binder.name} adapter cannot run a plan shard (rank {shard.rank} of "
            f"{shard.ranks}): it has no way to receive the stream from the rank before it or send it on")


def _refuse_world(binder: port.RuntimeBinder, world: int, rank: int | None = None) -> None:
    if (not getattr(binder, "runs_tp_world", False)
            or (getattr(binder, "requires_tp_rank", False) and rank is None)):
        raise RuntimeError(
            f"bind_runtime: the {binder.name} adapter cannot run the ({world}, {world}, {world}) cut in one process: "
            f"each of its ranks is one process with one NVSHMEM PE (docs/reports/8card-design.md task 9)")


def bind_runtime(plan: Any, *, device: int | str = "auto", max_batch_size: int, max_model_len: int,
                 runtime_root: Path | None = None, weights: Any = None, config: Any = None, shard: Any = None,
                 link: Any = None, world: int = 1, rank: int | None = None, host_tables: Any = None,
                 extra_meta: Any = None) -> port.Runtime:
    """A runtime for `plan`. `device`: "auto", a CUDA index (auto on it), an adapter name, "cuda[:N]".
    `config` is the checkpoint's config.json, passed through to the adapter's `bind`; `shard`/`link` bind one rank;
    `world` > 1 binds the (world, world, world) cut. An adapter with `requires_tp_rank` needs the
    process's explicit `rank`; otherwise it runs all ranks in this process. `host_tables` (Engram layer ->
    `engram_host.map_host_tables`' HostTable) and `extra_meta` (meta tensors, e.g. the Engram lut
    `engram_token_table` from `engram_host.token_table`) reach the adapter's `bind` when given."""
    if rank is not None and not 0 <= rank < world:
        raise ValueError(f"bind_runtime: rank {rank} must be in [0, {world})")
    if world > 1 and shard is not None:
        raise ValueError("bind_runtime: a pipeline shard and a tensor-parallel world are exclusive")
    index = 0
    accelerator = None
    if isinstance(device, int) and not isinstance(device, bool):
        device, index = "auto", device
    elif isinstance(device, str) and device.startswith("cuda"):
        device, accelerator, index = "auto", "cuda", int(device.partition(":")[2] or 0)
    forced = port.forced_name()
    if forced:
        device, accelerator = forced, None
    if not isinstance(device, str):
        raise ValueError(f"bind_runtime: device={device!r}; expected auto, an adapter name, cuda[:N] or an index")
    options = {} if runtime_root is None else {"runtime_root": Path(runtime_root)}
    if shard is not None and device in port.adapter_names():
        _refuse_shard(port.adapters()[device], shard)
    if world > 1 and device in port.adapter_names():
        _refuse_world(port.adapters()[device], world, rank)
    try:
        binder = port.select(None if device == "auto" else device, accelerator=accelerator, **options)
    except ValueError as exc:
        raise ValueError(f"bind_runtime: device={device!r}; expected auto, an adapter name, cuda[:N] or an index "
                         f"({exc})") from None
    if shard is not None:
        _refuse_shard(binder, shard)
        options.update(shard=shard, link=link)
    if world > 1:
        _refuse_world(binder, world, rank)
        options.update(world=world)
        if rank is not None:
            options.update(rank=rank)
    options.update({k: v for k, v in (("host_tables", host_tables), ("extra_meta", extra_meta)) if v is not None})
    return binder.bind(plan, index=index, max_batch_size=max_batch_size, max_model_len=max_model_len,
                       weights=weights, config=config, **options)

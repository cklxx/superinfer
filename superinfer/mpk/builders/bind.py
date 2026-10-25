"""Bind a V4.1 `GraphPlan` to something that runs it: a device adapter found through the port, or a fake (I-1,
docs/mpk-v41-run.md §10).

    runtime = bind_runtime(plan, device="auto", max_batch_size=1, max_model_len=4096)
    runtime.load_weight(name, dtype, shape, data)       # one copy to the device
    runtime.prefill(slot, input_ids) -> row[vocab]      # float32 logits
    runtime.decode(slots, token_ids, positions) -> rows # aligned with slots
    runtime.free(slot); runtime.close()
    runtime.run_decode(token_ids) -> token_ids          # greedy, one decode over slots 0..n-1
    runtime.metrics() -> dict                           # runtime, device, plan_ops, steps, peak_hbm_bytes, kernels

`device="auto"` (or a CUDA index) picks the first adapter under `superinfer.mpk.adapters` that can run here
(`superinfer.mpk.port.select`); otherwise FakeRuntime. `device="<adapter name>"` or SUPERINFER_MPK_RUNTIME=<adapter
name> forces that adapter, `device="cuda[:N]"` forces an adapter serving CUDA; a forced adapter that cannot start raises
and never falls back. `device="fake"` or SUPERINFER_MPK_RUNTIME=fake forces FakeRuntime.

FakeRuntime touches no device. Its logits peak at (digest(plan, seed) + 31 * token + position) mod vocab,
so the serving path runs on CPU with ids predictable from the input. Its timings are CPU wall clock.

Importing this module imports neither torch nor any adapter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from superinfer.mpk import port

RUNTIME_ENV = port.RUNTIME_ENV
_FAKE = "fake"
_MASK = (1 << 61) - 1  # a Mersenne prime keeps the digest exact in Python ints


def _plan_digest(plan: Any, seed: int) -> int:
    """Fold every op's name and input/output/weight shapes into one integer."""
    h = (seed * 0x9E3779B97F4A7C15 + 1) % _MASK
    for op in plan.ops:
        for part in (op.name, *(dim for shapes in (op.inputs, op.outputs, op.weights)
                                for shape in shapes.values() for dim in shape)):
            value = part if isinstance(part, int) else int.from_bytes(part.encode()[:8], "little")
            h = (h * 1_000_003 + value) % _MASK
    return h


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
            if name in self.weights.unused_tensors:  # streamed by the loader, used by no plan op (hc_*, attn_sink, ...)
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


class FakeRuntime(BoundRuntime):
    """No device: deterministic in (seed, input token, position); vocab and shapes from the plan."""

    name = "fake"

    def __init__(self, plan: Any, *, seed: int = 0, **kw: Any) -> None:
        super().__init__(plan, **kw)
        self.seed = seed
        self._digest = _plan_digest(plan, seed)

    def _logits(self, tokens: Sequence[int], positions: Sequence[int]) -> np.ndarray:
        rows = np.zeros((len(tokens), self.vocab), dtype=np.float32)
        for i, (token, position) in enumerate(zip(tokens, positions, strict=True)):
            rows[i, (self._digest + 31 * token + position) % self.vocab] = 1.0
        return rows


def bind_runtime(plan: Any, *, device: int | str = "auto", max_batch_size: int, max_model_len: int,
                 runtime_root: Path | None = None, weights: Any = None, seed: int = 0) -> port.Runtime:
    """A runtime for `plan`. `device`: "auto", a CUDA index (auto on it), "fake", an adapter name, "cuda[:N]"."""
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
        raise ValueError(f"bind_runtime: device={device!r}; expected auto, fake, an adapter name, cuda[:N] or an index")
    kw = {"max_batch_size": max_batch_size, "max_model_len": max_model_len, "weights": weights}
    if device != _FAKE:
        options = {} if runtime_root is None else {"runtime_root": Path(runtime_root)}
        try:
            binder = port.select(None if device == "auto" else device, accelerator=accelerator, **options)
        except ValueError as exc:
            raise ValueError(f"bind_runtime: device={device!r}; expected auto, fake, an adapter name, cuda[:N] or an "
                             f"index ({exc})") from None
        if binder is not None:
            return binder.bind(plan, index=index, **options, **kw)
    return FakeRuntime(plan, seed=seed, **kw)

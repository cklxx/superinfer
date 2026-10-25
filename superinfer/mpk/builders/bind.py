"""Bind a V4.1 `GraphPlan` to something that runs it: the copied Mirage runtime, or a fake (I-1, docs/mpk-v41-run.md §10).

    runtime = bind_runtime(plan, device="auto", max_batch_size=1, max_model_len=4096)
    runtime.load_weight(name, dtype, shape, data)       # one copy to the device
    runtime.prefill(slot, input_ids) -> row[vocab]      # float32 logits
    runtime.decode(slots, token_ids, positions) -> rows # aligned with slots
    runtime.free(slot); runtime.close()
    runtime.run_decode(token_ids) -> token_ids          # greedy, one decode over slots 0..n-1
    runtime.metrics() -> dict                           # runtime, device, plan_ops, steps, peak_hbm_bytes, kernels

`device="auto"` (or a CUDA index) picks MirageRuntime only when torch sees a CUDA device and
`superinfer.mpk.runtime` imports its native core; otherwise FakeRuntime. SUPERINFER_MPK_RUNTIME=fake|mirage
forces one; a forced mirage that cannot start raises and never falls back.

FakeRuntime touches no device. Its logits peak at (digest(plan, seed) + 31 * token + position) mod vocab,
so the serving path runs on CPU with ids predictable from the input. Its timings are CPU wall clock.

Importing this module imports neither torch nor Mirage.
"""

from __future__ import annotations

import importlib
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

RUNTIME_ENV = "SUPERINFER_MPK_RUNTIME"
HBM_FRACTION = 0.85
_MIRAGE_MODULE = "superinfer.mpk.runtime.persistent_kernel"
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


class MirageRuntime(BoundRuntime):
    """The copied Mirage runtime (`superinfer/mpk/runtime`) on one CUDA device, wired by `wire.wire_plan`.

    GPU-ONLY, unverified: written without a device. Refuses, in one line and before any weight is read,
    a plan whose parameters exceed 0.85 x the device's memory, a batch other than 1, then every plan op
    `wire.REGISTRARS` has no registration function for. Uploads each checkpoint tensor once; the first
    prefill fuses them into plan weights and compiles the PersistentKernel. The graph ends in argmax, so
    a logits row is one-hot at the device's token. The node command is in docs/mpk-v41-run.md.
    """

    name = "mirage"

    def __init__(self, plan: Any, *, cuda_index: int, runtime_root: Path, **kw: Any) -> None:
        super().__init__(plan, **kw)
        import torch

        from superinfer.mpk.builders import wire

        self._torch = torch
        self._wire = wire
        self.device = f"cuda:{cuda_index}"
        self.runtime_root = runtime_root
        self._kernels = importlib.import_module(_MIRAGE_MODULE)
        total = torch.cuda.get_device_properties(cuda_index).total_memory
        if plan.param_bytes > HBM_FRACTION * total:
            raise RuntimeError(
                f"Mirage runtime: plan parameters {plan.param_bytes / 1e9:.2f} GB exceed {HBM_FRACTION} x "
                f"{self.device} memory {total / 1e9:.2f} GB; one device cannot hold this plan")
        if self.max_batch_size != 1:
            raise RuntimeError(f"Mirage runtime: max_batch_size {self.max_batch_size}; the wired SM90 plan runs "
                               "one request (rmsnorm_hopper asserts batch 1)")
        unwired = wire.unwired_kinds(plan)
        if unwired:
            raise wire.WiringError(
                f"Mirage runtime: {len(unwired)} plan op kinds have no SM90 task ({', '.join(unwired)}); "
                "no PersistentKernel can be compiled for this plan")
        wire.resolve(plan)  # the dataflow check: WiringError names the op and the input without a producer
        if self.weights is None:
            raise RuntimeError("Mirage runtime: no parameter map; wiring needs map_parameters(index, plan)")
        self.tensors: dict[str, Any] = {}  # checkpoint name -> device tensor, until the first prefill fuses them
        self._history: dict[int, list[int]] = {}
        self._wired: Any = None
        self._decoding: list[int] | None = None  # the slots of the step in flight

    _DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}

    def _upload(self, name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
        torch = self._torch
        host = torch.frombuffer(data, dtype=getattr(torch, self._DTYPES[dtype])).reshape(shape)
        self.tensors[name] = host.to(self.device)

    def prefill(self, slot: int, input_ids: Sequence[int]) -> Any:
        self._history[slot] = [int(t) for t in input_ids]
        self._decoding = [slot]
        try:
            return super().prefill(slot, input_ids)
        finally:
            self._decoding = None

    def decode(self, slots: Sequence[int], token_ids: Sequence[int], positions: Sequence[int]) -> Any:
        for slot, token, position in zip(slots, token_ids, positions, strict=True):
            history = self._history.setdefault(slot, [])
            if len(history) != int(position):
                raise RuntimeError(f"Mirage runtime: slot {slot} decodes position {position} after "
                                   f"{len(history)} tokens")
            history.append(int(token))
        self._decoding = list(slots)
        try:
            return super().decode(slots, token_ids, positions)
        finally:
            self._decoding = None

    def _logits(self, tokens: Sequence[int], positions: Sequence[int]) -> Any:
        if self._wired is None:
            weights = self._wire.fuse_weights(self.plan, self.weights, self.tensors)
            self._wired = self._wire.wire_plan(self.plan, weights, device=self.device,
                                               max_seq_length=self.max_model_len)
        slots = self._decoding or [0]
        rows = self._torch.zeros((len(tokens), self.vocab), dtype=self._torch.float32)
        for i, (slot, position) in enumerate(zip(slots, positions, strict=True)):
            rows[i, self._wired.next_token(self._history[slot][:position + 1])] = 1.0
        return rows

    def free(self, slot: int) -> None:
        self._history.pop(slot, None)
        super().free(slot)

    def peak_hbm_bytes(self) -> int | None:
        return int(self._torch.cuda.max_memory_allocated(self.device))

    def metrics(self) -> dict[str, Any]:
        out = super().metrics()
        out["launches"] = self._wired.launches if self._wired is not None else 0
        return out


def _mirage_unavailable(runtime_root: Path) -> str | None:
    """None when Mirage can run here, else why not."""
    if not (runtime_root / "persistent_kernel.py").is_file():
        return f"no Mirage runtime at {runtime_root}"
    try:
        import torch
    except ImportError:
        return "torch is not installed"
    if not torch.cuda.is_available():
        return "no CUDA device"
    try:
        importlib.import_module(_MIRAGE_MODULE)
    except Exception as exc:  # the native core, z3 or a CUDA library
        return f"{_MIRAGE_MODULE} does not import: {type(exc).__name__}: {exc}"
    return None


def bind_runtime(plan: Any, *, device: int | str = "auto", max_batch_size: int, max_model_len: int,
                 runtime_root: Path | None = None, weights: Any = None, seed: int = 0) -> BoundRuntime:
    """A runtime for `plan`. `device`: "auto", a CUDA index (auto on it), "fake", "mirage", "cuda[:N]"."""
    if runtime_root is None:
        from superinfer.mpk.runtime import RUNTIME_ROOT as runtime_root
    index = 0
    if isinstance(device, int) and not isinstance(device, bool):
        device, index = "auto", device
    elif isinstance(device, str) and device.startswith("cuda"):
        device, index = "mirage", int(device.partition(":")[2] or 0)
    forced = os.environ.get(RUNTIME_ENV, "")
    if forced:
        if forced not in ("fake", "mirage"):
            raise ValueError(f"{RUNTIME_ENV}={forced!r}; expected fake or mirage")
        device = forced
    if device not in ("auto", "fake", "mirage"):
        raise ValueError(f"bind_runtime: device={device!r}; expected auto, fake, mirage, cuda[:N] or an index")
    kw = {"max_batch_size": max_batch_size, "max_model_len": max_model_len, "weights": weights}
    if device != "fake":
        why = _mirage_unavailable(Path(runtime_root))
        if why is None:
            return MirageRuntime(plan, cuda_index=index, runtime_root=Path(runtime_root), **kw)
        if device == "mirage":
            raise RuntimeError(f"bind_runtime: Mirage runtime forced but unavailable: {why}")
    return FakeRuntime(plan, seed=seed, **kw)

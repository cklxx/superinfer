"""The Mirage adapter's runtime: `MirageRuntime` on one CUDA device, and why it cannot run here when it cannot.

Moved from `superinfer/mpk/builders/bind.py` (CR-MPKRT-2); behaviour unchanged. Importing this module imports neither
torch nor the copied runtime; `MirageRuntime.__init__` and `_mirage_unavailable` do.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from superinfer.mpk.builders.bind import BoundRuntime

NAME = "mirage"
HBM_FRACTION = 0.85
_MIRAGE_MODULE = "superinfer.mpk.adapters.mirage.runtime.persistent_kernel"


class MirageRuntime(BoundRuntime):
    """The copied Mirage runtime (`superinfer/mpk/adapters/mirage/runtime`) on one CUDA device, wired by `wire.wire_plan`.

    GPU-ONLY, unverified: written without a device. Refuses, in one line and before any weight is read,
    a parameter map that keeps weights packed (the SM90 linear and MoE tasks read BF16 operands and have no packed
    operand path yet), a plan whose parameters exceed 0.85 x the device's memory, a batch other than 1, then every plan op
    `wire.REGISTRARS` has no registration function for. Uploads each checkpoint tensor once; the first
    prefill fuses them into plan weights and compiles the PersistentKernel. The graph ends in argmax, so
    a logits row is one-hot at the device's token. The node command is in docs/mpk-v41-run.md.
    """

    name = "mirage"

    def __init__(self, plan: Any, *, cuda_index: int, runtime_root: Path, **kw: Any) -> None:
        super().__init__(plan, **kw)
        refusal = packed_refusal(plan, self.weights)
        if refusal:
            raise RuntimeError(refusal)
        import torch

        from superinfer.mpk.adapters.mirage import wire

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


def default_runtime_root() -> Path:
    from superinfer.mpk.adapters.mirage.runtime import RUNTIME_ROOT

    return RUNTIME_ROOT


def packed_refusal(plan: Any, pmap: Any) -> str | None:
    """One line naming the first packed plan weight, or None. The owned SM90 tasks dequantise nothing: their operand
    loads read BF16, so a packed weight would have to be widened, which is the 1102.93 GB materialisation the packed
    loader exists to avoid. The device-side operand path is open work (docs/reports/packed-w.md)."""
    held = getattr(pmap, "packed", None)
    if not held:
        return None
    name, record = next(iter(held.items()))
    index, key = pmap.entries[name]
    op = plan.ops[index]
    return (f"Mirage runtime: op {op.name}#{op.index} weight {key} is packed {record.fmt} ({name}); its SM90 task "
            f"{op.kernel} reads BF16 operands and has no packed operand path, and widening is refused "
            f"({len(held)} packed checkpoint tensors)")


class MirageBinder:
    """`port.RuntimeBinder` for the copied Mirage runtime: CUDA only, first choice when it can run."""

    name = NAME
    accelerators = ("cuda",)
    priority = 0
    runtime_class = MirageRuntime

    def unavailable(self, *, runtime_root: Path | None = None, **_: Any) -> str | None:
        return _mirage_unavailable(Path(runtime_root) if runtime_root is not None else default_runtime_root())

    def bind(self, plan: Any, *, index: int, max_batch_size: int, max_model_len: int, weights: Any = None,
             runtime_root: Path | None = None, world_size: int = 1, **_: Any) -> MirageRuntime:
        if world_size != 1:
            raise RuntimeError(f"Mirage runtime: world_size {world_size}; one process drives one device and the "
                               "expert-parallel transport between devices is not wired")
        root = Path(runtime_root) if runtime_root is not None else default_runtime_root()
        return MirageRuntime(plan, cuda_index=index, runtime_root=root, max_batch_size=max_batch_size,
                             max_model_len=max_model_len, weights=weights)

    def family_backend(self, model_family: str) -> type | None:
        from superinfer.mpk.adapters.mirage import qwen3

        return qwen3._MirageBackend if model_family in qwen3._BUILDERS else None

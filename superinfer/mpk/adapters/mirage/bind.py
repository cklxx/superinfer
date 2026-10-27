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
    a packed weight whose op has no packed SM90 task (`packed_refusal`), weights whose device bytes (as stored:
    `device_weight_bytes`) exceed 0.85 x the device's memory, a batch other than 1, then every plan op
    `wire.REGISTRARS` has no registration function for. Uploads each checkpoint tensor once; the first
    prefill fuses them into plan weights and compiles the PersistentKernel. The graph ends in argmax, so
    a logits row is one-hot at the device's token. The node command is in docs/mpk-v41-run.md.
    """

    name = "mirage"

    def __init__(self, plan: Any, *, cuda_index: int, runtime_root: Path, tp_shard: Any = None,
                 host_tables: Any = None, extra_meta: Any = None, **kw: Any) -> None:
        from superinfer.mpk.adapters.mirage import wire

        wire.require_engram_support(plan)
        self._tp_shard = tp_shard
        self._host_tables, self._extra_meta = host_tables, extra_meta  # for wire_plan: Engram tables and lut
        if kw.get("weights") is not None:
            kw["weights"] = without_host_tables(plan, kw["weights"])
        super().__init__(plan, **kw)
        refusal = packed_refusal(plan, self.weights)
        if refusal:
            raise RuntimeError(refusal)
        import torch

        self._torch = torch
        self._wire = wire
        self.device = f"cuda:{cuda_index}"
        self.runtime_root = runtime_root
        self._kernels = importlib.import_module(_MIRAGE_MODULE)
        total = torch.cuda.get_device_properties(cuda_index).total_memory
        held = device_weight_bytes(plan, self.weights)
        if held > HBM_FRACTION * total:
            raise RuntimeError(
                f"Mirage runtime: plan weights {held / 1e9:.2f} GB on the device exceed {HBM_FRACTION} x "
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
        from superinfer.mpk.builders.weights import FusedLoader

        # Each checkpoint tensor is copied from the host straight into its byte range of its plan weight's one device
        # buffer (`weights.FusedLoader`): no per-tensor device tensor, no concatenation on the device. Uploading per
        # tensor and concatenating held the weights twice: the freed parts stayed in torch's caching allocator, too
        # small to reuse, out of reach of Mirage's cudaMalloc (docs/reports/g6-single-card-memory.md).
        self._loader = FusedLoader(self.weights, self.device)
        self.tensors = self._loader.tensors  # checkpoint name -> a view of its range of the plan weight's buffer
        self._history: dict[int, list[int]] = {}
        self._wired: Any = None
        self._decoding: list[int] | None = None  # the slots of the step in flight

    def load_weight(self, name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
        if self._loader.load(name, dtype, tuple(shape), data):
            return
        if name not in self.weights.unused_tensors:
            raise KeyError(f"bound runtime: checkpoint tensor {name} is not in the parameter map")

    def prefill(self, slot: int, input_ids: Sequence[int]) -> Any:
        if not 0 <= slot < self.max_batch_size or slot in self._positions or not input_ids:
            return super().prefill(slot, input_ids)  # refuse without invalidating a live request
        self.kernel().begin_request()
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

    def kernel(self, *, capture_logits: bool = False) -> Any:
        """The compiled `wire.WiredKernel`: on the first call the loaded tensors are fused into plan weights and the
        PersistentKernel is compiled (what the first prefill does)."""
        if self._wired is None:
            weights = self._wire.fuse_loaded(self.plan, self.weights, self._loader.buffers, self._loader.written)
            self._wired = self._wire.wire_plan(self.plan, weights, device=self.device,
                                               max_seq_length=self.max_model_len, shard=self._tp_shard,
                                               capture_logits=capture_logits, host_tables=self._host_tables,
                                               extra_meta=self._extra_meta)
        elif capture_logits and "logits_trace" not in self._wired.meta:
            raise RuntimeError("Mirage runtime: enable logits capture before the first kernel compilation")
        return self._wired

    def _logits(self, tokens: Sequence[int], positions: Sequence[int]) -> Any:
        self.kernel()
        slots = self._decoding or [0]
        rows = self._torch.zeros((len(tokens), self.vocab), dtype=self._torch.float32)
        for i, (slot, position) in enumerate(zip(slots, positions, strict=True)):
            rows[i, self._wired.next_token(self._history[slot][:position + 1])] = 1.0
        return rows

    def free(self, slot: int) -> None:
        history = self._history.pop(slot, None)
        if history is not None and self._wired is not None:
            self._wired.begin_request()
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
    """One line naming the first packed plan weight whose op has no packed SM90 task, or None. The linear and MoE
    registrars read FP8 / FP4 weights as stored through v41_linear_packed_sm90 and v41_moe_packed_sm90
    (`wire.PACKED_KERNELS`); any other op would have to widen, which is the materialisation the packed loader exists
    to avoid, so it is refused."""
    from superinfer.mpk.adapters.mirage import wire

    pmap = without_host_tables(plan, pmap)
    held = getattr(pmap, "packed", None) or {}
    ops = {op.index: op for op in plan.ops}
    for name, record in held.items():
        index, key = pmap.entries[name]
        op = ops[index]
        if wire.kernel_of(op) not in wire.PACKED_KERNELS or record.fmt not in wire.SM90_PACKED_FORMATS:
            return (f"Mirage runtime: op {op.name}#{op.index} weight {key} is packed {record.fmt} ({name}); its SM90 "
                    f"task {wire.kernel_of(op)} has no packed operand path, and widening is refused "
                    f"({len(held)} packed checkpoint tensors)")
    return None


def device_weight_bytes(plan: Any, pmap: Any) -> int:
    """Bytes the wired plan's weights occupy on the device. With a parameter map: every mapped tensor and scale as
    stored (`ParameterMap.resident_bytes`), plus the FP8 scales' expansion from one byte per 32x32 block to one per
    row and 32 values (`PackedWeight.row_scales`, 1/32 of the codes). Without one: the plan's own count, every weight
    at the plan dtype."""
    if pmap is None or not hasattr(pmap, "resident_bytes"):
        return plan.param_bytes
    pmap = without_host_tables(plan, pmap)
    extra = 0
    for record in getattr(pmap, "packed", {}).values():
        if record.fmt == "fp8_block32":
            rows, cols = record.shape
            extra += rows * (cols // 32) - pmap.nbytes[record.scale]
    return pmap.resident_bytes() + extra


def without_host_tables(plan: Any, pmap: Any) -> Any:
    """`pmap` minus the host-resident Engram tables (engram_gather, residency host) and their scales: those stay in
    pinned host memory (`engram_host.map_host_tables`), so neither the device loader nor the HBM budget sees them;
    the loader streams them past as unused."""
    from dataclasses import replace

    if not hasattr(pmap, "entries"):
        return pmap
    host = {op.index for op in plan.ops if op.name == "engram_gather" and op.attrs.get("residency") == "host"}
    names = {name for name, (index, _) in pmap.entries.items() if index in host}
    names |= {scale for scale, code in pmap.scale_of.items() if code in names}
    if not names:
        return pmap
    return replace(pmap, entries={k: v for k, v in pmap.entries.items() if k not in names},
                   packed={k: v for k, v in pmap.packed.items() if k not in names},
                   scale_of={k: v for k, v in pmap.scale_of.items() if k not in names},
                   nbytes={k: v for k, v in pmap.nbytes.items() if k not in names},
                   shapes={k: v for k, v in pmap.shapes.items() if k not in names},
                   unused_tensors=[*pmap.unused_tensors, *sorted(names)])


class MirageBinder:
    """`port.RuntimeBinder` for the copied Mirage runtime: CUDA only, first choice when it can run."""

    name = NAME
    accelerators = ("cuda",)
    priority = 0
    runtime_class = MirageRuntime
    runs_tp_world = True  # one tensor-parallel rank per process, selected by world and rank
    requires_tp_rank = True  # each process owns one CUDA device and one NVSHMEM PE

    def unavailable(self, *, runtime_root: Path | None = None, **_: Any) -> str | None:
        return _mirage_unavailable(Path(runtime_root) if runtime_root is not None else default_runtime_root())

    def bind(self, plan: Any, *, index: int, max_batch_size: int, max_model_len: int, weights: Any = None,
             runtime_root: Path | None = None, config: Any = None, world: int = 1,
             rank: int | None = None, host_tables: Any = None, extra_meta: Any = None,
             **_: Any) -> MirageRuntime:
        shard = None
        if world > 1:
            from superinfer.mpk.builders.tp_shard import rank_parameters, tp_shard

            if rank is None or not 0 <= rank < world:
                raise ValueError(f"bind_runtime: tensor-parallel world {world} needs a rank in [0, {world})")
            shard = tp_shard(plan, rank, world, config=config)
            weights = rank_parameters(weights, plan, shard)
            plan, index = shard.plan, rank
        root = Path(runtime_root) if runtime_root is not None else default_runtime_root()
        return MirageRuntime(plan, cuda_index=index, runtime_root=root, max_batch_size=max_batch_size,
                             max_model_len=max_model_len, weights=weights, tp_shard=shard,
                             host_tables=host_tables, extra_meta=extra_meta)

    def family_backend(self, model_family: str) -> type | None:
        return None  # DeepSeek-V4.1 binds through superinfer.engine._mpk_v41; no other family is wired

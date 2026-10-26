"""The MPK port: the only vocabulary superinfer may use for plans and the runtimes that run them (CR-MPKRT-2).

    Plan            what a builder emits: ops, derived dimensions, parameter bytes
    PlanBuilder     config.json -> Plan
    Runtime         the runner protocol: load_weight, prefill, decode, free, close, run_decode, metrics
    Metrics         the I-3 keys a runtime reports: runtime, device, plan_ops, steps, peak_hbm_bytes, kernels
    RuntimeBinder   what an adapter exposes: a name, whether it can run here, and bind(plan) -> Runtime

Adapters are the packages under `superinfer.mpk.adapters`, found by scanning that package, never by name. Each exposes
a module-level `BINDER`. `SUPERINFER_MPK_RUNTIME=<adapter name>` forces one; a forced adapter that cannot run here
raises and never falls back. Automatic selection never crosses device kinds (I-8). Removing an adapter package removes it from discovery and nothing else.

This module imports nothing under `superinfer.mpk.adapters` at import time, and neither torch nor any device library.
"""

from __future__ import annotations

import importlib
import inspect
import os
import pkgutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

RUNTIME_ENV = "SUPERINFER_MPK_RUNTIME"
ADAPTERS_PACKAGE = "superinfer.mpk.adapters"
METRIC_KEYS = ("runtime", "device", "plan_ops", "steps", "peak_hbm_bytes", "kernels")


class WiringError(RuntimeError):
    """A plan or its selected runtime lacks a required execution contract."""


def require_engram_support(plan: Any, *, capability_gaps: Sequence[str] = ()) -> None:
    """Validate Engram selection and dataflow, plus the caller's runtime capability gaps.

    Passing this structural check alone does not authorize device execution.
    Each adapter must also supply the capabilities its implementation lacks.
    """
    from superinfer.mpk.builders.engram import ENGRAM_OPS, engram_plan_gaps, has_engram
    from superinfer.mpk.builders.engram_subset import require_drop_records, subset_line

    try:
        require_drop_records(plan)
    except ValueError as exc:
        raise WiringError(f"MPK wiring: Engram refused: {exc}") from exc
    dropped = getattr(plan, "dropped_engram_layers", ())
    if dropped:
        if getattr(plan, "engram_layer_ids", ()) or any(op.name in ENGRAM_OPS for op in plan.ops):
            raise WiringError("MPK wiring: Engram refused: subset still contains wired Engram ops")
        if plan.unmodeled.get("engram_layer_ids") != subset_line(dropped):
            raise WiringError("MPK wiring: Engram refused: dropped layers lack a matching subset record")
        return
    if not has_engram(plan):
        return
    gaps = [*engram_plan_gaps(plan), *capability_gaps]
    if gaps:
        raise WiringError("MPK wiring: Engram refused: " + "; ".join(gaps))


@runtime_checkable
class Plan(Protocol):
    """A decode-step graph plan (`deepseek_v4_1.GraphPlan` is one)."""

    ops: Sequence[Any]
    derived: Mapping[str, Any]
    param_bytes: int


@runtime_checkable
class PlanBuilder(Protocol):
    """`build_v41_graph` is one: the checkpoint config to a Plan, no device call."""

    def __call__(self, config: Mapping[str, Any], *, batch: int, seq_len: int, max_new: int,
                 device: str) -> Plan: ...


@runtime_checkable
class Runtime(Protocol):
    """The runner a backend calls. Slots are batch rows; logits rows are [vocab] float32."""

    def load_weight(self, name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None: ...
    def prefill(self, slot: int, input_ids: Sequence[int]) -> Any: ...
    def decode(self, slots: Sequence[int], token_ids: Sequence[int], positions: Sequence[int]) -> Any: ...
    def free(self, slot: int) -> None: ...
    def close(self) -> None: ...
    def run_decode(self, token_ids: list[int]) -> list[int]: ...
    def metrics(self) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class Metrics:
    """I-3: what `Runtime.metrics()` reports. Runtimes return `as_dict()`; extra keys ride along in `extra`."""

    runtime: str
    device: str
    plan_ops: int
    steps: int
    peak_hbm_bytes: int | None
    kernels: list[dict[str, Any]]
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> Metrics:
        missing = [key for key in METRIC_KEYS if key not in values]
        if missing:
            raise KeyError(f"runtime metrics lack {', '.join(missing)}")
        return cls(**{key: values[key] for key in METRIC_KEYS},
                   extra={key: value for key, value in values.items() if key not in METRIC_KEYS})

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update(out.pop("extra"))
        return out


@runtime_checkable
class RuntimeBinder(Protocol):
    """What one adapter package exposes as `BINDER`.

    `accelerators` names the device kinds it serves ("cuda", ...); `priority` orders automatic selection (lower first);
    `runtime_class` is the class `bind` returns, so conformance to `Runtime` is checkable without a device.
    `unavailable` is None when the adapter can run here, else one line saying why not. `family_backend` returns the
    engine backend class for a model family the adapter serves directly, or None. An adapter that runs one pipeline
    rank (`bind(..., shard=, link=)`) also sets `runs_shards = True`; `bind_runtime` refuses a shard to any other. One
    that runs the (N, N, N) tensor- and expert-parallel cut sets `runs_tp_world = True`; `bind_runtime` refuses
    world > 1 to any other. By default it runs all ranks in one process (`bind(..., world=N)`). An adapter
    that runs one rank per process also sets `requires_tp_rank = True` and receives `bind(..., world=N, rank=r)`;
    omitting `rank` is refused before adapter availability is checked.
    """

    name: str
    accelerators: tuple[str, ...]
    priority: int
    runtime_class: type

    def unavailable(self, **options: Any) -> str | None: ...
    def bind(self, plan: Plan, *, index: int, max_batch_size: int, max_model_len: int, weights: Any = None,
             **options: Any) -> Runtime: ...
    def family_backend(self, model_family: str) -> type | None: ...


# -- discovery --------------------------------------------------------------------------------------------------------

def adapter_modules() -> list[str]:
    """Every package directly under `superinfer.mpk.adapters`, by scanning it."""
    try:
        package = importlib.import_module(ADAPTERS_PACKAGE)
    except ModuleNotFoundError:
        return []
    return sorted(f"{ADAPTERS_PACKAGE}.{info.name}" for info in pkgutil.iter_modules(package.__path__) if info.ispkg)


def adapters() -> dict[str, RuntimeBinder]:
    """name -> binder, for every adapter package that exposes a `BINDER`, in selection order."""
    found = []
    for module_name in adapter_modules():
        binder = getattr(importlib.import_module(module_name), "BINDER", None)
        if binder is not None:
            found.append(binder)
    found.sort(key=lambda b: (b.priority, b.name))
    return {binder.name: binder for binder in found}


def adapter_names() -> tuple[str, ...]:
    return tuple(adapters())


def forced_name() -> str | None:
    return os.environ.get(RUNTIME_ENV) or None


def visible_accelerators() -> tuple[str, ...]:
    """The device kinds this process can see; ("cuda",) when torch sees a CUDA device, else (). Imports torch lazily."""
    try:
        import torch
    except ImportError:
        return ()
    return ("cuda",) if torch.cuda.is_available() else ()


def select(name: str | None = None, *, accelerator: str | None = None, **options: Any) -> RuntimeBinder:
    """The binder to use (I-8, docs/mpk-v41-run.md §10).

    `name`: that adapter, or ValueError if none has it, or RuntimeError if it cannot run here (no fallback).
    `accelerator`: the first adapter serving that device kind that can run here, else RuntimeError (no fallback).
    Neither: automatic selection, never across device kinds. With an accelerator visible (`visible_accelerators()`),
    it is `select(accelerator=<that kind>)`; an adapter without accelerators is never chosen. With none visible, the
    first adapter whose `accelerators` is () that can run here, else RuntimeError naming every reason.
    """
    found = adapters()
    if name is not None:
        binder = found.get(name)
        if binder is None:
            raise ValueError(f"MPK port: no adapter named {name!r} under {ADAPTERS_PACKAGE} "
                             f"(found: {', '.join(found) or 'none'})")
        why = binder.unavailable(**options)
        if why is not None:
            raise RuntimeError(f"bind_runtime: {name} runtime forced but unavailable: {why}")
        return binder
    if accelerator is None:
        visible = visible_accelerators()
        if visible:
            return _first(found, visible[0], f"bind_runtime: a {visible[0]} device is visible and no adapter serving "
                          f"{visible[0]} can run", **options)
        return _first(found, None, "bind_runtime: no MPK runtime can run here", **options)
    return _first(found, accelerator, f"bind_runtime: {accelerator} runtime forced but unavailable", **options)


def _first(found: Mapping[str, RuntimeBinder], accelerator: str | None, refusal: str, **options: Any) -> RuntimeBinder:
    """The first binder serving `accelerator` (None: serving no accelerator) that can run, else RuntimeError."""
    reasons = []
    for binder in found.values():
        serves = accelerator in binder.accelerators if accelerator is not None else not binder.accelerators
        if not serves:
            continue
        why = binder.unavailable(**options)
        if why is None:
            return binder
        reasons.append(f"{binder.name}: {why}")
    kind = accelerator or "no accelerator"
    raise RuntimeError(f"{refusal}: {'; '.join(reasons) or f'no adapter serves {kind}'}")


def family_backend(model_family: str) -> type | None:
    """The engine backend class an adapter offers for `model_family`, or None when no adapter serves it."""
    for binder in adapters().values():
        backend = binder.family_backend(model_family)
        if backend is not None:
            return backend
    return None


# -- conformance --------------------------------------------------------------------------------------------------------

def _protocol_methods(protocol: type) -> dict[str, inspect.Signature]:
    return {name: inspect.signature(getattr(protocol, name)) for name in protocol.__dict__
            if not name.startswith("_") and callable(getattr(protocol, name))}


def conformance_errors(cls: type, protocol: type = Runtime) -> list[str]:
    """Why `cls` does not satisfy `protocol` by method name and parameter names; empty when it does."""
    errors = []
    for name, expected in _protocol_methods(protocol).items():
        method = getattr(cls, name, None)
        if method is None or not callable(method):
            errors.append(f"{cls.__name__}.{name} is missing")
            continue
        got = inspect.signature(method)
        want = [(p.name, p.kind) for p in expected.parameters.values() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]
        have = [(p.name, p.kind) for p in got.parameters.values() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]
        if have[:len(want)] != want or any(p.default is p.empty for p in list(got.parameters.values())[len(want):]
                                            if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)):
            errors.append(f"{cls.__name__}.{name}{got} does not match {name}{expected}")
    return errors

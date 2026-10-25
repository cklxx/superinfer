"""Experiment configs (`lab/configs/*.yaml`): parsing, the measurement grid, and kernel resolution per role.

A config is strict: an unknown key is an error, so a typo cannot silently fall back to a default. The grid
is the cross product of the sweep axes the experiment's step uses; every measurement is one grid point
under one seed (kernel experiments) or one timed request (serve experiments).

A serve config may add a `draft_lengths` axis (outermost): each value is its own server, started with
`launch.fixed_env` plus `launch.per_draft_env`, and every request carries `request` (sampling, speculation).
The string `"{draft}"` in either section is replaced by the point's draft length. The first draft length is
the baseline the others are judged against (`lab.rules.evaluate_drafts`).

Kernel names come from the profile (`deepinfer.platform.build_profile`), never from a log line, built from
the capabilities the backend reports (the platform row's, or those detected in the measuring process, as
the engine's `PlatformGPU` does). A role's
resolved option is a *fallback* when the table gives it no `probe`, i.e. it is the in-tree reference
(`deepinfer/kernels.toml`: "absent = in-tree reference").

`engine` is the `--engine` value the measured path runs (default `deepinfer`): a serve run refuses a server
whose `/server_info` reports another engine. `model.revision` is the checkpoint commit the run claims;
`lab/compare.py --rows` refuses to set runs side by side whose revisions differ.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]

# step -> the sweep axes it reads, outer to inner (the salt order of superinfer.bench.kernels).
STEP_AXES: dict[str | None, tuple[str, ...]] = {
    "m1": ("shapes", "batch_sizes"),
    "m7": ("shapes", "batch_sizes"),
    "m2": ("context_lengths", "batch_sizes"),
    "m3": ("context_lengths", "batch_sizes"),
    "precision": ("precisions", "shapes", "batch_sizes"),
    "fusion": ("fusion", "operations", "hidden_sizes", "batch_sizes"),
    None: ("batch_sizes", "input_lengths", "output_lengths"),  # serve
}
# Timed loops per grid point in superinfer.bench.kernels: reference + candidate; M7 times the fp32
# reference, torch.matmul and deep_gemm.bf16_gemm_nt.
STEP_TIMINGS = {"m1": 2, "m2": 2, "m3": 2, "m7": 3, "precision": 2, "fusion": 2}
ARM_AXES = {"precision": "precisions", "fusion": "fusion"}
ARM_VALUES = {"precision": ("fp8", "w4a16", "w4a8"), "fusion": ("off", "on")}
FUSION_OPERATIONS = ("add_rmsnorm", "silu_mul")
DRAFT_AXIS = "draft_lengths"  # optional on serve configs, outermost; values may include 0 (no speculation)
DRAFT = "{draft}"  # template in `launch` and `request`, replaced by the point's draft length
POINT_KEY = {"shapes": "shape", "batch_sizes": "batch", "context_lengths": "context",
             "input_lengths": "input_len", "output_lengths": "output_len", DRAFT_AXIS: "draft",
             "precisions": "arm", "fusion": "arm", "operations": "operation", "hidden_sizes": "hidden"}
# Body sections a serve config may add to every /generate request; max_new_tokens is the output length.
REQUEST_SECTIONS = ("sampling", "speculation")
AGGREGATES = ("max", "min", "median", "mean", "p95")
_ENGINES = ("stub", "deepinfer", "mpk", "router")  # the `--engine` values, docs/vocabulary.md


class ConfigError(ValueError):
    """The config cannot be run as written."""


@dataclass(frozen=True, slots=True)
class Rule:
    """One decision rule. `threshold` gates a single run; `better` + `min_effect` decide a comparison."""

    name: str
    metric: str
    aggregate: str
    better: str  # lower | higher
    question: str
    threshold: float | None = None
    min_effect: float = 0.05  # relative change a comparison must exceed to be a verdict
    consistency: float = 0.8  # fraction of paired points whose change must agree in sign

    @property
    def op(self) -> str:
        return "<=" if self.better == "lower" else ">="

    def passes(self, value: float) -> bool:
        assert self.threshold is not None
        return value <= self.threshold if self.better == "lower" else value >= self.threshold


@dataclass(frozen=True, slots=True)
class Abort:
    on_nan: bool = True
    max_minutes: float | None = None  # wall clock; defaults to the budget divided by the GPU count
    max_peak_hbm_gb: float | None = None
    max_errors: int = 0  # failed measurements tolerated before the run stops


@dataclass(frozen=True, slots=True)
class Cost:
    """Inputs of `lab/estimate.py`. The assumptions are per-iteration bounds; the budget is the allocation."""

    setup_minutes: float  # process start, imports, JIT, shape derivation
    seconds_per_iteration: float  # upper bound on one timed or warmup call including sync
    budget_gpu_minutes: float
    budget_source: str
    seconds_per_point: float = 0.0  # input generation and quantization per grid point


def _render(value: Any, draft: int | None) -> Any:
    """`value` with every `"{draft}"` replaced: a bare template becomes the integer, an embedded one text."""
    if isinstance(value, dict):
        return {k: _render(v, draft) for k, v in value.items()}
    if isinstance(value, str) and DRAFT in value:
        return draft if value == DRAFT else value.replace(DRAFT, str(draft))
    return value


def _uses_draft(value: Any) -> bool:
    return DRAFT in json.dumps(value)


@dataclass(frozen=True, slots=True)
class ResolvedKernel:
    kernel: str
    probe: str | None
    options: tuple[str, ...]
    overridden: bool = False

    @property
    def fallback(self) -> bool:
        return self.probe is None


@dataclass(frozen=True, slots=True)
class Experiment:
    path: Path
    name: str
    experiment_id: str
    hypothesis: str
    decision: str
    source: str
    kind: str  # kernel | serve
    step: str | None
    family: str
    platform: str
    gpus: int
    expert_dtype: str | None
    model_config: Path | None
    call_facts: Mapping[str, Mapping[str, Any]]
    kernel_overrides: Mapping[str, str]
    roles_under_test: tuple[str, ...]
    sweep: Mapping[str, tuple[Any, ...]]
    launch: Mapping[str, Mapping[str, str]]  # fixed_env, per_draft_env: what each server must be started with
    request: Mapping[str, Mapping[str, Any]]  # sampling, speculation: merged into every request body
    repetitions: int
    warmups: int
    seeds: tuple[int, ...]
    abort: Abort
    cost: Cost
    rules: tuple[Rule, ...]
    raw: Mapping[str, Any] = field(repr=False)
    engine: str = "deepinfer"  # the --engine value measured
    model_revision: str | None = None  # the checkpoint commit the run claims

    @property
    def axes(self) -> tuple[str, ...]:
        return ((DRAFT_AXIS,) if DRAFT_AXIS in self.sweep else ()) + STEP_AXES[self.step]

    @property
    def baseline_draft(self) -> int | None:
        return self.sweep[DRAFT_AXIS][0] if DRAFT_AXIS in self.sweep else None

    @property
    def arms(self) -> tuple[str, ...]:
        return self.sweep[ARM_AXES[self.step]] if self.step in ARM_AXES else ()

    def server_env(self, draft: int | None) -> dict[str, str]:
        """The environment the server measuring `draft` must have been started with."""
        per_draft = {k: str(v) for k, v in _render(dict(self.launch.get("per_draft_env", {})), draft).items()}
        return {**self.launch.get("fixed_env", {}), **per_draft}

    def request_extra(self, draft: int | None) -> dict[str, dict[str, Any]]:
        """The config's request sections for one draft length, ready to merge into a request body."""
        return _render({k: dict(v) for k, v in self.request.items()}, draft)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True, default=str).encode()).hexdigest()

    def points(self) -> list[dict[str, Any]]:
        """The grid, outer axis first; seeds and repetitions are not axes."""
        values = [self.sweep[axis] for axis in self.axes]
        return [{POINT_KEY[axis]: v for axis, v in zip(self.axes, combo, strict=True)} for combo in itertools.product(*values)]

    def measurements(self) -> Iterator[tuple[int, int, int, dict[str, Any], int | None]]:
        """(measurement index, seed, point index, point, repetition): repetition is None for kernel steps,
        whose repetitions are timing samples inside one record."""
        index = 0
        for seed in self.seeds:
            for p, point in enumerate(self.points()):
                for rep in range(self.repetitions) if self.kind == "serve" else (None,):
                    yield index, seed, p, point, rep
                    index += 1


# ---- parsing ------------------------------------------------------------------------------------------


def _take(data: dict[str, Any], key: str, kind: type | tuple[type, ...], where: str, default: Any = ...) -> Any:
    if key not in data:
        if default is ...:
            raise ConfigError(f"{where}.{key}: required")
        return default
    value = data.pop(key)
    if isinstance(value, bool) and kind in (int, float, (int, float)):
        raise ConfigError(f"{where}.{key}: expected a number, got a boolean")
    if not isinstance(value, kind):
        raise ConfigError(f"{where}.{key}: expected {getattr(kind, '__name__', kind)}, got {type(value).__name__}")
    return value


def _done(data: dict[str, Any], where: str) -> None:
    if data:
        raise ConfigError(f"{where}.{sorted(data)[0]}: unknown key")


def _ints(values: Any, where: str, minimum: int = 1) -> tuple[int, ...]:
    if not isinstance(values, list) or not values or any(type(v) is not int or v < minimum for v in values):
        raise ConfigError(f"{where}: expected a non-empty list of integers >= {minimum}")
    return tuple(values)


def _rule(data: Any, where: str) -> Rule:
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping")
    data = dict(data)
    rule = Rule(
        name=_take(data, "name", str, where),
        metric=_take(data, "metric", str, where),
        aggregate=_take(data, "aggregate", str, where),
        better=_take(data, "better", str, where),
        question=_take(data, "question", str, where),
        threshold=_take(data, "threshold", (int, float), where, None),
        min_effect=float(_take(data, "min_effect", (int, float), where, 0.05)),
        consistency=float(_take(data, "consistency", (int, float), where, 0.8)),
    )
    _done(data, where)
    if rule.aggregate not in AGGREGATES:
        raise ConfigError(f"{where}.aggregate: {rule.aggregate!r} is not one of {', '.join(AGGREGATES)}")
    if rule.better not in ("lower", "higher"):
        raise ConfigError(f"{where}.better: expected lower or higher")
    if not 0 < rule.min_effect < 1 or not 0.5 <= rule.consistency <= 1:
        raise ConfigError(f"{where}: min_effect must be in (0, 1) and consistency in [0.5, 1]")
    return rule


def load(path: str | Path, *, model_config: Path | None = None) -> Experiment:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    data = json.loads(json.dumps(raw))  # a private copy; also rejects non-JSON YAML values (dates)
    w = path.stem

    kind = _take(data, "kind", str, w)
    if kind not in ("kernel", "serve"):
        raise ConfigError(f"{w}.kind: expected kernel or serve")
    step = _take(data, "step", str, w) if kind == "kernel" else _take(data, "step", type(None), w, None)
    if kind == "kernel" and step not in STEP_TIMINGS:
        raise ConfigError(f"{w}.step: {step!r} is not one of {', '.join(STEP_TIMINGS)}")

    model = dict(_take(data, "model", dict, w))
    family = _take(model, "family", str, f"{w}.model")
    config_path = _take(model, "config", str, f"{w}.model", None)
    revision = _take(model, "revision", str, f"{w}.model", None)
    _done(model, f"{w}.model")
    engine = _take(data, "engine", str, w, "deepinfer")
    if engine not in _ENGINES:
        raise ConfigError(f"{w}.engine: {engine!r} is not one of {', '.join(_ENGINES)}")
    if model_config is not None:
        config_path = str(model_config)
    resolved_config = None
    if config_path is not None:
        resolved_config = Path(config_path) if Path(config_path).is_absolute() else REPO / config_path
        if resolved_config.is_dir():
            resolved_config = resolved_config / "config.json"

    precision = dict(_take(data, "precision", dict, w, {}))
    expert_dtype = _take(precision, "expert_dtype", str, f"{w}.precision", None)
    _done(precision, f"{w}.precision")

    sweep_raw = dict(_take(data, "sweep", dict, w))
    sweep: dict[str, tuple[Any, ...]] = {}
    if kind == "serve" and DRAFT_AXIS in sweep_raw:
        drafts = _ints(_take(sweep_raw, DRAFT_AXIS, list, f"{w}.sweep"), f"{w}.sweep.{DRAFT_AXIS}", minimum=0)
        if len(drafts) < 2 or len(set(drafts)) != len(drafts):
            raise ConfigError(f"{w}.sweep.{DRAFT_AXIS}: expected distinct values, a baseline first and at least one candidate")
        sweep[DRAFT_AXIS] = drafts
    for axis in STEP_AXES[step]:
        where = f"{w}.sweep.{axis}"
        values = _take(sweep_raw, axis, list, f"{w}.sweep")
        if axis == ARM_AXES.get(step):
            if (len(values) < 2 or any(v not in ARM_VALUES[step] for v in values)
                    or len(set(values)) != len(values)):
                raise ConfigError(f"{where}: expected distinct arms from {ARM_VALUES[step]}, baseline first, at least two")
            sweep[axis] = tuple(values)
        elif axis == "operations":
            if not values or any(v not in FUSION_OPERATIONS for v in values) or len(set(values)) != len(values):
                raise ConfigError(f"{where}: expected distinct operations from {FUSION_OPERATIONS}")
            sweep[axis] = tuple(values)
        elif axis == "shapes":
            if not values or any(not isinstance(v, str) for v in values) or len(set(values)) != len(values):
                raise ConfigError(f"{where}: expected a non-empty list of distinct shape names")
            sweep[axis] = tuple(values)
        else:
            sweep[axis] = _ints(values, where)
    _done(sweep_raw, f"{w}.sweep")
    if kind == "serve" and sweep["batch_sizes"] != (1,):
        raise ConfigError(f"{w}.sweep.batch_sizes: the serve load is one request at a time; use [1]")

    launch_raw = dict(_take(data, "launch", dict, w, {}))
    launch = {}
    for section in ("fixed_env", "per_draft_env"):
        env = _take(launch_raw, section, dict, f"{w}.launch", {})
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
            raise ConfigError(f"{w}.launch.{section}: expected NAME -> string value")
        launch[section] = env
    _done(launch_raw, f"{w}.launch")
    if _uses_draft(launch["fixed_env"]):
        raise ConfigError(f"{w}.launch.fixed_env: {DRAFT} belongs in per_draft_env")
    request_raw = dict(_take(data, "request", dict, w, {}))
    request = {section: _take(request_raw, section, dict, f"{w}.request", {}) for section in REQUEST_SECTIONS}
    _done(request_raw, f"{w}.request")
    request = {k: v for k, v in request.items() if v}
    if "max_new_tokens" in request.get("sampling", {}):
        raise ConfigError(f"{w}.request.sampling.max_new_tokens: set by sweep.output_lengths")
    if kind == "kernel" and (any(launch.values()) or request):
        raise ConfigError(f"{w}: launch and request apply to serve experiments only")
    if (DRAFT_AXIS in sweep) != (_uses_draft(launch) or _uses_draft(request)):
        raise ConfigError(f"{w}: {DRAFT} in launch or request needs sweep.{DRAFT_AXIS}, and that axis needs {DRAFT} "
                          "in one of them, or every draft length would measure the same server")

    abort_raw = dict(_take(data, "abort", dict, w, {}))
    abort = Abort(
        on_nan=_take(abort_raw, "on_nan", bool, f"{w}.abort", True),
        max_minutes=_take(abort_raw, "max_minutes", (int, float), f"{w}.abort", None),
        max_peak_hbm_gb=_take(abort_raw, "max_peak_hbm_gb", (int, float), f"{w}.abort", None),
        max_errors=_take(abort_raw, "max_errors", int, f"{w}.abort", 0),
    )
    _done(abort_raw, f"{w}.abort")

    cost_raw = dict(_take(data, "cost", dict, w))
    cost = Cost(
        setup_minutes=float(_take(cost_raw, "setup_minutes", (int, float), f"{w}.cost")),
        seconds_per_iteration=float(_take(cost_raw, "seconds_per_iteration", (int, float), f"{w}.cost")),
        seconds_per_point=float(_take(cost_raw, "seconds_per_point", (int, float), f"{w}.cost", 0.0)),
        budget_gpu_minutes=float(_take(cost_raw, "budget_gpu_minutes", (int, float), f"{w}.cost")),
        budget_source=_take(cost_raw, "budget_source", str, f"{w}.cost"),
    )
    _done(cost_raw, f"{w}.cost")

    rules_raw = _take(data, "decision_rules", list, w)
    rules = tuple(_rule(r, f"{w}.decision_rules[{i}]") for i, r in enumerate(rules_raw))
    if not rules:
        raise ConfigError(f"{w}.decision_rules: at least one rule")
    if len({r.name for r in rules}) != len(rules):
        raise ConfigError(f"{w}.decision_rules: rule names must be unique")

    facts = _take(data, "call_facts", dict, w, {})
    overrides = _take(data, "kernel_overrides", dict, w, {})
    if any(not isinstance(v, dict) for v in facts.values()):
        raise ConfigError(f"{w}.call_facts: expected role -> mapping of fact values")
    if any(not isinstance(v, str) for v in overrides.values()):
        raise ConfigError(f"{w}.kernel_overrides: expected role -> kernel name")
    roles_under_test = _take(data, "roles_under_test", list, w, [])
    if any(not isinstance(r, str) for r in roles_under_test):
        raise ConfigError(f"{w}.roles_under_test: expected role names")

    experiment = Experiment(
        path=path,
        name=_take(data, "name", str, w),
        experiment_id=_take(data, "experiment", str, w),
        hypothesis=_take(data, "hypothesis", str, w),
        decision=_take(data, "decision", str, w),
        source=_take(data, "source", str, w),
        kind=kind,
        step=step,
        engine=engine,
        family=family,
        model_revision=revision,
        platform=_take(data, "platform", str, w),
        gpus=_take(data, "gpus", int, w),
        expert_dtype=expert_dtype,
        model_config=resolved_config,
        call_facts=facts,
        kernel_overrides=overrides,
        roles_under_test=tuple(roles_under_test),
        sweep=sweep,
        launch=launch,
        request=request,
        repetitions=_take(data, "repetitions", int, w),
        warmups=_take(data, "warmups", int, w),
        seeds=_ints(_take(data, "seeds", list, w), f"{w}.seeds", minimum=0),
        abort=abort,
        cost=cost,
        rules=rules,
        raw=raw,
    )
    _done(data, w)
    if experiment.gpus < 1 or experiment.repetitions < 1 or experiment.warmups < 0:
        raise ConfigError(f"{w}: gpus and repetitions must be >= 1, warmups >= 0")
    resolve_kernels(experiment)  # an unknown role, fact or override fails at load, not mid-run
    return experiment


# ---- kernels per role, from the profile ---------------------------------------------------------------


def resolve_kernels(experiment: Experiment, capabilities: Collection[str] | None = None) -> dict[str, ResolvedKernel]:
    """role -> the option the profile selects for this config's platform, precision and call facts.
    `capabilities` replaces the platform row's set (None: the row's, i.e. no build capability)."""
    from deepinfer.platform import NATIVE_FAMILY, MissingCapability, build_profile, platform_facts
    from deepinfer.platform import resolve_kernels as kernel_set

    try:
        if experiment.family == NATIVE_FAMILY:
            profile = build_profile(experiment.platform, experiment.family, expert_dtype=experiment.expert_dtype,
                                    capabilities=capabilities)
            kernels, precision = profile.kernels, profile.precision
        else:
            facts = platform_facts(experiment.platform)
            if capabilities is not None:
                facts = dataclasses.replace(facts, capabilities=frozenset(capabilities))
            kernels = kernel_set(facts, experiment.family, None)
            precision = None
    except (ValueError, MissingCapability) as exc:
        raise ConfigError(f"{experiment.name}: {exc}") from exc
    declared = {role: facts for role, facts, _ in kernels.roles}
    for section in ("call_facts", "kernel_overrides", "roles_under_test"):
        value = getattr(experiment, section)
        if unknown := sorted(set(value) - declared.keys()):
            raise ConfigError(f"{experiment.name}.{section}: unknown roles {unknown!r}; the profile has {sorted(declared)!r}")
    resolved = {}
    for role, fact_names, _ in kernels.roles:
        given = dict(experiment.call_facts.get(role, {}))
        if unexpected := sorted(set(given) - set(fact_names)):
            raise ConfigError(f"{experiment.name}.call_facts.{role}: {unexpected!r} are not facts of this role {list(fact_names)!r}")
        facts = {}
        for name in fact_names:
            if name in given:
                facts[name] = given[name]
            elif precision is not None and hasattr(precision, name):
                facts[name] = getattr(precision, name)  # e.g. `mma` is a property of the precision
            else:
                raise ConfigError(f"{experiment.name}.call_facts.{role}.{name}: required (role facts {list(fact_names)!r})")
        options = kernels.options(role, **facts)
        if not options:
            raise ConfigError(f"{experiment.name}: role {role!r} has no kernel on {experiment.platform} for facts {facts!r}")
        names = tuple(o.kernel for o in options)
        override = experiment.kernel_overrides.get(role)
        if override is not None and override not in names:
            raise ConfigError(f"{experiment.name}.kernel_overrides.{role}: {override!r} is not an option here; options {list(names)!r}")
        chosen = next(o for o in options if o.kernel == (override or names[0]))
        resolved[role] = ResolvedKernel(chosen.kernel, chosen.probe, names, overridden=override is not None)
    return resolved

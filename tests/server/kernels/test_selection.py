"""K5: every table condition and its production fact source, without torch or GPUs.

Collection reads TOML only, preserving the server suite's engine import boundary.
Required build capabilities and precision are synthetic: these are resolver contract
tests, not claims that a kernel is built or executable on the named architecture.
"""

from __future__ import annotations

import ast
import itertools
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_TABLE_PATH = _ROOT / "deepinfer/kernels.toml"
_RAW = tomllib.loads(_TABLE_PATH.read_text())


def _value(value: object) -> object:
    return tuple(_value(item) for item in value) if isinstance(value, list) else value


@dataclass(frozen=True)
class _Case:
    family: str
    role: str
    index: int
    platform: str
    values: dict[str, object]

    @property
    def _spec(self) -> dict:
        return _RAW["families"][self.family]["roles"][self.role]

    @property
    def _option(self) -> dict:
        return self._spec["options"][self.index]

    @property
    def _id(self) -> str:
        values = ",".join(f"{key}={value!r}" for key, value in self.values.items())
        return f"{self.family}/{self.role}/{self.index}:{self._option['kernel']}/{self.platform}/{values}"


def _when_cases():
    for family, body in _RAW["families"].items():
        for role, spec in body.get("roles", {}).items():
            for index, option in enumerate(spec["options"]):
                if "when" not in option:
                    continue
                when = option["when"]
                assert all(when.values()), f"{family}/{role}/{index}: empty condition cannot match"
                for platform in option["platforms"]:
                    for values in itertools.product(*when.values()):
                        yield _Case(family, role, index, platform, dict(zip(when, map(_value, values))))


_CASES = tuple(_when_cases())


def _outside(values: list[object]) -> object:
    """A boolean flip or a typed sentinel outside every row's values for this key."""
    if values and all(type(value) is bool for value in values):
        for value in (False, True):
            if value not in values:
                return value
    if values and all(type(value) is int for value in values):
        return max(values) + 1
    if values and all(isinstance(value, tuple) for value in values):
        return (*values[0], "__kg_sel_unmatched__")
    value = "__kg_sel_unmatched__"
    while value in values:
        value += "_"
    return value


@pytest.fixture(scope="module")
def _selection_table():
    from deepinfer.platform import load_kernel_table

    return load_kernel_table(_TABLE_PATH)


def _assert_when_selection(table, case: _Case, flip: str | None = None) -> None:
    from deepinfer.platform import KernelOption, MissingCapability, NATIVE_FAMILY, Precision, resolve_kernels, resolve_precision

    precision_keys = {field.name for field in fields(Precision)}
    domains = {
        key: [_value(value) for option in case._spec["options"] for value in option.get("when", {}).get(key, [])]
        for key in {*case._spec.get("facts", []), *case.values}
    }
    values = {key: _outside(domains[key]) for key in case._spec.get("facts", [])}
    values.update(case.values)
    if flip is not None:
        # Booleans have only two values; flip the target condition even when another
        # option accepts its opposite. Other sentinels also avoid same-name rows.
        allowed = [_value(value) for value in case._option["when"][flip]]
        values[flip] = _outside(allowed if all(type(value) is bool for value in allowed) else domains[flip])
        assert values[flip] not in allowed

    platform = table.platforms[case.platform]
    platform = replace(platform, capabilities=platform.capabilities | frozenset(case._option.get("requires", [])))
    precision = replace(resolve_precision(platform, NATIVE_FAMILY), **{
        key: value for key, value in values.items() if key in precision_keys
    })
    facts = {key: value for key, value in values.items() if key not in precision_keys}

    # An unrelated role losing all options must not make a negative case pass.
    family = table.families[case.family]
    scoped = replace(table, families={case.family: replace(family, roles={case.role: family.roles[case.role]})})
    # Earlier alternatives may deliberately shadow this row. Keep later fallbacks
    # available and use the SAME availability set for matching and flipped facts.
    available = {option["kernel"] for option in case._spec["options"][case.index:]}
    expected = KernelOption(case._option["kernel"], case._option.get("probe"), tuple(
        (key, tuple(map(_value, values))) for key, values in case._option["when"].items() if key not in precision_keys
    ))
    try:
        kernels = resolve_kernels(platform, case.family, precision, scoped)
    except MissingCapability:
        if flip is None:
            raise
        return
    matching = tuple(option for option in kernels.options(case.role, **facts) if option.kernel in available)
    if flip is None:
        assert matching and matching[0] == expected, f"{case._id}: expected {expected!r}; got {matching!r}"
        assert kernels.select(case.role, available=available, **facts) == expected.kernel
    else:
        assert expected not in matching, f"{case._id}: flipping {flip} still matches the target option"
        try:
            selected = kernels.select(case.role, available=available, **facts)
        except MissingCapability:
            assert not matching
        else:
            assert matching and selected == matching[0].kernel
            assert matching[0] != expected, f"{case._id}: flipping {flip} still selects the target option"


@pytest.mark.parametrize("case", [pytest.param(case, id=case._id) for case in _CASES])
def test_k5_when_satisfied_selects_each_option(_selection_table, case: _Case) -> None:
    _assert_when_selection(_selection_table, case)


@pytest.mark.parametrize("case,flip", [
    pytest.param(case, key, id=f"{case._id}/flip:{key}") for case in _CASES for key in case.values
])
def test_k5_when_flipped_rejects_each_option(_selection_table, case: _Case, flip: str) -> None:
    # Establish reachability in the identical fixture before testing rejection.
    _assert_when_selection(_selection_table, case)
    _assert_when_selection(_selection_table, case, flip)


def _assert_native_fact_producers(table) -> None:
    from deepinfer.platform import NATIVE_FAMILY

    roles = table.families[NATIVE_FAMILY].roles
    produced = {role: set() for role in roles}
    problems = []
    for source in ("deepinfer", "superinfer"):
        for path in sorted((_ROOT / source).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "select" and node.args
                        and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                    continue
                role = node.args[0].value
                location = f"{path.relative_to(_ROOT)}:{node.lineno}"
                if role not in roles:
                    if isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "kernels":
                        problems.append(f"{location}: unknown {NATIVE_FAMILY}/{role}")
                    continue
                for keyword in node.keywords:
                    if keyword.arg is None:
                        problems.append(f"{location}: {NATIVE_FAMILY}/{role}: cannot audit **kwargs producer")
                    elif keyword.arg != "available":  # select API parameter, not a call fact
                        produced[role].add(keyword.arg)
                        if keyword.arg not in roles[role].facts:
                            problems.append(f"{location}: {NATIVE_FAMILY}/{role}: undeclared producer fact {keyword.arg!r}")
    for role, spec in roles.items():
        for fact in sorted(set(spec.facts) - produced[role]):
            problems.append(f"{NATIVE_FAMILY}/{role}: fact {fact!r} has no .select producer")
    assert not problems, "\n".join(problems)


def test_k5_native_fact_declarations_match_producers(_selection_table) -> None:
    _assert_native_fact_producers(_selection_table)


def _assert_port_fact_producers(table, family: str, expert_parallel: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    import deepinfer.platform as platform_module
    from superinfer.models.ports.h200 import profile_for
    from superinfer.models.registry import ModelFamily

    roles = table.families[family].roles
    produced = {role: set() for role in roles}
    problems = []
    original_options = platform_module.KernelSet.options
    original_resolve = platform_module.resolve_kernels

    def _record_options(kernels, role, **facts):
        assert kernels.family == family and role in roles, f"profile_for: unexpected {kernels.family}/{role}"
        produced[role].update(facts)
        unexpected = set(facts) - set(roles[role].facts)
        for fact in sorted(unexpected):
            problems.append(f"{family}/{role}: undeclared profile_for producer fact {fact!r}")
        if unexpected or set(roles[role].facts) - facts.keys():
            return ()  # Report all drift together, including the fact and role.
        return original_options(kernels, role, **facts)

    def _resolve(platform, model_family, precision):
        return original_resolve(platform, model_family, precision, table)

    with monkeypatch.context() as patch:
        patch.setattr(platform_module, "resolve_kernels", _resolve)
        patch.setattr(platform_module.KernelSet, "options", _record_options)
        profile_for(ModelFamily(family), expert_parallel=expert_parallel)
    for role, spec in roles.items():
        for fact in sorted(set(spec.facts) - produced[role]):
            problems.append(f"{family}/{role}: fact {fact!r} has no profile_for producer")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("family", [family for family in _RAW["families"] if family != "deepseek_v4_1"])
@pytest.mark.parametrize("expert_parallel", [False, True], ids=["tp", "ep"])
def test_k5_port_fact_declarations_match_producers(_selection_table, family: str, expert_parallel: bool,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_port_fact_producers(_selection_table, family, expert_parallel, monkeypatch)

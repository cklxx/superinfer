from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from lab.config import REPO

CONFIGS = REPO / "lab" / "configs"
SHIPPED = sorted(CONFIGS.glob("*.yaml"))
CLEAN = ("0123456789abcdef0123456789abcdef01234567", [])


def clean_git() -> tuple[str, list[str]]:
    return CLEAN


def config_dict(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


def write_config(tmp_path: Path, name: str, **changes: Any) -> Path:
    """A shipped config with top-level keys replaced (None deletes the key)."""
    data = config_dict(name)
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path = tmp_path / f"{data.get('name', name)}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def shipped(stem: str) -> Path:
    """A shipped config by name: the glob order changes whenever a config is added."""
    path = CONFIGS / f"{stem}.yaml"
    assert path in SHIPPED, f"{stem} is not a shipped config"
    return path


# ---- expectations from the kernel table, the source `lab.config.resolve_kernels` reads at runtime --------


def kernel_table() -> Any:
    from deepinfer.platform import load_kernel_table

    return load_kernel_table()


def build_capabilities() -> frozenset[str]:
    """Capabilities a build provides (no platform row lists them), e.g. an importable FlashInfer."""
    table = kernel_table()
    return table.capabilities - frozenset().union(*(p.capabilities for p in table.platforms.values()))


def profile_options(experiment: Any, role: str, capabilities: Any = None) -> tuple[Any, ...]:
    """The profile's ordered options for `role` under the config's platform, precision and call facts."""
    from deepinfer.platform import build_profile

    profile = build_profile(experiment.platform, experiment.family, expert_dtype=experiment.expert_dtype,
                            capabilities=capabilities)
    declared = {name: facts for name, facts, _ in profile.kernels.roles}[role]
    given = experiment.call_facts.get(role, {})
    facts = {name: given[name] if name in given else getattr(profile.precision, name) for name in declared}
    return profile.kernels.options(role, **facts)


def foreign_option(family: str, role: str, platform: str) -> str:
    """A kernel of `role` in the table that `platform` does not have."""
    return next(o.kernel for o in kernel_table().families[family].roles[role].options if platform not in o.platforms)


def kernel_names() -> frozenset[str]:
    """Every kernel and probe name the table knows, and the candidate labels the backends time."""
    from lab import backends

    names = {o.kernel for family in kernel_table().families.values() for role in family.roles.values() for o in role.options}
    names |= {o.probe for family in kernel_table().families.values() for role in family.roles.values()
              for o in role.options if o.probe}
    return frozenset(names | set(backends._M7_CANDIDATES) | set(backends._STEP_CANDIDATE.values()))

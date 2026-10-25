"""K1 (docs/boot-gate-kernel.md): torch is only ever the last resort, and only for a missing capability.

For every platform, family, role and call-fact combination of `deepinfer/kernels.toml`:
declaring the capabilities the role's top non-torch option requires makes the resolver pick that
option; with them absent, a torch pick is the role's last option, `KernelSet.reason` names the
dropped option and the missing capability, and the probe reports the row as `last_resort_torch`.
Fact combinations no option matches on any capability set are rejected, never resolved to torch.

deepinfer is imported inside the test: collection must not import it
(tests/server/adapter/test_conversions.py).
"""

from __future__ import annotations

import itertools
from dataclasses import replace


def _torch(kernel: str) -> bool:
    return kernel.startswith("torch_")


def test_k1_every_role_is_non_torch_with_its_capabilities_and_torch_only_as_last_resort() -> None:
    from deepinfer.platform import (
        NATIVE_FAMILY,
        MissingCapability,
        build_profile,
        load_kernel_table,
        platform_facts,
        resolve_kernels,
    )
    from superinfer.kernels.probe import _fact_values, probe_roles

    table = load_kernel_table()
    # Build capabilities: in the vocabulary, on no platform row; detect_capabilities adds them per process.
    build = table.capabilities - frozenset().union(*(row.capabilities for row in table.platforms.values()))

    def kernels(platform: str, family: str, capabilities: frozenset[str]):
        if family == NATIVE_FAMILY:
            return build_profile(platform, table=table, capabilities=capabilities).kernels
        return resolve_kernels(replace(platform_facts(platform, table), capabilities=capabilities), family, None, table)

    probe_rows = {(row.platform, row.model_family, row.role, tuple(row.facts.items())): row for row in probe_roles()}
    checked, fallbacks, rejected, errors = 0, [], [], []
    for platform in table.platforms:
        base = platform_facts(platform, table).capabilities
        for family, spec in table.families.items():
            if not any(platform in option.platforms for role in spec.roles.values() for option in role.options):
                continue
            every = kernels(platform, family, base | build)
            bare = kernels(platform, family, base)
            for role, declared, _ in every.roles:
                role_spec = spec.roles[role]
                for values in itertools.product(*(_fact_values(role_spec.options, fact) for fact in declared)):
                    facts = dict(zip(declared, values))
                    label = f"{platform}/{family}/{role}{facts}"
                    checked += 1
                    matching = every.options(role, **facts)
                    if not matching:
                        # No option of any kind matches: the resolver rejects the facts instead of using torch.
                        try:
                            bare.select(role, **facts)
                            errors.append(f"{label}: no option matches, yet the resolver selected one")
                        except MissingCapability:
                            rejected.append(label)
                        continue
                    top = next((option for option in matching if not _torch(option.kernel)), None)
                    if top is None:
                        errors.append(f"{label}: only torch options {[option.kernel for option in matching]!r}")
                        continue
                    # A kernel can appear twice on one platform (different `when`); match the call facts too.
                    (requires,) = {option.requires for option in role_spec.options
                                   if option.kernel == top.kernel and platform in option.platforms
                                   and tuple(item for item in option.when if item[0] in role_spec.facts) == top.when}

                    with_capabilities = kernels(platform, family, base | frozenset(requires))
                    if (chosen := with_capabilities.select(role, **facts)) != top.kernel:
                        errors.append(f"{label}: declaring {list(requires)!r} selects {chosen!r}, not {top.kernel!r}")

                    selected = bare.select(role, **facts)
                    row = probe_rows[(platform, family, role, tuple(facts.items()))]
                    if row.kernel != selected or row.last_resort_torch is not _torch(selected):
                        errors.append(f"{label}: probe row {row.kernel!r} last_resort_torch={row.last_resort_torch} "
                                      f"disagrees with the resolver's {selected!r}")
                    if not _torch(selected):
                        continue
                    fallbacks.append(label)
                    options = [option.kernel for option in bare.options(role, **facts)]
                    reason = bare.reason(role, **facts)
                    if not requires:
                        errors.append(f"{label}: torch selected although {top.kernel!r} needs no capability")
                    elif options[-1] != selected or any(_torch(kernel) for kernel in options[:-1]):
                        errors.append(f"{label}: torch is not the last resort in {options!r}")
                    elif f"{top.kernel!r} (lacks {', '.join(requires)})" not in reason:
                        errors.append(f"{label}: reason does not name the missing capability: {reason}")

    print(f"K1: {checked} role rows checked, {len(fallbacks)} torch last resorts without their capability "
          f"({' '.join(fallbacks) or 'none'}), {len(rejected)} fact combinations rejected")
    assert checked == len(probe_rows), "every probe role row is checked"
    assert not errors, "\n".join(errors)

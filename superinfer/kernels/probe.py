"""Runtime probe for the kernel matrix in docs/kernels.md.

`python -m superinfer.kernels.probe` imports each kernel package, checks the device's compute
capability against the kernel's supported architectures, and prints one JSON line per matrix row.
With no GPU it still runs and reports every row as `no_device`.

It then prints one JSON line per (family, role, call facts): the kernel the table resolves for the
device's platform (every table platform without a device), and whether that is a last-resort
`torch_*` option. `alternatives` lists the non-torch options that match; a torch kernel with
alternatives means the table orders a fallback ahead of a real kernel.

`--platform` overrides the role-resolution platform, retaining detected build capabilities when
CUDA is available. `--json` explicitly selects the default JSON-lines format. With
`--require-role-table`, a final text summary lists all torch fallbacks; only native DeepSeek-V4.1
fallbacks cause a nonzero exit. Resolution does not establish that a kernel can execute.

`--summary` prints only the counts of both kinds of line, as `N kernel rows + M role rows`; every
document that quotes the probe's size quotes this line.
"""

from __future__ import annotations

import argparse
import enum
import importlib
import itertools
import json
from dataclasses import asdict, dataclass

from superinfer.kernels.table import probe_rows


class ProbeStatus(enum.StrEnum):
    OK = "ok"  # imported and the device arch is supported
    UNSUPPORTED_ARCH = "unsupported_arch"  # imported, but no kernel for this compute capability
    NOT_BUILT = "not_built"  # package missing (submodule not checked out / not compiled)
    NO_DEVICE = "no_device"


@dataclass(frozen=True, slots=True)
class KernelProbe:
    model_family: str
    kernel: str  # row key in docs/kernels.md, e.g. "flash_mla.flash_mla_sparse_fwd"
    status: ProbeStatus
    device_capability: tuple[int, int] | None
    detail: str


@dataclass(frozen=True, slots=True)
class RoleProbe:
    model_family: str
    role: str
    platform: str
    facts: dict[str, object]
    kernel: str | None  # what the engine's resolver selects; None when no option matches
    last_resort_torch: bool  # the selected kernel is a portable `torch_*` fallback
    alternatives: tuple[str, ...]  # non-torch options matching the same platform, precision and facts
    usable: bool | None  # selected option is in-tree or its probe row is `ok`; None without a device
    detail: str


def _platform(capability: tuple[int, int]) -> str | None:
    # Same mapping as deepinfer.platform.PlatformGPU.
    return "sm90" if capability == (9, 0) else "sm100" if capability[0] >= 10 else None


def _fact_values(options, fact: str) -> list[object]:
    """The values of `fact` the role's options name on any platform; booleans take both."""
    values = {value for option in options for key, allowed in option.when if key == fact for value in allowed}
    return [False, True] if values and all(type(value) is bool for value in values) else sorted(values, key=repr)


def probe_roles(platforms=None, statuses: dict[tuple[str, str], str] | None = None, table_path=None) -> list[RoleProbe]:
    """Resolve every role of every family. `statuses` maps (family, probe key) to a probe status.

    Device probes include detected build capabilities; without statuses, resolution stays static.
    """
    from superinfer.models.ports.h200 import kernel_sets

    rows = []
    for family, platform, kernels, every_platform in kernel_sets(platforms, table_path, detect_build_capabilities=statuses is not None):
        for role, declared, _ in kernels.roles:
            for values in itertools.product(*(_fact_values(every_platform[role], fact) for fact in declared)):
                facts = dict(zip(declared, values))
                matching = kernels.options(role, **facts)
                if not matching:
                    detail = f"{platform}: family {family!r} role {role!r} has no matching kernel for facts {facts!r}"
                    rows.append(RoleProbe(family, role, platform, facts, None, False, (), None, detail))
                    continue
                selected = matching[0]
                alternatives = tuple(o.kernel for o in matching if not o.kernel.startswith("torch_"))
                if statuses is None:
                    usable, detail = None, "static table resolution; no device"
                elif selected.probe is None:
                    usable, detail = True, "in-tree implementation"
                else:
                    status = statuses.get((family, selected.probe), "missing")
                    usable, detail = status == ProbeStatus.OK, f"{selected.probe}: {status}"
                rows.append(RoleProbe(family, role, platform, facts, selected.kernel, selected.kernel.startswith("torch_"),
                                      alternatives, usable, detail))
    return rows


def _device_capability() -> tuple[tuple[int, int] | None, str]:
    try:
        torch = importlib.import_module("torch")
        if not torch.cuda.is_available():
            return None, "CUDA device unavailable"
        return tuple(torch.cuda.get_device_capability()), ""
    except Exception as exc:
        return None, f"CUDA device unavailable: {type(exc).__name__}: {exc}"


def probe() -> list[KernelProbe]:
    capability, detail = _device_capability()
    rows = []
    for kernel in probe_rows():
        if capability is None:
            status, reason = ProbeStatus.NO_DEVICE, detail
        else:
            try:
                symbol = importlib.import_module(kernel.module)
                for part in kernel.symbol.split(".") if kernel.symbol else ():
                    symbol = getattr(symbol, part)
            except Exception as exc:
                status = ProbeStatus.NOT_BUILT
                reason = f"{kernel.module}:{kernel.symbol}: {type(exc).__name__}: {exc}"
            else:
                arch = capability[0] * 10 + capability[1]
                if arch in kernel.architectures:
                    status = ProbeStatus.OK
                    reason = "entry point imported; source allows this architecture; execution/layout not tested"
                else:
                    status = ProbeStatus.UNSUPPORTED_ARCH
                    reason = (
                        f"SM{arch} not in source-backed allowlist {kernel.architectures}"
                        if kernel.architectures else "architecture support unverified; see docs/kernels.md"
                    )
        rows.append(KernelProbe(kernel.family, kernel.key, status, capability, reason))
    return rows


def _summary(kernel_rows: int, role_rows: int) -> str:
    return f"{kernel_rows} kernel rows + {role_rows} role rows"


def _main(argv: list[str] | None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--platform", choices=("sm90", "sm100", "ascend"),
                        help="resolve roles for this platform, regardless of the detected device")
    parser.add_argument("--require-role-table", action="store_true",
                        help="summarize all role fallbacks and fail on native deepseek_v4_1 torch fallbacks")
    parser.add_argument("--json", action="store_true", help="print JSON lines (the default; the required-role summary is text)")
    parser.add_argument("--summary", action="store_true", help="print only `N kernel rows + M role rows`")
    args = parser.parse_args(argv)
    rows = probe()
    capability = rows[0].device_capability if rows else None
    if capability is None:
        roles = probe_roles((args.platform,)) if args.platform else probe_roles()
    else:
        platform = args.platform or _platform(capability)
        statuses = {(row.model_family, row.kernel): row.status.value for row in rows}
        roles = probe_roles((platform,), statuses) if platform else []
    if args.summary:
        print(_summary(len(rows), len(roles)))
        return
    for row in [*rows, *roles]:
        print(json.dumps(asdict(row)))
    if args.require_role_table:
        resolved = sum(role.kernel is not None for role in roles)
        fallbacks = [role for role in roles if role.last_resort_torch]
        labels = []
        for role in fallbacks:
            facts = ",".join(f"{key}={value!r}" for key, value in sorted(role.facts.items()))
            labels.append(f"{role.model_family}/{role.role}[{facts}]")
        print(f"roles: {resolved} resolved, {len(fallbacks)} torch fallbacks: {' '.join(labels) or 'none'}")
        if any(role.model_family == "deepseek_v4_1" for role in fallbacks):
            raise SystemExit(1)


def main() -> None:
    # Preserve the no-argument Python entry point without consuming its caller's CLI arguments.
    _main([])


if __name__ == "__main__":
    _main(None)

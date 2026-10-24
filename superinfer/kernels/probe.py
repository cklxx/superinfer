"""Runtime probe for the kernel matrix in docs/kernels.md.

`python -m superinfer.kernels.probe` imports each kernel package, checks the device's compute
capability against the kernel's supported architectures, and prints one JSON line per matrix row.
With no GPU it still runs and reports every row as `no_device`.
"""

from __future__ import annotations

import enum
import importlib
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


def main() -> None:
    for row in probe():
        print(json.dumps(asdict(row)))


if __name__ == "__main__":
    main()

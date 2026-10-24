"""Runtime probe for the kernel matrix in docs/kernels.md.

`python -m superinfer.kernels.probe` imports each kernel package, checks the device's compute
capability against the kernel's supported architectures, and prints one JSON line per matrix row.
With no GPU it still runs and reports every row as `no_device`.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass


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


def probe() -> list[KernelProbe]:
    raise NotImplementedError("group G")


def main() -> None:
    raise NotImplementedError("group G")


if __name__ == "__main__":
    main()

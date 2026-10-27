"""Where a world > 1 megakernel build finds NVSHMEM and MPI (persistent_kernel.compile; launch-readiness §3).

    python -m superinfer.mpk.adapters.mirage.compile_paths   # one line per file, then COMPILE-PATHS: PASS|FAIL

Each directory resolves in order: the MPK_* environment variable, then what this interpreter has (the
nvidia-nvshmem-cu12 wheel's `nvidia/nvshmem`, `mpicc --showme`), then 63af900's default. nvcc also links
`-lnvshmem_host` and runs `-ccbin=mpic++`, so both are checked too.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULTS = {"nvshmem_inc_path": "/usr/include/nvshmem_12/", "nvshmem_lib_path": "/usr/lib/x86_64-linux-gnu/",
            "mpi_inc_path": "/usr/include/", "mpi_lib_path": "/usr/lib/"}
ENV = {"nvshmem_inc_path": "MPK_NVSHMEM_INC", "nvshmem_lib_path": "MPK_NVSHMEM_LIB",
       "mpi_inc_path": "MPK_MPI_INC", "mpi_lib_path": "MPK_MPI_LIB"}
FILES = {"nvshmem_inc_path": ("nvshmem.h",), "nvshmem_lib_path": ("libnvshmem_device.a", "libnvshmem_host.so"),
         "mpi_inc_path": ("mpi.h",), "mpi_lib_path": ("libmpi.so",)}


def _wheel_nvshmem() -> Path | None:
    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations or []) if spec else []:
        if (Path(root) / "nvshmem/include/nvshmem.h").is_file():
            return Path(root) / "nvshmem"
    return None


def _showme(what: str) -> str | None:
    mpicc = shutil.which("mpicc")
    if mpicc is None:
        return None
    try:
        out = subprocess.run([mpicc, f"--showme:{what}"], capture_output=True, text=True, timeout=30).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return next((d for d in out if (Path(d) / FILES["mpi_inc_path" if what == "incdirs" else "mpi_lib_path"][0])
                 .is_file()), None)


def sources() -> dict[str, tuple[str, str]]:
    """compile()'s four directory arguments, each with where it came from: the env var, `found` or `default`."""
    wheel = _wheel_nvshmem()
    found = {"nvshmem_inc_path": str(wheel / "include") if wheel else None,
             "nvshmem_lib_path": str(wheel / "lib") if wheel else None,
             "mpi_inc_path": _showme("incdirs"), "mpi_lib_path": _showme("libdirs")}
    return {arg: ((os.environ[ENV[arg]], ENV[arg]) if os.environ.get(ENV[arg]) else
                  (found[arg], "found") if found[arg] else (DEFAULTS[arg], "default")) for arg in DEFAULTS}


def resolve() -> dict[str, str]:
    """compile()'s four directory arguments."""
    return {arg: directory for arg, (directory, _) in sources().items()}


def missing(paths: dict[str, str] | None = None) -> list[str]:
    """Every file nvcc needs and cannot find, as `<dir>/<file>`; `mpic++` when it is not on PATH."""
    paths = paths or resolve()
    gone = [str(Path(paths[arg]) / name) for arg, names in FILES.items() for name in names
            if not (Path(paths[arg]) / name).is_file()]
    return gone + ([] if shutil.which("mpic++") else ["mpic++ (nvcc -ccbin)"])


def main() -> int:
    resolved = sources()
    for arg, (directory, source) in resolved.items():
        print(f"COMPILE-PATH {arg} {directory} ({source})")
    gone = missing({arg: directory for arg, (directory, _) in resolved.items()})
    print(f"COMPILE-PATHS: FAIL missing {', '.join(gone)}" if gone else "COMPILE-PATHS: PASS")
    return 1 if gone else 0


if __name__ == "__main__":
    sys.exit(main())

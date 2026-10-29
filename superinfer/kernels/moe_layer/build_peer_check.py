# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the physical peer check and its two deliberate protocol mutants."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--arch", choices=("sm_89", "sm_90a"), default="sm_90a")
    args = p.parse_args()
    compiler = "/usr/local/cuda/bin/nvcc"
    version = subprocess.check_output([compiler, "--version"], text=True)
    if "release 13.0" not in version:
        raise RuntimeError("Use the pinned image CUDA 13.0 compiler")
    args.build_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    header = (root / "peer_protocol.cuh").read_text()
    source = (root / "peer_physical.cu").read_text()
    reuse_guard = "  if (epoch <= 2) return true;"
    assert header.count(reuse_guard) == 1
    variants = {
        "reference": header,
        "skip_reuse": header.replace(reuse_guard, "  return true;"),
        "no_release_fence": header.replace("__threadfence_system();", "").replace(
            "flag.store(epoch, cuda::memory_order_release);",
            "flag.store(epoch, cuda::memory_order_relaxed);",
        ),
    }
    manifest = {"arch": args.arch, "compiler": version, "variants": {}}
    for name, text in variants.items():
        directory = args.build_dir / name
        directory.mkdir()
        (directory / "peer_protocol.cuh").write_text(text)
        kernel = directory / "peer_physical.cu"
        kernel.write_text(source)
        base = [compiler, "-std=c++17", "-O3", f"-arch={args.arch}", str(kernel)]
        library = directory / "peer.so"
        subprocess.run(
            base + ["--shared", "-Xcompiler=-fPIC", "-o", str(library)],
            check=True,
            timeout=60,
        )
        ptx = directory / "peer.ptx"
        subprocess.run(base + ["-ptx", "-o", str(ptx)], check=True, timeout=60)
        code = ptx.read_text()
        required = ("ld.acquire.sys", "st.release.sys", "membar.sys")
        contract = all(instruction in code for instruction in required)
        if contract != (name != "no_release_fence"):
            raise AssertionError(f"Unexpected publication contract: {name} {contract}")
        manifest["variants"][name] = {
            "library": str(library.resolve()),
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "ptx": str(ptx.resolve()),
            "ptx_sha256": hashlib.sha256(ptx.read_bytes()).hexdigest(),
            "publication_contract": contract,
        }
    (args.build_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("PUBLICATION_CONTRACT_PASS: reference contains acquire/release/system fence")
    print("MUTANT_FLAGGED: no_release_fence lacks required PTX publication contract")


if __name__ == "__main__":
    main()

"""Black-box node environment checks with isolated fake CUDA toolkits; no GPU or installations."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def toolkit(root: Path, name: str, version: str, *, rc: int = 0, executable: bool = True) -> Path:
    home = root / name
    nvcc = home / "bin/nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text(f"#!/bin/bash\nprintf '%s\\n' 'Cuda compilation tools, release {version}, V{version}.1'\nexit {rc}\n")
    nvcc.chmod(0o755 if executable else 0o644)
    return home


def main() -> None:
    count = 0
    with tempfile.TemporaryDirectory(prefix="node-cuda-check-") as temp:
        for case in (
            "newest",
            "version-not-name",
            "failed-version",
            "nonexecutable",
            "symlink13",
            "fallback",
            "absent",
            "explicit",
            "bad",
            "empty",
        ):
            root = Path(temp) / case
            root.mkdir()
            expected = ""
            if case in ("newest", "version-not-name", "failed-version", "nonexecutable"):
                expected = str(toolkit(root, "cuda-12.9", "12.9"))
                top = toolkit(
                    root,
                    "cuda-12.10",
                    "13.0" if case == "version-not-name" else "12.10",
                    rc=9 if case == "failed-version" else 0,
                    executable=case != "nonexecutable",
                )
                if case == "newest":
                    expected = str(top)
            elif case == "symlink13":
                (root / "cuda").symlink_to(toolkit(root, "cuda-13.0", "13.0"))
            elif case == "fallback":
                toolkit(root, "cuda-12.9", "13.0")
                expected = str(root / "cuda")
                (root / "cuda").symlink_to(toolkit(root, "real", "12.8"))
            elif case in ("explicit", "bad", "empty"):
                toolkit(root, "cuda-12.8", "12.8")
                expected = str(toolkit(root, "chosen", "13.0")) if case == "explicit" else str(root / "missing") if case == "bad" else ""
            env = {key: value for key, value in os.environ.items() if key not in {"CUDA_HOME", "LD_LIBRARY_PATH"}}
            env.update(CUDA_SEARCH_ROOT=str(root), LD_LIBRARY_PATH="/sentinel/lib")
            if case in ("explicit", "bad", "empty"):
                env["CUDA_HOME"] = expected
            done = subprocess.run(
                ["bash", "-euc", 'source "$1"; env -0', "bash", str(ROOT / "scripts/node-env.sh")],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            exported = dict(item.split("=", 1) for item in done.stdout.split("\0") if "=" in item)
            assert exported["CUDA_HOME"] == expected, (case, exported.get("CUDA_HOME"), expected)
            prefix = f"{expected}/bin:" if expected else ""
            assert exported["PATH"] == f"{prefix}{env['PATH']}:{Path.home()}/.local/bin:{Path.home()}/.cargo/bin", case
            assert exported["LD_LIBRARY_PATH"] == (f"{expected}/lib64:{expected}/lib:/sentinel/lib" if expected else "/sentinel/lib"), case
            count += 1
            # --paths-only reaches the reference launch's shared environment without setup or CUDA.
            (root / "tokenizer.json").write_text("{}")
            python = root / "print-env"
            python.write_text("#!/bin/bash\nenv -0\n")
            python.chmod(0o755)
            reference = subprocess.run(
                ["bash", str(ROOT / "scripts/node-reference-check.sh"), "--paths-only"],
                cwd=root,
                env={**env, "REL": str(root), "PY": str(python), "REF_ENGRAM_TABLE_DIR": ""},
                text=True,
                capture_output=True,
                timeout=30,
                check=True,
            )
            actual = dict(item.split("=", 1) for item in reference.stdout.split("\0") if "=" in item)
            assert actual["CUDA_HOME"] == expected, ("reference", case, actual.get("CUDA_HOME"), expected)
            assert actual["LD_LIBRARY_PATH"] == exported["LD_LIBRARY_PATH"], ("reference", case)
            count += 1
        # Exercise the public preflight's diagnostic, without importing a venv or querying a real GPU.
        tools = Path(temp) / "tools"
        tools.mkdir()
        smi = tools / "nvidia-smi"
        smi.write_text("#!/bin/bash\nexit 1\n")
        smi.chmod(0o755)
        for case in ("absent", "failed-version", "explicit", "bad", "empty"):
            root = Path(temp) / case
            env.update(
                PATH=f"{tools}:{os.environ['PATH']}",
                CUDA_SEARCH_ROOT=str(root),
                PY="/usr/bin/false",
                MODEL_DIR=str(root),
                TMPDIR=str(root / "tmp"),
            )
            env.pop("CUDA_HOME", None)
            if case == "failed-version":
                env["CUDA_HOME"] = str(root / "cuda-12.10")
            elif case in ("explicit", "bad", "empty"):
                env["CUDA_HOME"] = str(root / "chosen") if case == "explicit" else str(root / "missing") if case == "bad" else ""
            done = subprocess.run(
                ["bash", str(ROOT / "scripts/preflight-node.sh"), "single"], cwd=root, env=env, text=True, capture_output=True, timeout=30
            )
            assert done.returncode == 1, (case, done.stdout, done.stderr)
            assert any(line.startswith("FAIL tools:") and "nvcc 12.x at CUDA_HOME=" in line for line in done.stdout.splitlines()), (
                case,
                done.stdout,
            )
            count += 1
    print(f"NODE-CUDA-CHECK: PASS {count} black-box cases; fake toolkits, no GPU")


if __name__ == "__main__":
    main()

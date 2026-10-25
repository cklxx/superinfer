"""Run every small-op microbench in bench/small and print their tables.

Each `bench/small/*.py` other than this file and `_runner.py` is a bench with `main(argv)`. They need
CUDA torch and Triton; the shared server venv has neither, so when torch does not import here and the
worktree has `.venv-gpu` (docs/reports/opt-fuse.md), this re-runs itself under that interpreter.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPU_VENV = HERE.parents[1] / ".venv-gpu"
GPU_PYTHON = GPU_VENV / "bin" / "python"


def benches() -> list[Path]:
    return sorted(path for path in HERE.glob("*.py") if not path.name.startswith("_") and path.name != "run_all.py")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda"])
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--only", nargs="*", default=None, help="bench file stems to run")
    args = parser.parse_args(argv)
    if importlib.util.find_spec("torch") is None:
        if GPU_PYTHON.exists() and Path(sys.prefix).resolve() != GPU_VENV.resolve():  # venvs share one interpreter binary
            print(f"torch is not importable here; re-running under {GPU_PYTHON}", flush=True)
            os.execv(GPU_PYTHON, [str(GPU_PYTHON), __file__, *(argv if argv is not None else sys.argv[1:])])
        print("bench/small needs CUDA torch and Triton: build .venv-gpu (docs/reports/opt-fuse.md)", file=sys.stderr)
        return 2
    import torch

    if not torch.cuda.is_available():
        print("bench/small needs a CUDA device", file=sys.stderr)
        return 2
    sys.path[:0] = [str(HERE), str(HERE.parents[1])]
    failed = []
    for path in benches():
        if args.only is not None and path.stem not in args.only:
            continue
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(f"\n## {path.stem}\n", flush=True)
        if module.main(["--reps", str(args.reps)]) != 0:
            failed.append(path.stem)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

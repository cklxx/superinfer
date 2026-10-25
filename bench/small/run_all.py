"""Run every small-op microbench in bench/small/ and print one table.

Each `bench/small/<op>.py` (not starting with `_`) exposes `OP`. Writes `<out>/<op>.json` per op plus
`<out>/all.json`, and exits 1 if any row fails its correctness check. The ops need torch and Triton; the
shared server venv has neither, so when torch does not import here and the repo has `.venv-gpu`
(docs/reports/opt-fuse.md), this re-runs itself under that interpreter.

    .venv/bin/python bench/small/run_all.py --device cuda [--only rmsnorm,topk]
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPU_VENV = HERE.parents[1] / ".venv-gpu"
GPU_PYTHON = GPU_VENV / "bin" / "python"

if importlib.util.find_spec("torch") is None:
    if GPU_PYTHON.exists() and Path(sys.prefix).resolve() != GPU_VENV.resolve():  # venvs share one interpreter binary
        print(f"torch is not importable here; re-running under {GPU_PYTHON}", file=sys.stderr, flush=True)
        os.execv(GPU_PYTHON, [str(GPU_PYTHON), __file__, *sys.argv[1:]])
    sys.exit("bench/small needs torch and Triton: build .venv-gpu (docs/reports/opt-fuse.md)")

sys.path.insert(0, str(HERE))

import _runner  # noqa: E402


def discover() -> list[_runner.Op]:
    names = sorted(p.stem for p in HERE.glob("*.py") if not p.stem.startswith("_") and p.stem != "run_all")
    return [importlib.import_module(name).OP for name in names]


def main(argv: list[str] | None = None) -> int:
    args = _runner.parse_args(argv)
    only = None if args.only is None else set(args.only.split(","))
    ops = [op for op in discover() if only is None or op.name in only]
    results = []
    for op in ops:
        result = _runner.run(op, args.device, args.iters, args.rounds)
        _runner.write(result, args.out)
        failed = [r for r in result["rows"] if not r["ok"]]
        print(f"[{op.name}] {len(result['rows'])} rows, {len(failed)} failed", file=sys.stderr)
        results.append(result)
    rows = [r for res in results for r in res["rows"]]
    print(_runner.header(results[0]))
    print(_runner.table(rows))
    if fused := _runner.fusion_table(rows):
        print("\nfused kernels against the chains they replace (graph time):\n")
        print(fused)
    summary = {"device": results[0]["device"], "floors": results[0]["floors"], "ops": [r["op"] for r in results],
               "rows": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "all.json").write_text(json.dumps(summary, indent=1) + "\n")
    failed = [r for r in rows if not r["ok"]]
    print(f"{len(rows)} rows over {len(results)} ops, {len(failed)} failed; wrote {args.out}/")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

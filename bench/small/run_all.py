"""Run every small-op microbench in bench/small/ and print one table.

Each `bench/small/<op>.py` (not starting with `_`) exposes `OP`. Writes `<out>/<op>.json` per op plus
`<out>/all.json`, and exits 1 if any row fails its correctness check.

    .venv/bin/python bench/small/run_all.py --device cuda [--only rmsnorm,topk]
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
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
    summary = {"device": results[0]["device"], "floors": results[0]["floors"], "ops": [r["op"] for r in results],
               "rows": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "all.json").write_text(json.dumps(summary, indent=1) + "\n")
    failed = [r for r in rows if not r["ok"]]
    print(f"{len(rows)} rows over {len(results)} ops, {len(failed)} failed; wrote {args.out}/")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

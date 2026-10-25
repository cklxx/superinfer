"""Small-kernel toxicity profiler: one row per kernel of a decode step, ranked by what it costs.

    bench/toxicity.py --family deepseek_v4_1 --shape decode-b1                 # local GPU, shared weights
    bench/toxicity.py --family deepseek_v4_1 --shape decode-b1 --static        # source estimate only, no torch
    bench/toxicity.py --family deepseek_v4_1 --shape decode-b32 --device-only  # H200: distinct weights per layer

Per row: the callee and its call site (file:line, resolved from the source at run time), calls, launches
and bytes per step, the launch-overhead estimate (launches x 3.4 us), the eager bound on the target
(that plus bytes / HBM peak), the graph projection (bytes / HBM peak plus launches at the empty-kernel
graph floor measured here), the time measured on this device inside a replayed CUDA graph and its share
of the step, whether the op survives CUDA-graph capture, and (JSON) the in-tree kernel that already fuses it.

Without a CUDA torch in the running interpreter the script re-executes itself under `.venv-gpu/bin/python`
when that exists, so `.venv/bin/python bench/toxicity.py ...` still measures; otherwise, or with
`--static`, it prints the source estimate alone. `--device-only` refuses to run without a GPU and gives
every layer its own buffers, the shape of a real full-size run. Writes artifacts/toxicity/<family>-<shape>.json.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script: import from the repo root, not from bench/
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import json
from datetime import UTC, datetime
from typing import Any

from bench.tox.model import LAUNCH_US, REPO, TARGET_BW, Shape, build_graph, estimate_rows

GPU_PYTHON = REPO / ".venv-gpu/bin/python"
# The torch indexer fallback allocates ~1.5 GB of transients per 8-row chunk at decode-b32; on a 16 GB card
# the caching allocator fragments into OOM without expandable segments.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


def _has_cuda_torch() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--family", default="deepseek_v4_1")
    p.add_argument("--shape", default="decode-b1", help="decode-b<batch>[-q<tokens per sequence>]")
    p.add_argument("--context", type=int, default=8192, help="live KV tokens per sequence")
    p.add_argument("--max-model-len", type=int, default=131072, help="runtime_max_model_len; sizes block_tables")
    p.add_argument("--layers", type=int, default=None, help="keep only the first N layers (truncated fixture)")
    p.add_argument("--target", choices=sorted(TARGET_BW), default="h200", help="device of the bandwidth bound")
    p.add_argument("--iters", type=int, default=20, help="timed steps (eager and graph)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--static", action="store_true", help="source estimate only; never touches a GPU")
    mode.add_argument("--device-only", action="store_true", help="require a GPU; distinct buffers per layer (full-size run)")
    p.add_argument("--out", type=Path, default=REPO / "artifacts/toxicity")
    p.add_argument("--top", type=int, default=0, help="print only the first N rows (0 = all)")
    p.add_argument("--sort", choices=("est", "proj", "measured"), default="est",
                   help="rank by the eager bound on the target (default), its graph projection, or the time measured here")
    return p.parse_args(argv)


def _fmt_bytes(n: float) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n:.0f} B"


def table(rows: list[dict[str, Any]], measured: bool, top: int) -> str:
    head = ["#", "kernel", "site", "kind", "calls", "launches", "ms/step here", "share here", f"launch ms (x{LAUNCH_US}us)",
            "est ms (eager bound)", "proj ms (graph)", "bytes", "graph"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, r in enumerate(rows[: top or None], 1):
        ms = f"{r['measured_ms']:.3f}" if measured else "-"
        proj = f"{r['proj_ms']:.3f}" if measured else "-"
        share = f"{r['measured_share'] * 100:.1f}%" if measured else f"{r['est_share'] * 100:.1f}%*"
        graph = "ok" if r["graph"] == "ok" else "BREAKS"
        launches = f"{r['launches']}" + ("" if r["launches_source"] == "source" else " (m)")
        kernel = r["kernel"] + (" [torch]" if r["torch_fallback"] else "")
        site = r["site"].removeprefix("deepinfer/model_executor/")
        lines.append(f"| {i} | {kernel} | {site} | {r['kind']} | {r['calls']} | {launches} | {ms} | {share} | "
                     f"{r['launch_ms']:.3f} | {r['est_ms']:.3f} | {proj} | {_fmt_bytes(r['bytes'])} | {graph} |")
    return "\n".join(lines)


def summary(rows: list[dict[str, Any]], run: dict[str, Any] | None) -> str:
    launches = sum(r["launches"] for r in rows)
    est = sum(r["est_ms"] for r in rows)
    out = [f"launches/step {launches}  launch overhead {launches * LAUNCH_US / 1e3:.2f} ms  "
           f"est step (eager bound) {est:.2f} ms  bytes/step {_fmt_bytes(sum(r['bytes'] for r in rows))}"]
    if run is not None:
        out[0] += f"  proj step (graph) {sum(r['proj_ms'] for r in rows):.2f} ms"
    if run is not None:
        s, dev, floor = run["step"], run["device"], run["launch_floor"]
        out.append(f"device {dev['name']} ({dev['capability']}, driver {dev['driver']}, torch {dev['torch']})  "
                   f"eager step {s['eager_ms']:.2f} ms  graph step {s['graph_ms']:.2f} ms (sum of per-op graphs "
                   f"{s['sum_of_ops_graph_ms']:.2f} ms)  kernels {s['kernels']}  "
                   f"empty launch {floor['eager_us']:.2f} us eager / {floor['graph_us']:.2f} us graph")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.static and not _has_cuda_torch():
        if args.device_only and not GPU_PYTHON.exists():
            print("--device-only needs a CUDA torch; none in this interpreter and no .venv-gpu", file=sys.stderr)
            return 2
        if GPU_PYTHON.exists() and Path(sys.prefix).resolve() != GPU_PYTHON.parents[1].resolve():
            print(f"no CUDA torch here; re-running under {GPU_PYTHON.relative_to(REPO)}", flush=True)
            os.execv(str(GPU_PYTHON), [str(GPU_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])
        if args.device_only:
            print("--device-only needs a CUDA torch", file=sys.stderr)
            return 2
        print("no CUDA torch: source estimate only", flush=True)
        args.static = True

    shape = Shape.parse(args.shape)
    graph = build_graph(args.family, shape, args.context, args.max_model_len, args.layers)
    rows = estimate_rows(graph, TARGET_BW[args.target])
    run = None
    if not args.static:
        from bench.tox.device import measure, merge

        run = measure(graph, distinct=args.device_only, iters=args.iters)
        rows = merge(rows, graph, run)
    rows.sort(key=lambda r: -r[{"est": "est_ms", "proj": "proj_ms", "measured": "measured_ms"}[args.sort if run else "est"]])

    print(f"## {args.family} {shape.name}: {shape.tokens} tokens/step, context {args.context}, "
          f"max_model_len {args.max_model_len}, {len(graph.layers)} layers, SM90 kernel profile"
          + ("" if run is None else f", {'distinct' if args.device_only else 'shared'} buffers per layer"))
    print(summary(rows, run))
    print()
    print(table(rows, run is not None, args.top))
    if run is None:
        print("\n* share of the estimated step; no device run")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.family}-{shape.name}.json"
    artifact = {
        "family": args.family, "shape": shape.name, "tokens": shape.tokens, "context": args.context,
        "max_model_len": args.max_model_len, "kernel_profile": graph.platform, "roles": graph.roles,
        "mode": "static" if run is None else ("device-only" if args.device_only else "local"),
        "target": {"name": args.target, "hbm_bytes_per_s": TARGET_BW[args.target], "launch_us": LAUNCH_US},
        "dims": {k: getattr(graph.dims, k) for k in graph.dims.__dataclass_fields__},
        "layers": [{"idx": layer.idx, "kind": layer.kind} for layer in graph.layers],
        "truncated_to_layers": args.layers,
        "device": None if run is None else run["device"],
        "step": None if run is None else {**run["step"], "launch_floor": run["launch_floor"]},
        "unattributed_kernels": None if run is None else run["per_op"].get("(unattributed)", {}).get("kernels", 0),
        "rows": rows,
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path.write_text(json.dumps(artifact, indent=1, default=str) + "\n")
    print(f"\nwrote {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Compare greedy requests across reuse, process boundaries, and a rebuilt runtime.

    python -m superinfer.mpk.adapters.mirage.determinism --output /data/tmp/w4a8-diff
    python -m superinfer.mpk.adapters.mirage.determinism --dry-run --output /data/tmp/w4a8-diff-cpu

The device command requires the full smoke fixture and an SM90 device with room
for it. It never rents a device. The dry run uses a tiny CPU synthetic, retaining
the 2048/256 lengths, and establishes no device result. Both record all output
ids and actual logits separately from the smoke's timings and strict verdict.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from superinfer.mpk.adapters.mirage import single_card as sc


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Read original logits at the first disagreement; never replay a changed prefix."""
    result = sc.token_diff(a["ids"], b["ids"])
    position = result["first_differing_position"]
    result["logits_at_first_difference"] = None
    if position is None or position >= min(result["lengths"]):
        return result
    margins = {}
    for label, record in (("a", a), ("b", b)):
        row = np.load(record["logits_file"], mmap_mode="r")[position]
        if not np.isfinite(row).all():
            raise RuntimeError(f"{label}: incomplete or non-finite diagnostic logits at output {position}")
        best = np.argsort(-row, kind="stable")[:2]
        margins[label] = {"token_id": record["ids"][position], "top_ids": best.tolist(),
                          "top_logits": row[best].tolist(), "margin": float(row[best[0]] - row[best[1]])}
    result["logits_at_first_difference"] = margins
    return result


def _load(model: Path, *, cpu: bool) -> Any:
    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.weights import map_parameters, open_checkpoint

    index = open_checkpoint(model)
    runtime_name = "cpu" if cpu else "mirage"
    vocab = index.config.get("text_config", index.config)["vocab_size"]
    plan = build_v41_graph(index.config, seq_len=sc.PROTOCOL.prompt, max_new=sc.PROTOCOL.out,
                         argmax_tasks=sc._argmax_tasks(vocab, runtime_name))
    rt = bind_runtime(plan, device=runtime_name, max_batch_size=1,
                      max_model_len=sc.PROTOCOL.prompt + sc.PROTOCOL.out,
                      weights=map_parameters(index, plan), config=index.config)
    load_checkpoint(model, rt.load_weight)
    if not cpu:
        rt.kernel(capture_logits=True)
    return rt


def _request(rt: Any, name: str, output: Path, *, cpu: bool) -> dict[str, Any]:
    prompt = sc.prompt_ids(rt.vocab, sc.PROTOCOL.prompt)
    if cpu:
        rows = []
        ids = []
        try:
            row = rt.prefill(0, prompt)
            for i in range(sc.PROTOCOL.out):
                rows.append(np.asarray(row, dtype=np.float32).copy())
                ids.append(int(row.argmax()))
                if i + 1 < sc.PROTOCOL.out:
                    row = rt.decode([0], [ids[-1]], [len(prompt) + i])[0]
        finally:
            rt.free(0)
        logits = np.stack(rows)
    else:
        ids, _ = sc._generate_device(rt, prompt, sc.PROTOCOL.out)
        logits = rt.kernel().meta["logits_trace"].float().cpu().numpy()
    if len(ids) != sc.PROTOCOL.out or logits.shape != (sc.PROTOCOL.out, rt.vocab) or not np.isfinite(logits).all():
        raise RuntimeError(f"{name}: incomplete ids/logits capture; ids {len(ids)}, logits {logits.shape}")
    path = output / f"{name}-logits.npy"
    np.save(path, logits, allow_pickle=False)
    return {"ids": ids, "logits_file": str(path), "runtime": rt.name}


def _dispose(rt: Any, *, cpu: bool) -> None:
    rt.close()
    if not cpu and rt._wired is not None:
        # The generated activation allocations still lack frees (task 13), but
        # finalize the runtime's owned queues/descriptors before the rebuild.
        rt._wired.pk.finalize()


def _worker(model: Path, output: Path, name: str, *, cpu: bool) -> None:
    rt = _load(model, cpu=cpu)
    result = {"a": _request(rt, f"{name}-a", output, cpu=cpu)}
    if name == "process1":
        result["b"] = _request(rt, f"{name}-b", output, cpu=cpu)
    _dispose(rt, cpu=cpu)
    del rt
    gc.collect()
    if not cpu:
        import torch

        torch.cuda.empty_cache()
    if name == "process1":
        rt = _load(model, cpu=cpu)
        result["rebuilt"] = _request(rt, f"{name}-rebuilt", output, cpu=cpu)
        _dispose(rt, cpu=cpu)
    (output / f"{name}.json").write_text(json.dumps(result, allow_nan=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=sc.FIXTURE_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", choices=("process1", "process2"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        _worker(args.fixture, output, args.worker, cpu=args.dry_run)
        return 0
    if args.dry_run:
        from superinfer.mpk.builders.weights import write_synthetic

        model = write_synthetic(output / "tiny", layers=4, experts=8, tiny=True, quant="packed")
    else:
        problem = sc.device_problem(1, sc.fixture_device_bytes())
        if problem:
            print(f"DETERMINISM: UNMEASURED {problem}; no model written or launched", flush=True)
            return 2
        model = sc.ensure_fixture(args.fixture)
    env = {**os.environ, "SUPERINFER_MPK_RUNTIME": "cpu" if args.dry_run else "mirage"}
    for name in ("process1", "process2"):
        command = [sys.executable, "-m", "superinfer.mpk.adapters.mirage.determinism",
                   "--fixture", str(model), "--output", str(output), "--worker", name]
        if args.dry_run:
            command.append("--dry-run")
        subprocess.run(command, env=env, check=True)
    one, two = (json.loads((output / f"process{i}.json").read_text()) for i in (1, 2))
    comparisons = {"same_process": compare(one["a"], one["b"]),
                   "separate_processes": compare(one["a"], two["a"]),
                   "rebuilt_runtime": compare(one["a"], one["rebuilt"])}
    report = {"scope": "tiny CPU synthetic" if args.dry_run else "full fixture on device",
              "prompt": sc.PROTOCOL.prompt, "out": sc.PROTOCOL.out, "position_base": 0,
              "commit": sc._commit(), "comparisons": comparisons,
              "deterministic": all(r["different_ids"] == 0 for r in comparisons.values()),
              "timing_scope": "logits capture enabled; not smoke performance"}
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("TWO-RUN-DIFF " + json.dumps(report, allow_nan=False), flush=True)
    return 0 if report["deterministic"] else 1


if __name__ == "__main__":
    sys.exit(main())

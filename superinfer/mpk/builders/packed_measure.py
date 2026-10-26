"""Measure the packed MPK load against a BF16 load on CPU: peak host bytes, resident weight bytes, and the id stream.

    python -m superinfer.mpk.builders.packed_measure --packed DIR --widened DIR [--ranks 2 8] [--tokens 8]
    python -m superinfer.mpk.builders.packed_measure --release-bytes [--ranks 8]

DIR pairs come from `weights --synthetic ... --quant packed` and `--quant widened` with the same seed: the same values,
stored packed or as their exact BF16 widening. A single-rank load runs in a fresh subprocess on the CPU adapter;
Linux's `clear_refs` resets the process's peak RSS (VmHWM) just before the load, so `peak_host_bytes` (that peak minus
the RSS before the load) covers the load, the fusion and the greedy stream only.

`--ranks N` cuts the plan into N pipeline shards (`builders.shard.shard_plan`) and runs them as `_mpk_ranks.RankGroup`
does in serving: one spawned process per rank, each mapping and loading only its shard. Each rank reports its own peak
host bytes for the load (same clear_refs reset), and rank 0's logits give the stream.

`--release-bytes` writes header-only release-width checkpoints (40 layers, 384 experts; every large tensor a file hole,
no payload read) packed and widened, maps the default plan, and prints the bytes each of N pipeline shards holds and
its HBM bound (weights + its layers' share of the KV cache + the largest op's activations). The
compressor and indexer weights, whose release dtype `docs/checkpoint-v41.md` does not list, are counted at BF16.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[3]
PROMPTS = ([5, 6, 7], [9], [7, 8, 9], [1000, 2000, 9], list(range(3, 40)))
MAX_LEN = 64


def _row_bytes(row: Any) -> bytes:
    return (row.numpy() if hasattr(row, "numpy") else row).tobytes()


def _stream(runner: Any, tokens: int) -> dict[str, Any]:
    """Greedy ids of every prompt, and a sha256 over every logits row, from a runner's prefill/decode."""
    streams, digest = [], hashlib.sha256()
    for prompt in PROMPTS:
        row = runner.prefill(0, prompt)
        ids = [int(row.argmax())]
        digest.update(_row_bytes(row))
        while len(ids) < tokens:
            row = runner.decode([0], [ids[-1]], [len(prompt) + len(ids) - 1])[0]
            ids.append(int(row.argmax()))
            digest.update(_row_bytes(row))
        runner.free(0)
        streams.append(ids)
    return {"streams": streams, "logits_sha256": digest.hexdigest()}


def _child(model: str, tokens: int) -> dict[str, Any]:
    """One single-rank load and stream in this process; runs in a fresh interpreter (see `measure`)."""
    import torch

    from superinfer.engine._mpk_ranks import host_bytes, reset_peak
    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

    torch.set_num_threads(1)
    root = Path(model)
    cfg = json.loads((root / "config.json").read_text())
    plan = build_v41_graph(cfg, seq_len=MAX_LEN - 1, max_new=1, device="cuda")
    pmap = weights.map_parameters(weights.open_checkpoint(root), plan, packed_weights=True)
    before = reset_peak()
    rt = bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=MAX_LEN, weights=pmap, config=cfg)
    load_checkpoint(root, rt.load_weight)
    out = {"model": model, "packed_tensors": len(pmap.packed), "resident_weight_bytes": rt.resident_weight_bytes(),
           "resident_param_bytes": pmap.resident_bytes(), **_stream(rt, tokens)}
    out["peak_host_bytes"] = host_bytes("VmHWM") - before
    return out


def measure(model: Path, *, tokens: int = 8) -> dict[str, Any]:
    run = subprocess.run([sys.executable, "-m", "superinfer.mpk.builders.packed_measure", "--child", str(model),
                          str(tokens)], capture_output=True, text=True, check=False, cwd=_REPO)
    if run.returncode:
        raise RuntimeError(f"measure {model}: {run.stderr.strip().splitlines()[-1]}")
    return json.loads(run.stdout.strip().splitlines()[-1])


def measure_ranks(model: Path, ranks: int, *, tokens: int = 8) -> dict[str, Any]:
    """The plan cut into `ranks` pipeline shards, one spawned CPU process per rank, as `--mpk-pipeline-ranks` serves it."""
    from superinfer.engine._mpk_ranks import RankGroup
    from superinfer.engine._mpk_v41 import map_checkpoint, require_builder
    from superinfer.engine.mpk import MPKEngineConfig
    from superinfer.mpk.builders.bind import RUNTIME_ENV
    from superinfer.mpk.builders.shard import shard_plan

    os.environ[RUNTIME_ENV] = "cpu"
    config = MPKEngineConfig(model_path=str(model), served_model_name="v41", model_family="deepseek_v4_1",
                             max_model_len=MAX_LEN, rank_start_timeout_s=300.0)
    plan, _ = map_checkpoint(config, require_builder())
    group = RankGroup(config, plan, shard_plan(plan, ranks))
    try:
        out = {"model": str(model), "ranks": ranks, **_stream(group, tokens),
               "per_rank": [{key: info[key] for key in ("rank", "peak_host_bytes", "resident_weight_bytes",
                                                        "resident_param_bytes", "packed_tensors")}
                            for info in group.ready]}
    finally:
        group.close()
    return out


def release_bytes(ranks: int) -> dict[str, Any]:
    """Bytes each of `ranks` pipeline shards holds for the release-width default plan, packed and widened."""
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.shard import shard_plan

    out: dict[str, Any] = {"ranks": ranks}
    with tempfile.TemporaryDirectory() as tmp:
        for quant in ("packed", "widened"):
            root = weights.write_synthetic(Path(tmp) / quant, layers=40, experts=384, quant=quant)
            cfg = json.loads((root / "config.json").read_text())
            plan = build_v41_graph(cfg, seq_len=4095, max_new=1, device="cuda")
            index = weights.open_checkpoint(root)
            whole = weights.map_parameters(index, plan, packed_weights=True)
            shards = shard_plan(plan, ranks)
            per = [weights.map_parameters(index, s.plan, packed_weights=True).resident_bytes() for s in shards]
            # HBM bound per rank: its weights at stored width, its layers' share of the plan's KV cache (dense
            # full-context BF16 K and V, above the SWA and compressed caches the sparse plan keeps), and the plan's
            # largest op inputs + outputs. The device runtime's own workspace is not counted.
            layers = cfg["text_config"]["num_hidden_layers"]
            hbm = [w + plan.kv_cache_bytes * len(s.layers) // layers + plan.peak_activation_bytes
                   for w, s in zip(per, shards, strict=True)]
            out[quant] = {"total_bytes": whole.resident_bytes(), "per_shard_bytes": per, "max_shard_bytes": max(per),
                          "per_rank_hbm_bytes": hbm, "max_rank_hbm_bytes": max(hbm),
                          "packed_tensors": len(whole.packed),
                          "shard_layers": [[s.layers[0], s.layers[-1]] if s.layers else [] for s in shards]}
            out["kv_cache_bytes"], out["peak_activation_bytes"] = plan.kv_cache_bytes, plan.peak_activation_bytes
            out["plan_param_bytes_bf16"] = plan.param_bytes
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--child":
        print(json.dumps(_child(argv[1], int(argv[2]))))
        return 0
    p = argparse.ArgumentParser(prog="python -m superinfer.mpk.builders.packed_measure",
                                description=__doc__.split("\n")[0])
    p.add_argument("--packed", type=Path)
    p.add_argument("--widened", type=Path)
    p.add_argument("--ranks", type=int, nargs="+", default=[])
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--release-bytes", action="store_true")
    args = p.parse_args(argv)
    if args.release_bytes:
        for ranks in args.ranks or [8]:
            print(json.dumps(release_bytes(ranks)))
        return 0
    if not (args.packed and args.widened):
        p.error("--packed and --widened, or --release-bytes")
    base = measure(args.widened, tokens=args.tokens)
    one = measure(args.packed, tokens=args.tokens)
    rows = [("widened, 1 rank", base, [base]), ("packed, 1 rank", one, [one])]
    for ranks in args.ranks:
        for label, model in (("widened", args.widened), ("packed", args.packed)):
            got = measure_ranks(model, ranks, tokens=args.tokens)
            rows.append((f"{label}, {ranks} ranks", got, got["per_rank"]))
    for label, row, per in rows:
        same = row["streams"] == base["streams"] and row["logits_sha256"] == base["logits_sha256"]
        print(json.dumps({"case": label, "id_stream": "identical" if same else "DIFFERS",
                          "logits_sha256": row["logits_sha256"][:16],
                          "peak_host_bytes_per_rank": [r["peak_host_bytes"] for r in per],
                          "resident_weight_bytes_per_rank": [r["resident_weight_bytes"] for r in per]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

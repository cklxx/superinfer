"""Measure the packed MPK load against a BF16 load on CPU: peak host bytes, resident weight bytes, and the id stream.

    python -m superinfer.mpk.builders.packed_measure --packed DIR --widened DIR [--world 1 2 4] [--tokens 8]
    python -m superinfer.mpk.builders.packed_measure --release-bytes [--world 8]

DIR pairs come from `weights --synthetic ... --quant packed` and `--quant widened` with the same seed: the same values,
stored packed or as their exact BF16 widening. Each load runs in a fresh subprocess on the CPU adapter. Linux's
`clear_refs` resets the process's peak RSS (VmHWM) just before the load, so the reported peak covers the load, the
fusion and the greedy stream only; `peak_host_bytes` is that peak minus the RSS before the load.

`--world W` (W > 1) measures one rank's process (rank 0 loads only its experts) and, separately, the id stream of all
W ranks joined in one process (expert parallel, each expert computed by its owner).

`--release-bytes` writes header-only release-width checkpoints (40 layers, 384 experts; every large tensor a file hole,
no payload read) packed and widened, maps the default plan, and prints the bytes one rank holds. The compressor and
indexer weights, whose release dtype `docs/checkpoint-v41.md` does not list, are counted at BF16.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[3]
PROMPTS = ([5, 6, 7], [9], [7, 8, 9], [1000, 2000, 9], list(range(3, 40)))
MAX_LEN = 64


def _status(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    raise RuntimeError(f"/proc/self/status has no {field}")


def _child(model: str, rank: int, world: int, tokens: int, stream: bool) -> dict[str, Any]:
    """One load in this process; runs in a fresh interpreter (see `measure`)."""
    import torch

    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

    torch.set_num_threads(1)
    root = Path(model)
    cfg = json.loads((root / "config.json").read_text())
    plan = build_v41_graph(cfg, seq_len=MAX_LEN - 1, max_new=1, device="cuda")
    pmap = weights.map_parameters(weights.open_checkpoint(root), plan, packed_weights=True)
    members = range(world) if stream and world > 1 else [rank]

    def bind(r: int) -> Any:
        return bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=MAX_LEN, weights=pmap, config=cfg,
                            rank=r, world_size=world)

    Path("/proc/self/clear_refs").write_text("5")  # reset VmHWM to the current RSS
    before = _status("VmRSS")
    ranks = []
    for r in members:
        rt = bind(r)
        load_checkpoint(root, rt.load_weight)
        ranks.append(rt)
    held = [rt.resident_weight_bytes() for rt in ranks]
    out: dict[str, Any] = {"model": model, "rank": rank, "world_size": world, "packed_tensors": len(pmap.packed),
                           "resident_weight_bytes": held[0], "map_resident_bytes": ranks[0].weights.resident_bytes()}
    if stream:
        for rt in ranks:
            rt.join(ranks)
        lead, streams, digest = ranks[0], [], hashlib.sha256()
        for prompt in PROMPTS:
            row = lead.prefill(0, prompt)
            ids = [int(row.argmax())]
            digest.update(row.numpy().tobytes())
            while len(ids) < tokens:
                row = lead.decode([0], [ids[-1]], [len(prompt) + len(ids) - 1])[0]
                ids.append(int(row.argmax()))
                digest.update(row.numpy().tobytes())
            lead.free(0)
            streams.append(ids)
        out |= {"streams": streams, "logits_sha256": digest.hexdigest()}
    out["peak_host_bytes"] = _status("VmHWM") - before
    return out


def measure(model: Path, *, rank: int = 0, world: int = 1, tokens: int = 8, stream: bool = True) -> dict[str, Any]:
    run = subprocess.run([sys.executable, "-m", "superinfer.mpk.builders.packed_measure", "--child", str(model), str(rank), str(world), str(tokens),
                          "1" if stream else "0"], capture_output=True, text=True, check=False, cwd=_REPO)
    if run.returncode:
        raise RuntimeError(f"measure {model} rank {rank}/{world}: {run.stderr.strip().splitlines()[-1]}")
    return json.loads(run.stdout.strip().splitlines()[-1])


def release_bytes(world: int) -> dict[str, Any]:
    """Bytes one rank holds for the release-width default plan, packed and widened (header-only checkpoints)."""
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

    out: dict[str, Any] = {"world_size": world}
    with tempfile.TemporaryDirectory() as tmp:
        for quant in ("packed", "widened"):
            root = weights.write_synthetic(Path(tmp) / quant, layers=40, experts=384, quant=quant)
            cfg = json.loads((root / "config.json").read_text())
            plan = build_v41_graph(cfg, seq_len=4095, max_new=1, device="cuda")
            pmap = weights.map_parameters(weights.open_checkpoint(root), plan, packed_weights=True)
            per_rank = [weights.for_rank(pmap, plan, r, world).resident_bytes() for r in range(world)]
            out[quant] = {"total_bytes": pmap.resident_bytes(), "per_rank_bytes": max(per_rank),
                          "packed_tensors": len(pmap.packed)}
            out["plan_param_bytes_bf16"] = plan.param_bytes
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--child":
        model, rank, world, tokens, stream = argv[1:]
        print(json.dumps(_child(model, int(rank), int(world), int(tokens), stream == "1")))
        return 0
    p = argparse.ArgumentParser(prog="python -m superinfer.mpk.builders.packed_measure", description=__doc__.split("\n")[0])
    p.add_argument("--packed", type=Path)
    p.add_argument("--widened", type=Path)
    p.add_argument("--world", type=int, nargs="+", default=[1])
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--release-bytes", action="store_true")
    args = p.parse_args(argv)
    if args.release_bytes:
        for world in args.world:
            print(json.dumps(release_bytes(world)))
        return 0
    if not (args.packed and args.widened):
        p.error("--packed and --widened, or --release-bytes")
    rows = [("widened", measure(args.widened, tokens=args.tokens))]
    for world in args.world:
        rows.append((f"packed world {world} rank 0 load", measure(args.packed, world=world, stream=world == 1,
                                                                  tokens=args.tokens)))
        if world > 1:
            rows.append((f"packed world {world} joined", measure(args.packed, world=world, tokens=args.tokens)))
    base = rows[0][1]
    for label, row in rows:
        same = "streams" in row and row["streams"] == base["streams"] and row["logits_sha256"] == base["logits_sha256"]
        print(json.dumps({"case": label, "peak_host_bytes": row["peak_host_bytes"],
                          "resident_weight_bytes": row["resident_weight_bytes"],
                          "id_stream": "identical" if same else ("not run" if "streams" not in row else "DIFFERS"),
                          "logits_sha256": row.get("logits_sha256", "")[:16]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

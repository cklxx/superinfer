"""Check the run's Engram plan before checkpoint loading; CPU and bundled metadata only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.adapters.mirage.bind import HBM_FRACTION, device_weight_bytes
from superinfer.mpk.adapters.mirage.single_card import release_cut
from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES, build_v41_graph
from superinfer.mpk.builders.engram_subset import parse_layers, subset_line
from superinfer.mpk.builders.weights import FIXTURE_CONFIG, map_parameters, open_checkpoint


def smoke_plan(checkpoint: Path, budget_gb: float, record: Path | None = None) -> int:
    """Audit the exact T6 checkpoint and head subplan using headers only, before any device discovery."""
    if not math.isfinite(budget_gb) or budget_gb <= 0:
        print("REFUSED: smoke weight budget must be finite and positive")
        return 1
    index = open_checkpoint(checkpoint)
    # wire --smoke defaults to prompt [0], tokens 8. H200 uses 128 argmax workers at this vocab size.
    cfg = index.config.get("text_config", index.config)
    tasks = 128 if cfg["vocab_size"] % 128 == 0 else 1
    plan = build_v41_graph(index.config, seq_len=1, max_new=8, argmax_tasks=tasks)
    refusal = None
    try:
        wire.require_engram_support(plan)
    except wire.WiringError as exc:
        refusal = str(exc)
    print(f"smoke checkpoint PASS ({len(index.shards)} shards, {len(index.tensors)} tensors; headers only)")
    print(f"smoke full-plan Engram audit: {refusal or 'no Engram refusal'}")
    head = wire.head_only(plan)
    wire.require_engram_support(head)
    wire.resolve(head)
    pmap = map_parameters(index, head)
    if pmap.unmapped_ops:
        raise ValueError(f"smoke head has unmapped ops: {pmap.unmapped_ops}")
    held = device_weight_bytes(head, pmap)
    print(f"smoke head plan PASS ({len(head.ops)} ops; no Engram lookups; all weights mapped)")
    print(f"PLANNED SMOKE WEIGHTS: {held} B = {held / 1e9:.3f} GB, budget {budget_gb:g} GB")
    if record:
        record.write_text(json.dumps({"checkpoint": str(checkpoint), "full_plan_engram_refusal": refusal,
                                      "head_plan": head.as_json(), "device_weight_bytes": held,
                                      "budget_gb": budget_gb}, indent=2) + "\n")
    if held > budget_gb * 1e9:
        print(f"REFUSED: planned smoke weights {held / 1e9:.3f} GB exceed the {budget_gb:g} GB budget; nothing was loaded")
        return 1
    print("smoke weight budget PASS (nothing loaded)")
    return 0


def release_memory() -> str:
    """The checked-in release's header-derived capacity, including its omitted bf16 Engram tables."""
    text = json.loads(FIXTURE_CONFIG.read_text())["text_config"]
    world = 8
    tables = sum(text["engram_num_embeddings"]) * text["engram_head_dim"] * 2
    # Match the operator sheet's arithmetic on displayed components: 36.32 + 45.78 = 82.10 GiB.
    resident = round(max(release_cut(world)["rank_bytes"]) / 2**30, 2) + round(tables / world / 2**30, 2)
    budget = round(HBM_FRACTION * H200_HBM_BYTES / 2**30, 2)
    return (f"release tables {tables / 2**30:.2f} GiB, {tables / world / 2**30:.2f} GiB per rank over {world}, "
            f"{resident:.2f} GiB of the {budget:.2f} GiB budget, "
            f"{budget - resident:.2f} GiB headroom per rank")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=FIXTURE_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="report the device refusal, continue the CPU rehearsal")
    parser.add_argument("--drop-engram-layers", nargs="?", const=True, default=False, type=parse_layers, metavar="LAYERS")
    parser.add_argument("--record", type=Path, help="write the audited plan, including all omissions")
    parser.add_argument("--ranks", type=int, default=8, help="ranks in the Engram capacity audit")
    parser.add_argument("--smoke-checkpoint", type=Path, help="CPU: audit the generated T6 checkpoint and head-only plan")
    parser.add_argument("--budget-gb", type=float, default=66, help="T6 head-only weight budget, GB")
    args = parser.parse_args(argv)
    if args.smoke_checkpoint:
        if args.dry_run or args.drop_engram_layers or args.config != FIXTURE_CONFIG:
            parser.error("--smoke-checkpoint cannot be combined with --config, --dry-run or --drop-engram-layers")
        return smoke_plan(args.smoke_checkpoint, args.budget_gb, args.record)
    cfg = json.loads(args.config.read_text())
    plan = build_v41_graph(cfg, seq_len=4095, max_new=1, drop_engram_layers=args.drop_engram_layers)
    record = plan.as_json()
    report = None
    if plan.dropped_engram_layers:
        from superinfer.mpk.adapters.mirage.engram_budget import audit_budget

        report = audit_budget(plan, cfg, args.ranks)
        record["engram_budget"] = report
    if args.record:
        args.record.write_text(json.dumps(record, indent=2) + "\n")
    try:
        wire.require_engram_support(plan)
    except wire.WiringError:
        layers = ",".join(map(str, cfg.get("text_config", cfg)["engram_layer_ids"]))
        print(f"REFUSED: Engram layers {layers} lookups not run; {release_memory()}; "
              "use --drop-engram-layers for the named subset" + (" (dry run: device refusal audited)" if args.dry_run else ""))
        return 0 if args.dry_run else 3
    print(subset_line(plan.dropped_engram_layers) if plan.dropped_engram_layers else "Engram preflight: no omitted lookups")
    if report is not None:
        from superinfer.mpk.adapters.mirage.engram_budget import format_budget

        print(format_budget(plan, report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

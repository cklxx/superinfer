"""Check the run's Engram plan before checkpoint loading; CPU and bundled metadata only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.adapters.mirage.bind import HBM_FRACTION
from superinfer.mpk.adapters.mirage.single_card import release_cut
from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES, build_v41_graph
from superinfer.mpk.builders.engram_subset import parse_layers, subset_line
from superinfer.mpk.builders.weights import FIXTURE_CONFIG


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
    args = parser.parse_args(argv)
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

"""Header-only capacity audit: wired task weights plus provisioned BF16 Engram row tables.

The baseline is a memory provision, not an assertion that SM90 Engram is executable.
KV, activations and runtime workspace are outside this weight budget.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from superinfer.mpk.adapters.mirage.bind import HBM_FRACTION, device_weight_bytes
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES, build_v41_graph
from superinfer.mpk.builders.engram_subset import dropped_table_lines, require_drop_records, tables_from_config
from superinfer.mpk.builders.tp_shard import rank_parameters, tp_shards


def _task_bytes(plan: Any, config: dict, world: int) -> list[int]:
    index = weights.release_index(config)
    pmap = weights.map_parameters(index, plan)
    if pmap.unmapped_ops:
        raise ValueError(f"Engram budget: unmapped wired ops {pmap.unmapped_ops}")
    return [device_weight_bytes(shard.plan, rank_parameters(pmap, plan, shard))
            for shard in tp_shards(plan, world, config=config)]


def audit_budget(plan: Any, config: dict, world: int = 8) -> dict[str, Any]:
    """Independently size the baseline and selected plan, then enforce conservation per rank."""
    require_drop_records(plan)
    tables = tables_from_config(config)
    dropped = set(plan.dropped_engram_layers)
    if tuple(table for table in tables if table.layer in dropped) != plan.dropped_engram_tables:
        raise ValueError("Engram budget: dropped table records disagree with config")
    baseline = build_v41_graph(config, batch=plan.batch, seq_len=plan.seq_len, max_new=plan.max_new,
                               dtype=plan.dtype, device=plan.device, include_mtp=plan.include_mtp,
                               weights=plan.weights)
    budget = int(HBM_FRACTION * H200_HBM_BYTES)
    report: dict[str, Any] = {
        "basis": "wired task device weights plus configured BF16 Engram row tables; excludes KV/activations/workspace",
        "world": world, "budget_bytes_per_rank": budget,
        "dropped_layers": list(plan.dropped_engram_layers),
        "tables": [{**asdict(table), "owners": [dict(rank=r, row_start=lo, row_end=hi, table_bytes=size)
                                                for r, lo, hi, size in table.owners(world)]} for table in tables],
    }
    for name, current in (("wired", baseline), ("subset", plan)):
        tasks = _task_bytes(current, config, world)
        active = [table for table in tables if name == "wired" or table.layer not in dropped]
        rows = []
        for rank, task_bytes in enumerate(tasks):
            engram_bytes = sum(table.owners(world)[rank][3] for table in active)
            total = task_bytes + engram_bytes
            rows.append(dict(rank=rank, wired_task_bytes=task_bytes, engram_table_bytes=engram_bytes,
                             total_bytes=total, headroom_bytes=budget - total))
        report[name] = dict(ranks=rows, total_bytes=sum(row["total_bytes"] for row in rows))
    validate_budget(report)
    return report


def validate_budget(report: dict[str, Any]) -> None:
    """Fail on missing owners, mismatched component/printed totals or any lost byte on a rank."""
    world, budget = report["world"], report["budget_bytes_per_rank"]
    if world < 1:
        raise ValueError("Engram budget: rank count must be positive")
    ranks = list(range(world))
    dropped = set(report["dropped_layers"])
    tables = report["tables"]
    layers = [table["layer"] for table in tables]
    if len(set(layers)) != len(layers) or not dropped.issubset(layers):
        raise ValueError("Engram budget: missing or duplicate layer table records")
    for table in tables:
        owners = table["owners"]
        if (table["dtype"] != "bf16" or table["rows"] < 1 or table["head_dim"] < 1
                or [owner["rank"] for owner in owners] != ranks
                or table["table_bytes"] != table["rows"] * table["head_dim"] * 2
                or sum(owner["table_bytes"] for owner in owners) != table["table_bytes"]):
            raise ValueError(f"Engram budget: layer {table['layer']} owner bytes do not sum to its table bytes")
        for owner in owners:
            rank = owner["rank"]
            lo, hi = rank * table["rows"] // world, (rank + 1) * table["rows"] // world
            if (owner["row_start"], owner["row_end"], owner["table_bytes"]) != (lo, hi, (hi - lo) * table["head_dim"] * 2):
                raise ValueError(f"Engram budget: layer {table['layer']} rank {rank} row block disagrees with ownership")
    for name in ("wired", "subset"):
        rows = report[name]["ranks"]
        if [row["rank"] for row in rows] != ranks:
            raise ValueError(f"Engram budget: {name} rank rows are incomplete")
        for row in rows:
            engram = sum(table["owners"][row["rank"]]["table_bytes"] for table in tables
                         if name == "wired" or table["layer"] not in dropped)
            if (row["engram_table_bytes"] != engram
                    or row["total_bytes"] != row["wired_task_bytes"] + engram
                    or row["headroom_bytes"] != budget - row["total_bytes"]):
                raise ValueError(f"Engram budget: {name} rank {row['rank']} component bytes disagree with total/budget")
        if sum(row["total_bytes"] for row in rows) != report[name]["total_bytes"]:
            raise ValueError(f"Engram budget: {name} rank bytes do not sum to stated total")
    for wired, subset in zip(report["wired"]["ranks"], report["subset"]["ranks"], strict=True):
        rank = wired["rank"]
        removed = sum(table["owners"][rank]["table_bytes"] for table in tables if table["layer"] in dropped)
        if subset["total_bytes"] + removed != wired["total_bytes"]:
            raise ValueError(f"Engram budget: rank {rank} subset_bytes + dropped_bytes != wired_bytes "
                             f"({subset['total_bytes']} + {removed} != {wired['total_bytes']})")


def format_budget(plan: Any, report: dict[str, Any]) -> str:
    require_drop_records(plan)
    validate_budget(report)
    if list(plan.dropped_engram_layers) != report["dropped_layers"]:
        raise ValueError("Engram budget: printed omissions disagree with the selected plan")
    for table in plan.dropped_engram_tables:
        recorded = next(row for row in report["tables"] if row["layer"] == table.layer)
        if any(recorded[key] != value for key, value in asdict(table).items()):
            raise ValueError("Engram budget: printed table bytes disagree with the selected plan")
    lines = dropped_table_lines(plan, report["world"])
    lines += [f"MPK weight capacity: {report['basis']}",
              "wired baseline is capacity only; SM90 Engram execution remains refused",
              f"per-rank budget_bytes={report['budget_bytes_per_rank']} (0.85 x {H200_HBM_BYTES})"]
    for name in ("wired", "subset"):
        lines += [f"{name} plan ({report['world']} ranks):",
                  "rank wired_task_bytes engram_table_bytes total_bytes headroom_bytes"]
        for row in report[name]["ranks"]:
            lines.append(" ".join(str(row[key]) for key in
                                  ("rank", "wired_task_bytes", "engram_table_bytes", "total_bytes", "headroom_bytes")))
        lines.append(f"TOTAL {report[name]['total_bytes']}")
    return "\n".join(lines)

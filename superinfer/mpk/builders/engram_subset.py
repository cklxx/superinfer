"""The public name of an explicitly incomplete Engram-free decoder."""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EngramTable:
    layer: int
    rows: int
    head_dim: int
    table_bytes: int
    dtype: str = "bf16"

    def owners(self, world: int) -> tuple[tuple[int, int, int, int], ...]:
        """Rank, row start, row end, bytes; exactly the TP cut's integer row blocks."""
        if world < 1:
            raise ValueError("Engram table ownership needs a positive rank count")
        return tuple((rank, rank * self.rows // world, (rank + 1) * self.rows // world,
                      ((rank + 1) * self.rows // world - rank * self.rows // world) * self.head_dim * 2)
                     for rank in range(world))


def tables_from_config(config: Mapping[str, Any]) -> tuple[EngramTable, ...]:
    cfg = config.get("text_config", config)
    layers = tuple(int(layer) for layer in cfg.get("engram_layer_ids", ()))
    rows = tuple(int(n) for n in cfg.get("engram_num_embeddings", ()))
    dim = int(cfg.get("engram_head_dim", 0))
    if not layers:
        return ()
    if len(layers) != len(rows) or len(set(layers)) != len(layers) or dim < 1 or min(rows, default=0) < 1:
        raise ValueError("Engram table audit needs distinct layers and one positive row count per layer and head dimension")
    return tuple(EngramTable(layer, count, dim, count * dim * 2) for layer, count in zip(layers, rows, strict=True))


def require_drop_records(plan: Any) -> None:
    require_no_dropped_consumers(plan)
    tables = getattr(plan, "dropped_engram_tables", ())
    if tuple(table.layer for table in tables) != tuple(getattr(plan, "dropped_engram_layers", ())):
        raise ValueError("dropped Engram layers lack matching table byte records")
    if any(table.dtype != "bf16" or table.rows < 1 or table.head_dim < 1
           or table.table_bytes != table.rows * table.head_dim * 2 for table in tables):
        raise ValueError("dropped Engram table bytes disagree with the BF16 row layout")


def dropped_table_lines(plan: Any, world: int = 8) -> list[str]:
    require_drop_records(plan)
    lines = []
    for table in plan.dropped_engram_tables:
        owners = " ".join(f"rank={rank}:rows=[{lo},{hi}):bytes={size}" for rank, lo, hi, size in table.owners(world))
        lines.append(f"DROP Engram layer={table.layer} table=layers.{table.layer}.engram.embed.weight "
                     f"dtype={table.dtype} table_bytes={table.table_bytes} owners: {owners}")
    return lines


def parse_layers(value: str) -> tuple[int, ...]:
    """Parse an explicit, nonempty list; the bare flag still selects all configured layers."""
    try:
        layers = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Engram layers must be comma-separated integers") from exc
    if not layers or min(layers) < 0 or len(set(layers)) != len(layers):
        raise argparse.ArgumentTypeError("Engram layers must be distinct nonnegative integers")
    return layers


def select_layers(config: Mapping[str, Any], request: bool | Sequence[int]) -> tuple[int, ...]:
    cfg = config.get("text_config", config)
    configured = tuple(int(layer) for layer in cfg.get("engram_layer_ids", ()))
    if len(set(configured)) != len(configured):
        raise ValueError("Engram config contains duplicate layer IDs")
    selected = configured if request is True else tuple(request) if request else ()
    if len(set(selected)) != len(selected) or any(layer not in configured for layer in selected):
        raise ValueError(f"dropped Engram layers {selected} must be distinct configured layers {configured}")
    return tuple(layer for layer in configured if layer in selected)


def require_no_dropped_consumers(plan: Any) -> None:
    """A claimed omission cannot retain a consumer, even with incomplete module metadata."""
    dropped = set(getattr(plan, "dropped_engram_layers", ()))
    consumers = dropped.intersection(getattr(plan, "engram_layer_ids", ()))
    for op in plan.ops:
        operands = (*op.inputs, *op.outputs, *op.weights)
        if op.layer in dropped and (op.name.startswith("engram_") or op.stage == "engram"
                                    or any(key.startswith("engram") for key in operands)):
            consumers.add(op.layer)
    if consumers:
        raise ValueError(f"dropped Engram layers {','.join(map(str, sorted(consumers)))} still have a wired consumer")


def subset_line(layers: Sequence[int]) -> str:
    """Name the lookup layers deliberately omitted from an Engram-free run."""
    return f"ENGRAM-FREE SUBSET: layers {','.join(map(str, layers))} lookups not run"


def table_bytes_per_rank(config: Mapping[str, Any], layers: Sequence[int], world: int) -> list[int]:
    """Excluded bf16 table capacity at each rank's row boundaries; no allocation or weight read."""
    if world < 1:
        raise ValueError("Engram table accounting needs at least one rank")
    text = config.get("text_config", config)
    tables = dict(zip(text.get("engram_layer_ids", ()), text.get("engram_num_embeddings", ()), strict=True))
    rows = [int(tables[layer]) for layer in layers]
    width = int(text["engram_head_dim"]) * 2
    return [sum(((rank + 1) * n // world - rank * n // world) * width for n in rows) for rank in range(world)]

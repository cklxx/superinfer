"""The public name of an explicitly incomplete Engram-free decoder."""

import argparse
from collections.abc import Mapping, Sequence
from typing import Any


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

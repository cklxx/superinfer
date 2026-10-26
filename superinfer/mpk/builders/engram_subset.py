"""The public name of an explicitly incomplete Engram-free decoder."""

from collections.abc import Mapping, Sequence
from typing import Any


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

"""The public name of an explicitly incomplete Engram-free decoder."""

from collections.abc import Sequence


def subset_line(layers: Sequence[int]) -> str:
    """Name the lookup layers deliberately omitted from an Engram-free run."""
    return f"ENGRAM-FREE SUBSET: layers {','.join(map(str, layers))} lookups not run"

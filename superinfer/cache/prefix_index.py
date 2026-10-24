"""Prefix cache index. Replaces SGLang's RadixCache.

DeepInfer's KV is paged in fixed blocks (`EngineInfo.block_size` tokens, 128 for DeepSeek-V4.1)
plus one fixed-size per-sequence state slot (SWA window, or the recurrent state of linear-attention
layers). A token-level radix tree buys nothing at block granularity, and it cannot express the
second condition a hit needs: a reusable state checkpoint at the hit boundary. So the index is a
hash chain over full blocks (the same scheme the DeepSeek KV store matches on) plus a set of
block boundaries at which a state checkpoint exists.

Hit policy (doc/inference_deployment_qa.md "KV cache hits and recomputation"), for a prompt of L tokens:
    cap  = L - spec.prefix_tail_margin, rounded down to a block boundary
    L1   = longest chained block prefix <= cap
    hit  = L1 if a state checkpoint exists at a boundary in (L1 - block_size, L1]
           else L1 - block_size  (SWA_WINDOW: replay one block; RECURRENT: walk back to the nearest checkpoint)

One index per DP rank: block ids are rank-local.
"""

from __future__ import annotations

from dataclasses import dataclass

from superinfer.models.registry import StateKind


@dataclass(frozen=True, slots=True)
class PrefixHit:
    num_tokens: int  # tokens served from cache; a multiple of block_size
    block_ids: tuple[int, ...]  # rank-local KV block ids, len == num_tokens // block_size
    state_slot: int | None  # state-cache slot holding the checkpoint at num_tokens; None when num_tokens == 0


def chain_hashes(token_ids: tuple[int, ...], block_size: int) -> list[int]:
    """64-bit chained hash per full block: h[i] = H(h[i-1], tokens[i*bs:(i+1)*bs]). Partial tail block ignored."""
    raise NotImplementedError("group D")


class PrefixIndex:
    def __init__(self, block_size: int, state_kind: StateKind, tail_margin: int, capacity_blocks: int) -> None:
        raise NotImplementedError("group D")

    def lookup(self, token_ids: tuple[int, ...]) -> PrefixHit:
        """Apply the hit policy above. Pins the returned blocks and slot until `release`."""
        raise NotImplementedError("group D")

    def release(self, hit: PrefixHit) -> None:
        raise NotImplementedError("group D")

    def insert(self, token_ids: tuple[int, ...], block_ids: tuple[int, ...], checkpoints: dict[int, int]) -> None:
        """Record a finished (or prefilled) sequence. `checkpoints` maps a block boundary (tokens) to the
        state slot holding the checkpoint there."""
        raise NotImplementedError("group D")

    def evict(self, num_blocks: int) -> tuple[list[int], list[int]]:
        """LRU-evict unpinned leaf blocks. Returns (freed block ids, freed state slots) for the engine to release."""
        raise NotImplementedError("group D")

    def clear(self) -> tuple[list[int], list[int]]:
        """Drop every unpinned entry (POST /cache/flush)."""
        raise NotImplementedError("group D")

    @property
    def num_cached_blocks(self) -> int:
        raise NotImplementedError("group D")

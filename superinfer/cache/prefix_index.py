"""Rank-local prefix metadata; this module owns no device memory.

Only complete blocks below floor((L - tail_margin) / block_size) can hit.
SWA_WINDOW uses a checkpoint at the matched boundary, otherwise replays one
block with no state slot. RECURRENT walks back to the nearest checkpoint;
it cannot reconstruct recurrent state by replaying one arbitrary block.

insert never silently frees engine allocations: call evict before inserting if
capacity is exhausted. Conflicting mappings must be evicted before replacement.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from superinfer.models.registry import StateKind


@dataclass(frozen=True, slots=True)
class PrefixHit:
    num_tokens: int
    block_ids: tuple[int, ...]
    state_slot: int | None


def chain_hashes(token_ids: tuple[int, ...], block_size: int) -> list[int]:
    """Stable 64-bit BLAKE2 hash chain; ignore a partial final block."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    result = []
    previous = bytes(8)
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        digest = hashlib.blake2b(digest_size=8, person=b"superinfer")
        digest.update(previous)
        for token in token_ids[start:start + block_size]:
            if not isinstance(token, int) or token < 0:
                raise ValueError("token ids must be nonnegative integers")
            encoded = str(token).encode("ascii")
            digest.update(len(encoded).to_bytes(4, "little"))
            digest.update(encoded)
        previous = digest.digest()
        result.append(int.from_bytes(previous, "little"))
    return result


@dataclass(slots=True)
class _Block:
    block_id: int
    parent: int | None
    state_slot: int | None = None
    children: set[int] = field(default_factory=set)
    pins: int = 0
    used: int = 0


class PrefixIndex:
    def __init__(self, block_size: int, state_kind: StateKind, tail_margin: int, capacity_blocks: int) -> None:
        if block_size <= 0 or tail_margin < 0 or capacity_blocks < 0:
            raise ValueError("invalid prefix index dimensions")
        self._block_size = block_size
        self._state_kind = StateKind(state_kind)
        self._tail_margin = tail_margin
        self._capacity = capacity_blocks
        self._blocks: dict[int, _Block] = {}
        self._clock = 0
        self._hits: dict[int, tuple[PrefixHit, tuple[int, ...]]] = {}

    def lookup(self, token_ids: tuple[int, ...]) -> PrefixHit:
        cap = max(0, len(token_ids) - self._tail_margin) // self._block_size
        keys = []
        for key in chain_hashes(token_ids, self._block_size)[:cap]:
            if key not in self._blocks:
                break
            keys.append(key)
        if keys and self._state_kind == StateKind.SWA_WINDOW:
            if self._blocks[keys[-1]].state_slot is None:
                keys.pop()
                slot = self._blocks[keys[-1]].state_slot if keys else None
            else:
                slot = self._blocks[keys[-1]].state_slot
        else:
            while keys and self._blocks[keys[-1]].state_slot is None:
                keys.pop()
            slot = self._blocks[keys[-1]].state_slot if keys else None
        self._clock += 1
        for key in keys:
            self._blocks[key].pins += 1
            self._blocks[key].used = self._clock
        hit = PrefixHit(len(keys) * self._block_size,
                        tuple(self._blocks[key].block_id for key in keys), slot if keys else None)
        if keys:
            self._hits[id(hit)] = (hit, tuple(keys))
        return hit

    def release(self, hit: PrefixHit) -> None:
        record = self._hits.pop(id(hit), None)
        if record is None or record[0] is not hit:
            return
        for key in record[1]:
            self._blocks[key].pins -= 1

    def insert(self, token_ids: tuple[int, ...], block_ids: tuple[int, ...], checkpoints: dict[int, int]) -> None:
        hashes = chain_hashes(token_ids, self._block_size)
        if len(block_ids) > len(hashes) or len(set(block_ids)) != len(block_ids) or any(b < 0 for b in block_ids):
            raise ValueError("block_ids must identify distinct complete blocks")
        hashes = hashes[:len(block_ids)]
        if any(boundary <= 0 or boundary % self._block_size or boundary > len(hashes) * self._block_size
               or slot < 0 for boundary, slot in checkpoints.items()):
            raise ValueError("checkpoints must refer to stored block boundaries")
        new_count = sum(key not in self._blocks for key in hashes)
        if len(self._blocks) + new_count > self._capacity:
            raise BufferError("prefix index capacity exceeded; evict blocks first")
        by_block = {node.block_id: key for key, node in self._blocks.items()}
        by_slot = {node.state_slot: key for key, node in self._blocks.items() if node.state_slot is not None}
        for index, (key, block_id) in enumerate(zip(hashes, block_ids)):
            old = self._blocks.get(key)
            slot = checkpoints.get((index + 1) * self._block_size)
            if old and (old.block_id != block_id or (slot is not None and old.state_slot not in (None, slot))):
                raise ValueError("conflicting cached mapping; evict before replacement")
            if block_id in by_block and by_block[block_id] != key:
                raise ValueError("block id already belongs to another prefix")
            if slot is not None and slot in by_slot and by_slot[slot] != key:
                raise ValueError("state slot already belongs to another boundary")
            if slot is not None:
                by_slot[slot] = key
        self._clock += 1
        parent = None
        for index, (key, block_id) in enumerate(zip(hashes, block_ids)):
            node = self._blocks.setdefault(key, _Block(block_id, parent))
            if parent is not None:
                self._blocks[parent].children.add(key)
            slot = checkpoints.get((index + 1) * self._block_size)
            if slot is not None:
                node.state_slot = slot
            node.used = self._clock
            parent = key

    def evict(self, num_blocks: int) -> tuple[list[int], list[int]]:
        if num_blocks < 0:
            raise ValueError("num_blocks must be nonnegative")
        blocks, slots = [], []
        while len(blocks) < num_blocks:
            candidates = [(node.used, key) for key, node in self._blocks.items() if not node.pins and not node.children]
            if not candidates:
                break
            _, key = min(candidates)
            node = self._blocks.pop(key)
            blocks.append(node.block_id)
            if node.state_slot is not None:
                slots.append(node.state_slot)
            if node.parent is not None:
                self._blocks[node.parent].children.remove(key)
        return blocks, slots

    def clear(self) -> tuple[list[int], list[int]]:
        return self.evict(len(self._blocks))

    @property
    def num_cached_blocks(self) -> int:
        return len(self._blocks)

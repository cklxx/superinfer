from __future__ import annotations

import os
import subprocess
import sys

import pytest

from superinfer.cache.prefix_index import PrefixHit, PrefixIndex, chain_hashes
from superinfer.models.registry import StateKind


def test_chain_stable_chained_and_ignores_partial_tail():
    tokens = tuple(range(9))
    hashes = chain_hashes(tokens, 2)
    assert len(hashes) == 4
    assert all(0 <= value < 2**64 for value in hashes)
    assert hashes == chain_hashes(tokens[:-1], 2)
    assert hashes[0] == chain_hashes((0, 1, 99, 3), 2)[0]
    assert hashes[1:] != chain_hashes((0, 99) + tokens[2:], 2)[1:]
    script = "from superinfer.cache.prefix_index import chain_hashes; print(chain_hashes(tuple(range(9)), 2))"
    output = subprocess.check_output([sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": "random"}, text=True)
    assert output.strip() == str(hashes)


@pytest.mark.parametrize("block_size", [0, -1])
def test_invalid_hash_block_size(block_size):
    with pytest.raises(ValueError):
        chain_hashes((1,), block_size)


@pytest.mark.parametrize("kind", list(StateKind))
def test_tail_margin_134_and_full_block_cap(kind):
    cache = PrefixIndex(128, kind, 134, 10)
    tokens = tuple(range(1024))
    cache.insert(tokens, tuple(range(8)), {128 * i: 100 + i for i in range(1, 9)})
    hit = cache.lookup(tokens)
    assert hit == PrefixHit(768, tuple(range(6)), 106)
    cache.release(hit)
    assert cache.lookup(tokens[:134]) == PrefixHit(0, (), None)


@pytest.mark.parametrize("kind,expected,slot", [
    (StateKind.SWA_WINDOW, 6, None), (StateKind.RECURRENT, 2, 100),
])
def test_missing_checkpoint_replays_or_walks_back(kind, expected, slot):
    cache = PrefixIndex(2, kind, 0, 10)
    tokens = tuple(range(8))
    cache.insert(tokens, (10, 11, 12, 13), {2: 100})
    assert cache.lookup(tokens) == PrefixHit(expected, tuple(range(10, 10 + expected // 2)), slot)


@pytest.mark.parametrize("kind", list(StateKind))
def test_checkpoint_one_block_early_is_not_a_full_hit(kind):
    cache = PrefixIndex(2, kind, 0, 10)
    tokens = tuple(range(8))
    cache.insert(tokens, (10, 11, 12, 13), {6: 100})
    assert cache.lookup(tokens).num_tokens == 6


@pytest.mark.parametrize("kind", list(StateKind))
def test_pin_counts_and_clear_free_every_unpinned_block(kind):
    cache = PrefixIndex(2, kind, 0, 10)
    tokens = tuple(range(8))
    cache.insert(tokens, (10, 11, 12, 13), {4: 100, 8: 101})
    first = cache.lookup(tokens[:4])
    second = cache.lookup(tokens[:4])
    blocks, slots = cache.clear()
    assert set(blocks) == {12, 13} and slots == [101]
    cache.release(first)
    assert cache.evict(100) == ([], [])
    cache.release(first)  # a duplicate release cannot unpin another reader
    assert cache.clear() == ([], [])
    cache.release(PrefixHit(4, (10, 11), 100))  # an equal value is not an acquired lease
    assert cache.clear() == ([], [])
    cache.release(second)
    blocks, slots = cache.clear()
    assert set(blocks) == {10, 11} and slots == [100]
    assert cache.num_cached_blocks == 0


def test_shared_prefix_and_leaf_lru():
    cache = PrefixIndex(2, StateKind.RECURRENT, 0, 10)
    cache.insert((1, 2, 3, 4), (10, 11), {4: 100})
    cache.insert((1, 2, 5, 6), (10, 12), {4: 101})
    hit = cache.lookup((1, 2, 3, 4))
    cache.release(hit)
    assert cache.num_cached_blocks == 3
    assert cache.evict(1) == ([12], [101])
    assert cache.lookup((1, 2, 3, 4)).num_tokens == 4


def test_capacity_is_atomic_and_frees_are_explicit():
    cache = PrefixIndex(2, StateKind.RECURRENT, 0, 2)
    cache.insert((1, 2, 3, 4), (10, 11), {4: 100})
    with pytest.raises(BufferError):
        cache.insert((5, 6), (12,), {2: 101})
    assert cache.num_cached_blocks == 2
    assert cache.evict(1) == ([11], [100])
    cache.insert((5, 6), (12,), {2: 101})
    assert cache.num_cached_blocks == 2


@pytest.mark.parametrize("blocks,checkpoints", [
    ((10, 11, 12), {}), ((10, 10), {}), ((-1,), {}),
    ((10,), {3: 5}), ((10,), {4: 5}), ((10,), {2: -1}), ((10, 11), {2: 5, 4: 5}),
])
def test_invalid_insert_is_atomic(blocks, checkpoints):
    cache = PrefixIndex(2, StateKind.RECURRENT, 0, 10)
    with pytest.raises(ValueError):
        cache.insert((1, 2, 3, 4), blocks, checkpoints)
    assert cache.num_cached_blocks == 0


def test_conflicting_mapping_does_not_replace_live_blocks_or_state():
    cache = PrefixIndex(2, StateKind.RECURRENT, 0, 10)
    cache.insert((1, 2), (10,), {2: 100})
    hit = cache.lookup((1, 2))
    for tokens, blocks, checkpoints in [((1, 2), (11,), {}), ((1, 2), (10,), {2: 101}),
                                        ((3, 4), (10,), {}), ((3, 4), (11,), {2: 100})]:
        with pytest.raises(ValueError):
            cache.insert(tokens, blocks, checkpoints)
    assert cache.num_cached_blocks == 1
    assert cache.clear() == ([], [])
    cache.release(hit)
    assert cache.clear() == ([10], [100])


@pytest.mark.parametrize("args", [(0, StateKind.SWA_WINDOW, 0, 1), (2, StateKind.RECURRENT, -1, 1),
                                   (2, StateKind.RECURRENT, 0, -1)])
def test_invalid_dimensions(args):
    with pytest.raises(ValueError):
        PrefixIndex(*args)


def test_empty_index_and_negative_eviction():
    cache = PrefixIndex(2, StateKind.RECURRENT, 0, 0)
    assert cache.lookup((1, 2)) == PrefixHit(0, (), None)
    assert cache.clear() == ([], [])
    with pytest.raises(ValueError):
        cache.evict(-1)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU equivalence of the sharded Markov selection against the replicated one.

`check_markov_shard.py` is the bitwise gate, but it needs a GPU and it only
ever splits the vocabulary as `V // tp`, an exact division (129280 / 4). Two
things therefore have no check at all:

* the **tie rule** across ranks. The reduction breaks ties twice (blocks within
  a rank, then ranks in `global_pick`) and CLAIMS.md says the lowest *global
  vocabulary id* wins. `global_pick` actually breaks ties on the lowest *rank*,
  which is the same thing only because shards are assigned in increasing
  vocabulary order. Nothing pins that.
* a **non-multiple split**. `V // tp` truncates: at V=23, tp=4 it gives shards
  of 5 and covers 20 of 23 ids, so the top three are unreachable and the argmax
  is silently wrong whenever the winner lives there.

This module models the selection in pure Python -- no torch, no GPU -- and
asserts that the per-rank shard GEMV plus the cross-rank argmax exchange picks
the same token as the full replicated GEMV.

**Scope, and read this before trusting a green run.** This is an executable
specification of the selection rule, not a test of the kernel: it reimplements
the reduction in Python instead of importing `markov_shard.py`, because the
real thing is Triton and needs a GPU. So it will *not* catch a regression in
the kernel -- flipping `return_indices_tie_break_left` in `_global_pick_kernel`
leaves these tests green. What it pins is what the rule has to be, which is the
thing CLAIMS.md asserts in prose and nothing currently checks.

It is also not a numerics check: the noise is a deterministic stand-in, not
vLLM's `gumbel_noised_argmax`, and bf16 rounding is modelled rather than the
kernel's summation order. Bitwise agreement with stock stays
`check_markov_shard.py`'s job on device. Equivalence needs only that both paths
draw the same noise for the same global id, the property the local-key mutant
breaks.
"""

from __future__ import annotations

import random
import struct

import pytest

# The kernel reduces the shard in BLOCK_V-wide blocks and then reduces the
# blocks. Narrow here so the multi-block path runs at test-sized vocabularies.
BLOCK_V = 4
MASK64 = (1 << 64) - 1


def bf16(x: float) -> float:
    """Round to bfloat16, nearest-even, as the kernel stores it."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if (bits & 0xFFFF0000) == 0x7F800000 and (bits & 0x0000FFFF):
        return x  # NaN payload, leave alone
    if bits & 0xFFFF:
        bits = (bits + 0x8000 + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def noise(seed: int, pos: int, vocab_id: int) -> float:
    """Stand-in for the Gumbel noise, keyed by the *global* vocabulary id.

    Two properties matter: it is a pure function of the global id, and distinct
    ids get distinct values, so a token chosen under noise is unambiguous.
    """
    h = (seed * 0x9E3779B97F4A7C15) ^ (pos * 0xBF58476D1CE4E5B9)
    h = (h ^ (vocab_id * 0x94D049BB133111EB)) & MASK64
    h ^= h >> 31
    return ((h * 0x2545F4914F6CDD1D & MASK64) >> 11) / float(1 << 53)


def shard_bounds(vocab: int, world: int) -> list[tuple[int, int]]:
    """Contiguous, monotonic, covering shard ranges: the ceil split, not `V // tp`.

    Monotonicity makes `global_pick`'s lowest-rank tie-break equal to
    lowest-global-id; covering makes the sharded argmax a whole-vocabulary one.
    """
    size = -(-vocab // world)
    bounds = []
    for rank in range(world):
        lo = min(rank * size, vocab)
        bounds.append((lo, min(lo + size, vocab)))
    return bounds


def row_logits(base, w1_row, w2, lo: int, hi: int) -> list[float]:
    """bf16(base + bf16(w1[prev] @ w2.T)) over ids [lo, hi), as the kernel does."""
    out = []
    for v in range(lo, hi):
        bias = bf16(sum(a * b for a, b in zip(w1_row, w2[v])))
        out.append(bf16(base[v] + bias))
    return out


def _score(logit: float, seed: int, pos: int, vocab_id: int, temp: float) -> float:
    """Greedy at temperature 0, otherwise the noised score."""
    if temp == 0.0:
        return logit
    return logit / temp + noise(seed, pos, vocab_id)


def _argmax(scores, lowest_id_wins: bool = True) -> tuple[float, int]:
    """Max by value, ties to the lowest id (or the highest, for the mutant)."""
    best_val, best_id = scores[0]
    for val, vid in scores[1:]:
        if val > best_val or (val == best_val and (vid < best_id) == lowest_id_wins):
            best_val, best_id = val, vid
    return best_val, best_id


def replicated_pick(base, w1_row, w2, seed, pos, temp, *, lowest_id_wins=True) -> int:
    """Stock: one argmax over the full replicated vocabulary."""
    vocab = len(base)
    logits = row_logits(base, w1_row, w2, 0, vocab)
    scores = [(_score(logits[v], seed, pos, v, temp), v) for v in range(vocab)]
    return _argmax(scores, lowest_id_wins)[1]


def sharded_pick(
    base,
    w1_row,
    w2,
    seed,
    pos,
    temp,
    world,
    *,
    bounds=None,
    local_noise_keys=False,
    lowest_id_wins=True,
    lowest_rank_wins=True,
) -> int:
    """Per-rank shard reduce, then the cross-rank exchange and global pick.

    Mirrors the reductions in `markov_shard.py`: blocks within a shard, blocks
    to the rank's exchange slot, then ranks in `global_pick`. The exchange is
    the list of per-rank (value, id) pairs the zero-padded sum all-reduce
    delivers.
    """
    vocab = len(base)
    if bounds is None:
        bounds = shard_bounds(vocab, world)
    exchange = []
    for lo, hi in bounds:
        if lo >= hi:
            exchange.append((float("-inf"), 0))
            continue
        logits = row_logits(base, w1_row, w2, lo, hi)
        blocks = []
        for start in range(0, hi - lo, BLOCK_V):
            block = []
            for local in range(start, min(start + BLOCK_V, hi - lo)):
                # The mutant drops the offset, so two shards draw equal noise.
                key = local if local_noise_keys else lo + local
                block.append((_score(logits[local], seed, pos, key, temp), lo + local))
            blocks.append(_argmax(block, lowest_id_wins))
        exchange.append(_argmax(blocks, lowest_id_wins))

    best_val, best_tok = exchange[0]
    for val, tok in exchange[1:]:
        if val > best_val or (val == best_val and not lowest_rank_wins):
            best_val, best_tok = val, tok
    return best_tok


def make_case(vocab: int, rank_dim: int = 4, seed: int = 1234):
    """Small deterministic weights and base logits; stdlib keeps this torch-free."""
    rng = random.Random(seed)
    base = [bf16(rng.uniform(-3.0, 3.0)) for _ in range(vocab)]
    w1_row = [bf16(rng.uniform(-0.5, 0.5)) for _ in range(rank_dim)]
    w2 = [
        [bf16(rng.uniform(-0.08, 0.08)) for _ in range(rank_dim)] for _ in range(vocab)
    ]
    return base, w1_row, w2


def zero_bias(vocab: int, rank_dim: int = 4):
    """A w2 of zeros, so the base logits alone decide and ties are exact."""
    return [[0.0] * rank_dim for _ in range(vocab)]


SPLITS = [(16, 4), (23, 4), (23, 3), (17, 8), (5, 8), (129, 4)]
UNEVEN = [(16, 4), (23, 4), (23, 3), (17, 8)]


@pytest.mark.parametrize("vocab,world", SPLITS)
@pytest.mark.parametrize("temp", [0.0, 0.7, 1.0])
def test_sharded_selection_matches_replicated(vocab, world, temp):
    """Shard reduce plus exchange picks what the full-vocabulary argmax picks.

    The non-multiple cases are the ones `check_markov_shard.py` cannot reach.
    """
    base, w1_row, w2 = make_case(vocab)
    for pos in (0, 7, 199999):
        assert replicated_pick(base, w1_row, w2, 99, pos, temp) == sharded_pick(
            base, w1_row, w2, 99, pos, temp, world
        ), f"vocab={vocab} world={world} temp={temp} pos={pos}"


@pytest.mark.parametrize("vocab,world", UNEVEN)
def test_shards_cover_the_vocabulary_exactly_once(vocab, world):
    """Covering and monotonic: what the tie rule and the argmax both rest on."""
    bounds = shard_bounds(vocab, world)
    assert [v for lo, hi in bounds for v in range(lo, hi)] == list(range(vocab))
    assert bounds == sorted(bounds)


@pytest.mark.parametrize("vocab,world", UNEVEN)
def test_a_tie_across_a_shard_boundary_goes_to_the_lowest_id(vocab, world):
    """Equal maxima straddling every boundary; the lowest global id must win."""
    base, w1_row, _ = make_case(vocab)
    w2 = zero_bias(vocab)
    for lo, hi in shard_bounds(vocab, world)[1:]:
        if lo >= hi:
            continue
        tied = list(base)
        tied[lo - 1] = tied[lo] = 60.0
        assert sharded_pick(tied, w1_row, w2, 99, 5, 0.0, world) == lo - 1
        assert replicated_pick(tied, w1_row, w2, 99, 5, 0.0) == lo - 1


def test_a_tie_inside_one_shard_goes_to_the_lowest_id():
    """The rule has to hold for the block reduce, not just the cross-rank one."""
    vocab, world = 23, 4
    base, w1_row, _ = make_case(vocab)
    tied = list(base)
    tied[1] = tied[2] = tied[5] = 60.0  # 1 and 2 share a block, 5 is in the next
    assert sharded_pick(tied, w1_row, zero_bias(vocab), 99, 5, 0.0, world) == 1


# The mutants below each break one property above. A mutant that still passes
# means the test is not testing what it claims to.


def test_mutant_reversed_tie_rule_fails():
    """Required mutant: highest id wins. Must disagree with the replicated pick."""
    vocab, world = 23, 4
    base, w1_row, _ = make_case(vocab)
    w2 = zero_bias(vocab)
    disagreed = False
    for lo, hi in shard_bounds(vocab, world)[1:]:
        if lo >= hi:
            continue
        tied = list(base)
        tied[lo - 1] = tied[lo] = 60.0
        good = replicated_pick(tied, w1_row, w2, 99, 5, 0.0)
        mutant = sharded_pick(
            tied,
            w1_row,
            w2,
            99,
            5,
            0.0,
            world,
            lowest_id_wins=False,
            lowest_rank_wins=False,
        )
        assert good == lo - 1
        disagreed |= mutant != good
    assert disagreed, "reversing the tie rule changed nothing: the tie never bit"


def test_mutant_lowest_rank_tie_break_alone_is_not_enough():
    """Breaking only the cross-rank half still has to show up at a boundary tie."""
    vocab, world = 23, 4
    base, w1_row, _ = make_case(vocab)
    w2 = zero_bias(vocab)
    lo = shard_bounds(vocab, world)[1][0]
    tied = list(base)
    tied[lo - 1] = tied[lo] = 60.0
    mutant = sharded_pick(tied, w1_row, w2, 99, 5, 0.0, world, lowest_rank_wins=False)
    assert mutant == lo
    assert replicated_pick(tied, w1_row, w2, 99, 5, 0.0) == lo - 1


def test_mutant_local_noise_keys_fails():
    """The CPU twin of `check_markov_shard.py --mutant`: noise keyed locally."""
    vocab, world = 23, 4
    base, w1_row, w2 = make_case(vocab)
    disagreed = False
    for pos in range(40):
        good = replicated_pick(base, w1_row, w2, 99, pos, 1.0)
        mutant = sharded_pick(
            base, w1_row, w2, 99, pos, 1.0, world, local_noise_keys=True
        )
        disagreed |= mutant != good
    assert disagreed, "local noise keys changed no selection in 40 draws"


@pytest.mark.parametrize("vocab,world", [(23, 4), (17, 8), (23, 3)])
def test_mutant_floor_split_drops_vocabulary(vocab, world):
    """`V // tp`, the split `check_markov_shard.py` uses, is wrong off an exact
    division: the dropped tail is unreachable, so a winner there is never picked.
    """
    size = vocab // world
    bounds = [(r * size, min(r * size + size, vocab)) for r in range(world)]
    assert sum(hi - lo for lo, hi in bounds) < vocab, "this split must truncate"

    base, w1_row, _ = make_case(vocab)
    w2 = zero_bias(vocab)
    peaked = list(base)
    peaked[vocab - 1] = 60.0  # the winner lives in the dropped tail
    assert replicated_pick(peaked, w1_row, w2, 99, 5, 0.0) == vocab - 1
    mutant = sharded_pick(peaked, w1_row, w2, 99, 5, 0.0, world, bounds=bounds)
    assert mutant != vocab - 1

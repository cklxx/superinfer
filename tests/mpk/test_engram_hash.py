"""Literal CPU reference vectors; see docs/reports/engram-gather.md for provenance."""

import numpy as np
import pytest

from superinfer.mpk.builders.engram import NgramHashMapping

pytestmark = pytest.mark.portable

CONFIG = dict(engram_layer_ids=[1, 14], engram_max_ngram_size=4, engram_n_heads=2,
              engram_vocab_size=5, vocab_size=32)
WINDOWS = [[3, 2, 2, 2], [7, 3, 2, 2], [11, 7, 3, 2], [7, 3, 2, 2], [31, 30, 29, 28]]
REFERENCE = [
    [[3, 6, 13, 29, 51, 67], [1, 7, 22, 35, 38, 66], [3, 6, 13, 23, 36, 66],
     [1, 7, 22, 35, 38, 66], [1, 8, 20, 31, 51, 69]],
    [[5, 24, 62, 106, 120, 194], [6, 47, 81, 117, 126, 165], [1, 49, 53, 85, 149, 175],
     [6, 47, 81, 117, 126, 165], [2, 27, 68, 87, 160, 180]],
]


def test_engram_hash_matches_literal_deepinfer_and_tilekernels_vectors():
    mapping = NgramHashMapping.from_config(CONFIG)
    assert mapping.multipliers == (
        (237300864419207287, 14987281307456977, 111353620295905115, 229111038857094539),
        (209693569055465219, 159509652109886509, 95751816781627335, 255840762215948561),
    )
    assert mapping.vocab_sizes == (((5, 7), (11, 13), (17, 19)), ((23, 29), (31, 37), (41, 43)))
    np.testing.assert_array_equal(mapping.offsets, [[0, 5, 12, 23, 36, 53], [0, 23, 52, 83, 120, 161]])
    out = mapping.hash_ids(WINDOWS)
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, REFERENCE)
    # Distinct windows collide in their first head: (3,2) and (11,7) both map to bucket 3.
    assert out[0, 0, 0] == out[0, 2, 0] == 3


def test_engram_hash_compressed_vocab_seed_and_image_sentinels():
    mapping = NgramHashMapping.from_config({**CONFIG, "vocab_size": 1024, "engram_compressed_vocab_size": 32})
    np.testing.assert_array_equal(mapping.hash_ids(WINDOWS), REFERENCE)
    windows = np.asarray(WINDOWS)
    windows[2] = -1
    result = mapping.hash_ids(windows, image_token_mask=[False, False, True, False, False])
    assert (result[:, 2] == -1).all()
    np.testing.assert_array_equal(result[:, [0, 1, 3, 4]], np.asarray(REFERENCE)[:, [0, 1, 3, 4]])
    assert NgramHashMapping.from_config(CONFIG, seed=1).multipliers != mapping.multipliers
    with pytest.raises(ValueError, match="after compression"):
        mapping.hash_ids(windows)
    with pytest.raises(ValueError, match="integer"):
        mapping.hash_ids([[1.0, 2.0, 3.0, 4.0]])

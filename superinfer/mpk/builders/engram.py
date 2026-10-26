"""Host Engram addressing, matching DeepInfer's NgramHashMapping and TileKernels 2.1.0.

Token windows are newest first, already compressed when tokenizer compression is enabled.
No tokenizer, checkpoint, device library or runtime is loaded by this module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isqrt
from typing import Any

import numpy as np


def _next_prime(start: int) -> int:
    candidate = max(2, start + 1)
    while any(candidate % divisor == 0 for divisor in range(2, isqrt(candidate) + 1)):
        candidate += 1
    return candidate


@dataclass(frozen=True)
class NgramHashMapping:
    layer_ids: tuple[int, ...]
    multipliers: tuple[tuple[int, ...], ...]
    vocab_sizes: tuple[tuple[tuple[int, ...], ...], ...]
    token_vocab_size: int

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, seed: int = 0) -> NgramHashMapping:
        """HF text config -> the exact per-layer primes and seeded odd multipliers.

        DeepInfer: engram_metadata.py:63-116 and hugging_face/config.py:195-214.
        Primes are unique across all layers, orders and heads, in config order.
        """
        cfg = config.get("text_config", config)
        layers = tuple(int(layer) for layer in cfg["engram_layer_ids"])
        order, heads = int(cfg["engram_max_ngram_size"]), int(cfg["engram_n_heads"])
        vocab = int(cfg.get("engram_compressed_vocab_size") or cfg["vocab_size"])
        table_vocab = int(cfg["engram_vocab_size"])
        if order < 2 or heads < 1 or vocab < 1 or table_vocab < 2 or len(set(layers)) != len(layers):
            raise ValueError("Engram hash needs distinct layers, order >= 2 and positive head/vocabulary sizes")
        seen, sizes, multipliers = set(), [], []
        bound = max(1, (np.iinfo(np.int64).max // vocab) // 2)
        for layer in layers:
            per_order = []
            for _ in range(order - 1):
                start, primes = table_vocab - 1, []
                for _ in range(heads):
                    prime = _next_prime(start)
                    while prime in seen:
                        prime = _next_prime(prime)
                    seen.add(prime)
                    primes.append(prime)
                    start = prime
                per_order.append(tuple(primes))
            sizes.append(tuple(per_order))
            rng = np.random.default_rng(int(seed + 10007 * layer))
            multipliers.append(tuple(int(x) for x in rng.integers(0, bound, size=order, dtype=np.int64) * 2 + 1))
        return cls(layers, tuple(multipliers), tuple(sizes), vocab)

    @property
    def offsets(self) -> np.ndarray:
        sizes = np.asarray(self.vocab_sizes, dtype=np.int64).reshape(len(self.layer_ids), -1)
        return np.concatenate([np.zeros((len(self.layer_ids), 1), dtype=np.int64), sizes[:, :-1].cumsum(-1)], -1)

    def hash_ids(self, token_ids: Sequence[Sequence[int]] | np.ndarray, *,
                 image_token_mask: Sequence[bool] | None = None) -> np.ndarray:
        """Newest-first windows [tokens, max_order] -> int32 [layers, tokens, orders * heads].

        TileKernels torch/engram.py:134-180. History padding/compression belongs to the
        caller. Masked image rows return -1 and must never index an embedding table.
        """
        tokens = np.asarray(token_ids)
        order = len(self.multipliers[0])
        if tokens.ndim != 2 or tokens.shape[1] != order or tokens.dtype.kind not in "iu":
            raise ValueError(f"Engram token windows must be integer [tokens, {order}]")
        mask = np.zeros(len(tokens), dtype=bool) if image_token_mask is None else np.asarray(image_token_mask, dtype=bool)
        if mask.shape != (len(tokens),):
            raise ValueError("Engram image mask must have one entry per token")
        if np.any((tokens[~mask] < 0) | (tokens[~mask] >= self.token_vocab_size)):
            raise ValueError(f"Engram token ids must be in [0, {self.token_vocab_size}) after compression")
        products = tokens.astype(np.int64)[None, :, :] * np.asarray(self.multipliers, dtype=np.int64)[:, None, :]
        hashes, result = products[:, :, 0].copy(), []
        sizes = np.asarray(self.vocab_sizes, dtype=np.int64)
        for index in range(1, order):
            hashes ^= products[:, :, index]
            result.append(hashes[:, :, None] % sizes[:, None, index - 1, :])
        out = np.concatenate(result, -1) + self.offsets[:, None, :]
        out[:, mask, :] = -1
        if out.max(initial=0) > np.iinfo(np.int32).max:
            raise ValueError("Engram table row ids exceed int32")
        return out.astype(np.int32)

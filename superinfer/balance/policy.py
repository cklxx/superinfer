"""Deterministic rank and instance policies over engine load snapshots."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from superinfer.engine.types import EngineLoad, EngineRequest


@dataclass(frozen=True, slots=True)
class RankLoad:
    dp_rank: int
    num_running: int
    num_waiting_tokens: int
    kv_tokens: int


class DPRankPolicy(Protocol):
    def choose(self, request: EngineRequest, ranks: Sequence[RankLoad]) -> int: ...


@dataclass(frozen=True, slots=True)
class InstanceLoad:
    url: str
    load: EngineLoad


class InstancePolicy(Protocol):
    def choose(self, request: EngineRequest, instances: Sequence[InstanceLoad]) -> str: ...


class RoundRobinRankPolicy:
    def __init__(self) -> None:
        self._next = 0

    def choose(self, request: EngineRequest, ranks: Sequence[RankLoad]) -> int:
        if not ranks:
            raise ValueError("no DP ranks available")
        ordered = sorted(ranks, key=lambda rank: rank.dp_rank)
        rank = ordered[self._next % len(ordered)]
        self._next += 1
        return rank.dp_rank


class PrefillQuotaRankPolicy:
    """Choose the lowest queued prompt-token quota, breaking ties by rank."""
    def __init__(self) -> None:
        pass

    def choose(self, request: EngineRequest, ranks: Sequence[RankLoad]) -> int:
        if not ranks:
            raise ValueError("no DP ranks available")
        return min(ranks, key=lambda rank: (rank.num_waiting_tokens, rank.dp_rank)).dp_rank


class DecodeBalanceRankPolicy:
    """Short contexts favour low concurrency then long KV; long contexts favour short KV.

    Context length includes the requested decode budget. Ties are stable by rank id.
    """
    def __init__(self, short_request_tokens: int) -> None:
        if short_request_tokens < 0:
            raise ValueError("short_request_tokens must be nonnegative")
        self._short_request_tokens = short_request_tokens

    def choose(self, request: EngineRequest, ranks: Sequence[RankLoad]) -> int:
        if not ranks:
            raise ValueError("no DP ranks available")
        if len(request.input_ids) + request.sampling.max_new_tokens <= self._short_request_tokens:
            return min(ranks, key=lambda rank: (rank.num_running, -rank.kv_tokens, rank.dp_rank)).dp_rank
        return min(ranks, key=lambda rank: (rank.kv_tokens, rank.num_running, rank.dp_rank)).dp_rank


class LeastLoadedInstancePolicy:
    def __init__(self) -> None:
        pass

    def choose(self, request: EngineRequest, instances: Sequence[InstanceLoad]) -> str:
        if not instances:
            raise ValueError("no backend instances available")
        return min(instances, key=lambda instance: (
            instance.load.num_running + instance.load.num_waiting,
            instance.load.kv_blocks_used / max(1, instance.load.kv_blocks_total),
            instance.url,
        )).url

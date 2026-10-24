"""Load-balancing policies. Two levels, matching doc/inference_deployment_qa.md "Data-parallel load balancing":

* `DPRankPolicy` picks a DP rank inside one DeepInfer instance (used by DeepInferEngine).
* `InstancePolicy` picks an instance among replicas (used by RouterEngine), separately for prefill
  and decode pools.

Both are pure functions of the request and a load snapshot, so they are unit-testable without engines.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from superinfer.engine.types import EngineLoad, EngineRequest


@dataclass(frozen=True, slots=True)
class RankLoad:
    dp_rank: int
    num_running: int
    num_waiting_tokens: int  # prompt tokens queued and not yet prefilled
    kv_tokens: int  # total KV length of running sequences (attention cost proxy)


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
        raise NotImplementedError("group D")

    def choose(self, request: EngineRequest, ranks: Sequence[RankLoad]) -> int:
        raise NotImplementedError("group D")


class PrefillQuotaRankPolicy:
    """Prefill: the rank with the lowest queued prompt-token load (Q&A: "lowest current quota load")."""

    def __init__(self) -> None:
        raise NotImplementedError("group D")

    def choose(self, request: EngineRequest, ranks: Sequence[RankLoad]) -> int:
        raise NotImplementedError("group D")


class DecodeBalanceRankPolicy:
    """Decode: balance request count and total KV length together. Short requests go to ranks with
    few requests but long KV, long requests to ranks with short total KV (Q&A, DualPath-style)."""

    def __init__(self, short_request_tokens: int) -> None:
        raise NotImplementedError("group D")

    def choose(self, request: EngineRequest, ranks: Sequence[RankLoad]) -> int:
        raise NotImplementedError("group D")


class LeastLoadedInstancePolicy:
    def __init__(self) -> None:
        raise NotImplementedError("group D")

    def choose(self, request: EngineRequest, instances: Sequence[InstanceLoad]) -> str:
        raise NotImplementedError("group D")

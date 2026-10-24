from __future__ import annotations

import pytest

from superinfer.balance.policy import (
    DecodeBalanceRankPolicy, InstanceLoad, LeastLoadedInstancePolicy,
    PrefillQuotaRankPolicy, RankLoad, RoundRobinRankPolicy,
)
from superinfer.engine.types import EngineLoad, EngineRequest, SamplingSpec


def request(length=4, budget=1):
    return EngineRequest("test", tuple(range(length)), SamplingSpec(budget))


def test_round_robin_stable_order_and_changing_membership():
    policy = RoundRobinRankPolicy()
    ranks = [RankLoad(i, 0, 0, 0) for i in (7, 2, 5)]
    assert [policy.choose(request(), ranks) for _ in range(5)] == [2, 5, 7, 2, 5]
    assert policy.choose(request(), ranks[:1]) == 7


def test_prefill_uses_quota_and_rank_ties():
    ranks = [RankLoad(3, 0, 100, 0), RankLoad(2, 50, 5, 1000), RankLoad(1, 99, 5, 2000)]
    assert PrefillQuotaRankPolicy().choose(request(), ranks) == 1


@pytest.mark.parametrize("length,budget,ranks,expected", [
    (4, 1, [(0, 1, 0, 500), (1, 3, 0, 20)], 0),
    (4, 1, [(0, 1, 0, 500), (1, 1, 0, 1000)], 1),
    (4, 1, [(2, 1, 0, 500), (1, 1, 0, 500)], 1),
    (9, 1, [(0, 1, 0, 500), (1, 1, 0, 1000)], 1),
    (10, 1, [(0, 1, 0, 500), (1, 3, 0, 20)], 1),
    (4, 20, [(0, 1, 0, 500), (1, 3, 0, 20)], 1),
    (20, 1, [(0, 3, 0, 20), (1, 1, 0, 20)], 1),
])
def test_decode_table(length, budget, ranks, expected):
    assert DecodeBalanceRankPolicy(10).choose(request(length, budget), [RankLoad(*rank) for rank in ranks]) == expected


def test_instance_load_accounts_for_waiting_and_kv_utilization():
    policy = LeastLoadedInstancePolicy()
    loads = [InstanceLoad("b", EngineLoad(0, 3, 0, 20)),
             InstanceLoad("c", EngineLoad(1, 0, 4, 10)),
             InstanceLoad("a", EngineLoad(1, 0, 8, 20))]
    assert policy.choose(request(), loads) == "a"
    assert policy.choose(request(), [InstanceLoad("zero", EngineLoad(0, 0, 0, 0))]) == "zero"


@pytest.mark.parametrize("policy", [RoundRobinRankPolicy(), PrefillQuotaRankPolicy(),
                                   DecodeBalanceRankPolicy(10), LeastLoadedInstancePolicy()])
def test_empty_pool_rejected(policy):
    with pytest.raises(ValueError):
        policy.choose(request(), [])


def test_negative_short_threshold_rejected():
    with pytest.raises(ValueError):
        DecodeBalanceRankPolicy(-1)

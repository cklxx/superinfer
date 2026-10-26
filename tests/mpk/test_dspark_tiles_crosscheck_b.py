"""CPU acceptance for worker B: explicit route plans, combinatorial oracles, real wiring and report parity."""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction
from types import SimpleNamespace

import pytest

from scripts import dspark_tiles_crosscheck_b as b
from superinfer.mpk.adapters.mirage import wire


@pytest.fixture(scope="module")
def model() -> b.Model:
    return b.Model.load()


def test_checkpoint_header_bytes_independently(model: b.Model) -> None:
    """Count stored elements in the release header table, rather than reusing byte formulae."""
    sizes = {}
    for line in (b.CONFIG.parent / "tensors.tsv").read_text().splitlines():
        name, dtype, shape, *_ = line.split("\t")
        if name.startswith("layers.0.ffn."):
            sizes[name.removeprefix("layers.0.ffn.")] = math.prod(map(int, shape.split(","))) * {
                "F8_E8M0": 1, "I8": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4}[dtype]
    expert = lambda part: sum(v for name, v in sizes.items() if name.startswith(f"experts.{{e}}.{part}."))
    assert expert("w1") + expert("w3") == model.w13 == 12_533_760
    assert expert("w2") == model.w2 == 6_266_880
    shared = sum(v for name, v in sizes.items() if name.startswith("shared_experts."))
    assert shared == 35_424_000
    # Only scales are expanded from a 32x32 grid into one scale per row/32 K.
    expanded = shared + 31 * sum(v for name, v in sizes.items()
                                if name.startswith("shared_experts.") and name.endswith(".scale"))
    assert expanded == model.shared_device == 36_495_360
    assert sizes["gate.weight"] == 2 * model.h * model.experts


@pytest.mark.parametrize("k", range(1, b.KMAX + 1))
def test_uniform_distinct_topk_against_exact_union_distribution(model: b.Model, k: int) -> None:
    """DP over all possible overlap counts, using exact rational probabilities."""
    probabilities = {0: Fraction(1)}
    denominator = math.comb(model.experts, model.topk)
    for _ in range(k):
        next_probabilities = Counter()
        for used, probability in probabilities.items():
            for overlap in range(min(used, model.topk) + 1):
                ways = math.comb(used, overlap) * math.comb(model.experts - used, model.topk - overlap)
                next_probabilities[used + model.topk - overlap] += probability * Fraction(ways, denominator)
        probabilities = next_probabilities
    assert sum(probabilities.values()) == 1
    mean = sum(used * p for used, p in probabilities.items())
    assert float(mean) == pytest.approx(b.unique(model, k), abs=1e-11)
    # Local pair count follows a sum of hypergeometrics, not binomial slots.
    local = model.experts // b.WORLD
    distribution = [Fraction(math.comb(local, n) * math.comb(model.experts - local, model.topk - n), denominator)
                    for n in range(model.topk + 1)]
    assert sum(n * p for n, p in enumerate(distribution)) * k == Fraction(model.topk * k, b.WORLD)


@pytest.mark.parametrize("k", range(1, b.KMAX + 1))
@pytest.mark.parametrize("pattern", ("identical", "disjoint", "owner_boundary"))
def test_plan_enumerates_every_pair_once_and_only_prefetches_the_union(model: b.Model, k: int, pattern: str) -> None:
    if pattern == "identical":
        routes = [list(range(model.topk)) for _ in range(k)]
    elif pattern == "disjoint":
        routes = [list(range(t * model.topk, (t + 1) * model.topk)) for t in range(k)]
    else:
        routes = [[(t * 47 + s * 48) % model.experts for s in range(model.topk)] for t in range(k)]
    plan = b.route_plan(model, routes)
    pairs = [(t, slot, expert) for t, row in enumerate(routes) for slot, expert in enumerate(row)]
    restored = [(t, slot, expert) for expert, rows in plan["rows"].items() for t, slot in rows]
    assert sorted(pairs) == sorted(restored)
    assert plan["pairs"] == model.topk * k == sum(plan["local_pairs"])
    expected_unique = len({expert for _, _, expert in pairs})
    assert plan["unique"] == expected_unique == sum(plan["local_unique"])
    # Enumerate byte intervals for proposed contiguous expert records; there is no per-token duplication.
    intervals = [(slot * model.expert_bytes, (slot + 1) * model.expert_bytes)
                 for slot in range(expected_unique)]
    assert all(left[1] == right[0] for left, right in zip(intervals, intervals[1:], strict=False))
    assert sum(end - start for start, end in intervals) == plan["weight_bytes"]
    # Independent enumeration of one output-column task per active expert, for both projections.
    tasks = {(expert, stage, col) for expert in plan["rows"]
             for stage, n in (("w13", 2 * model.i), ("w2", model.h)) for col in range(0, n, 128)}
    assert len(tasks) == plan["tasks"]
    used = sum(len(rows) * (2 * model.h + 4 * model.i + 2 * model.i + 2 * model.h + 12)
               for rows in plan["rows"].values())
    reserved = expected_unique * model.slab_bytes
    assert reserved - used == plan["slack_bytes"] >= 0
    assert max(map(len, plan["rows"].values())) <= b.KMAX


def test_plan_refuses_overflow_and_duplicate_topk(model: b.Model) -> None:
    with pytest.raises(ValueError, match="capacity"):
        b.route_plan(model, [list(range(model.topk))] * (b.KMAX + 1))
    with pytest.raises(ValueError, match="distinct"):
        b.route_plan(model, [[0] * model.topk])


@pytest.mark.parametrize("k", range(1, b.KMAX + 1))
def test_packed_counts_against_the_actual_wiring_registrar(model: b.Model, k: int) -> None:
    recorded = []
    tensor = lambda shape: SimpleNamespace(dim=lambda axis: shape[axis])
    w = SimpleNamespace(pk=SimpleNamespace(v41_moe_packed_layer=lambda **kw: recorded.append(kw)),
                        input=lambda op, key: tensor((model.experts, k)), expert_lo=0)
    for w13, n in ((True, 2 * model.i), (False, model.h)):
        wire._moe_packed(w, None, tensor((k, model.h)), ("codes", "scales", "fp4"),
                         tensor((k, model.topk, n)), w13)
        x, y, rows = b.packed_grid(model, k, n)
        assert recorded[-1]["grid_dim"] == (x, y, 1)
        assert n // y == rows
    actual_routed = sum(math.prod(kw["grid_dim"]) for kw in recorded)
    shared_w13 = 2 * model.i * model.shared
    shared_tasks = (shared_w13 // wire._packed_rows(shared_w13, wire.PACKED_LINEAR_TASKS)
                    + model.h // wire._packed_rows(model.h, wire.PACKED_LINEAR_TASKS))
    actual_total = (actual_routed + k + wire._linear_tasks(model.experts) + 1 + shared_tasks
                    + wire._linear_tasks(shared_w13) // 2 + model.topk * k + k * wire._linear_tasks(model.h))
    assert b.moe_tasks(model, k) == actual_total


def test_constraints_read_from_exact_pinned_source(model: b.Model) -> None:
    facts = b.native_facts()  # Missing pin is a failure, never a silent skip.
    assert facts["token_mma"] == 16 and facts["output_mma"] == 64
    assert facts["strides"] == (5, 4) and facts["stages"] == 8
    assert facts["default_budget"] == 208_896 and facts["online_budget"] == 222_208
    assert wire.SM90_MOE_EXPERT_STRIDE == {"moe_w13_linear_sm90": 5, "moe_w2_linear_sm90": 4}
    for tm, tn in b.SHAPES:
        # swapAB: MMA_M is output columns and MMA_N is token rows.
        assert (tm, tn) != (facts["token_mma"], facts["output_mma"])
        staged = facts["stages"] * 64 * 2 * (tm + tn) + 3 * facts["stages"] * 8
        assert (staged <= facts["default_budget"]) == ((tm, tn) == (64, 128))
        for m in range(1, b.KMAX + 1):
            tiles = [(r, c) for r in range(0, m, tm) for c in range(0, 2 * model.i, tn)]
            assert len(tiles) == (36 if tn == 128 else 18)


def test_activation_traffic_against_stage_ledger(model: b.Model) -> None:
    h, i, q = model.h, model.i, model.topk
    for k in range(1, b.KMAX + 1):
        ledger = {
            "norm": 2*h*k + 2*h*k,
            "gate_and_topk_payload": 2*h*k + 2*model.experts*k*2 + 4*q*k,
            "routed_w13": 2*h*q*k + 4*i*q*k,
            "routed_swiglu": 4*i*q*k + 2*i*q*k,
            "routed_w2": 2*i*q*k + 2*h*q*k,
            "shared_w13": 2*h*k + 4*i*k,
            "shared_swiglu": 4*i*k + 2*i*k,
            "shared_w2_with_residual": 2*i*k + 2*h*k + 2*h*k,
            "combine": 2*h*q*k + 2*h*k + 2*h*k + 4*q*k,
        }
        assert sum(ledger.values()) == b.payload_bytes(model, k) == 461_360 * k
        repeated = b.moe_bytes(model, k, pair_weight_requests=True)
        assert repeated - b.moe_bytes(model, k) == pytest.approx(
            (q*k-b.unique(model, k)) * model.expert_bytes, abs=1e-6)


def test_communication_byte_scopes_and_no_alpha_only_crossover(model: b.Model) -> None:
    for k in (1, 2, 4, 8):
        c = b.communication(model, k)
        # Sum every possible expert ID for a home rank: one vector outward and back, local IDs excluded.
        remote_probability = Fraction(sum(e // 48 != 0 for e in range(model.experts)), model.experts)
        payload = model.topk * k * 2 * (2 * model.h) * remote_probability
        assert c["a2a_global"] == payload == 107_520 * k
        assert c["ring_global"] == 2 * (b.WORLD - 1) * c["buffer"] == 143_360 * k
        assert c["a2a_rank"] * b.WORLD == c["a2a_global"]
        assert c["replicated_us"] == 34.68 < c["a2a_us"] == 69.36
        assert c["coalesced_global"] < c["a2a_global"]


def test_synthetic_sampling_and_every_printed_table_match_report(model: b.Model) -> None:
    sampled = b.sample(model)
    for k, row in enumerate(sampled, 1):
        se = math.sqrt(max(0, row[4] - row[0]**2) / b.SAMPLES)
        assert abs(row[0] - b.unique(model, k)) <= max(6 * se, 1e-12)
        assert abs(row[2] - model.topk*k/b.WORLD) < 0.05
    report = b.REPORT.read_text()
    for name, value in b.tables(model, b.native_facts(), sampled).items():
        assert f"<!-- generated:{name} -->\n{value}\n<!-- end:{name} -->" in report, name


@pytest.mark.parametrize("k", (1, 2, 4, 8))
def test_postcommit_shared_return_includes_ranks_without_routed_work(model: b.Model, k: int) -> None:
    # Enumerate a pattern in which all six experts are on the home rank. The seven other ranks
    # still have shared-expert slices, hence must send a return vector for every token.
    routes = [list(range(model.topk)) for _ in range(k)]
    plan = b.route_plan(model, routes)
    assert plan["local_pairs"][1:] == [0]*7
    returns = [(rank, token) for rank in range(1, b.WORLD) for token in range(k)]
    data = b.shared_communication(model, k)
    assert data["shared_return"] == len(returns) * 2*model.h
    assert data["fused"] == 125_440*k
    assert data["restored"] == 197_120*k
    assert data["restored"] > data["coalesced_restored"] > b.communication(model,k)["ring_global"]


def test_postcommit_csr_and_non_moe_inventory_and_report(model: b.Model) -> None:
    # A single compact arena covers both correlated repeated routes and completely disjoint experts.
    capacity = model.topk*b.KMAX
    for routes in ([list(range(model.topk))]*b.KMAX,
                   [list(range(t*model.topk, (t+1)*model.topk)) for t in range(b.KMAX)]):
        rows = b.route_plan(model, routes)["rows"]
        prefix = [0]
        for experts in rows.values():
            prefix.append(prefix[-1]+len(experts))
        assert prefix[-1] == capacity
        assert all(a <= z for a,z in zip(prefix, prefix[1:], strict=False))
    assert b.non_moe_inventory(model) == 7_112_259_008
    for name, value in b.postcommit_tables(model).items():
        assert f"<!-- generated:{name} -->\n{value}\n<!-- end:{name} -->" in b.POSTCOMMIT_REPORT.read_text()

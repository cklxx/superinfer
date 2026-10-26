"""Worker A: arithmetic, routing, CSR bounds and real packed registration on CPU."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.builders.v41_moe import route_tokens
from tests.mpk.test_tma_align import _dense, _kernel, _load_persistent_kernel

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("dspark_worker_a", ROOT / "scripts/analysis/dspark_tiles_worker_a.py")
a = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(a)


def test_printed_constants_match_checkpoint_shapes():
    cfg = json.loads((ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json").read_text())["text_config"]
    assert (cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["n_routed_experts"],
            cfg["num_experts_per_tok"], cfg["num_hidden_layers"]) == (a.H, a.I, a.E, a.Q, a.L)
    lines = (ROOT / "tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv").read_text().splitlines()
    routed = [line.split("\t") for line in lines if line.startswith("layers.0.ffn.experts.")]
    assert sum(math.prod(map(int, fields[2].split(","))) for fields in routed) == a.EXPERT == 18_800_640
    assert a.W13 == 12_533_760 and a.EXPERT - a.W13 == 6_266_880
    assert a.SHARED == 36_495_360 and a.SLOT == 34_312
    assert a.tables() in (ROOT / "docs/reports/dspark-tiles-worker-a.md").read_text()


@pytest.mark.parametrize("k,u,grouped,current,tasks", [
    (1, 6.0, 153713724.0, 153713724, 700),
    (2, 11.90625, 265220972.0, 266983532, 1227),
    (4, 23.443336486816406, 483057517.6875, 493523148, 2281),
    (8, 45.45544894854402, 898763191.7199546, 946602380, 4389),
])
def test_document_reference_numbers(k, u, grouped, current, tasks):
    r = a.arithmetic(k)
    assert r["pairs"] == 6 * k
    assert r["u"] == pytest.approx(u, rel=0, abs=1e-11)
    assert r["grouped_bytes"] == pytest.approx(grouped, rel=0, abs=0.001)
    assert r["current_bytes"] == current and r["policy_tasks"] == tasks
    assert r["grouped_us"] == pytest.approx(grouped / 2_700_000)
    assert r["ring_node"] == 143360 * k and r["a2a_fused"] == 125510 * k
    assert r["a2a_restore"] == 197190 * k > r["ring_node"]
    assert r["fixed_block_waste"] == 13_175_808 - 25_734 * k


@pytest.mark.parametrize("k", range(1, 9))
@pytest.mark.parametrize("mode", ["repeated", "disjoint", "one_owner", "random"])
def test_csr_covers_pairs_once_and_partitions_bytes_and_tiles(k, mode):
    if mode == "repeated":
        routes = [list(range(6)) for _ in range(k)]
    elif mode == "disjoint":
        routes = [list(range(t * 6, t * 6 + 6)) for t in range(k)]
    elif mode == "one_owner":
        routes = [[48 + (t + q) % 48 for q in range(6)] for t in range(k)]
    else:
        rng = np.random.default_rng(k)
        routes = [rng.choice(384, 6, replace=False).tolist() for _ in range(k)]
    plan = a.plan_routes(routes)
    assert plan["pairs"] == 6 * k
    assert plan["bytes"] == len(set(sum(routes, []))) * 18_800_640
    seen = []
    owner_pairs = [0] * 8
    for block in plan["blocks"]:
        assert block["offset"] == len(seen) * 34312
        assert block["row_offset"] == len(seen)
        assert block["weight_offset"] % 128 == 0
        assert block["weight_bytes"] == 18_800_640
        assert len(block["rows"]) <= 8
        for t, q in block["rows"]:
            assert routes[t][q] == block["expert"]
            seen.append((t, q))
            owner_pairs[block["owner"]] += 1
    assert sorted(seen) == [(t, q) for t in range(k) for q in range(6)]
    assert max(owner_pairs) <= 48  # the bounded per-card arena handles the worst skew
    for bm, bn in a.SHAPES:
        counts = Counter(sum(routes, []))
        # Independent enumeration of every useful output coordinate, then its tile.
        tile_ids = {(e, m // bm, n // bn) for e, count in counts.items()
                    for m in range(count) for n in range(4608)}
        assert a.tile_tasks(counts, bm, bn) == len(tile_ids)
    assert plan["w13_tasks"] == 36 * len(plan["blocks"])
    assert plan["w2_tasks"] == 40 * len(plan["blocks"])


@pytest.mark.parametrize("k", range(1, 9))
@pytest.mark.parametrize("world", [1, 8])
def test_default_and_policy_grids_reach_real_packed_registration(monkeypatch, k, world):
    pk = _kernel(_load_persistent_kernel(monkeypatch))
    module = sys.modules["superinfer.mpk.adapters.mirage.runtime.persistent_kernel"]

    for name in ("uint8", "int32", "bfloat16"):
        monkeypatch.setattr(module, name, name, raising=False)

    def tensor(shape, dtype):
        t = _dense(shape, 1 if dtype == module.uint8 else 2)
        t.dtype, t.stride, t.shape = dtype, t.strides, t.dims
        return t

    routing, mask = tensor((384, k), module.int32), tensor((385,), module.int32)
    w = SimpleNamespace(pk=pk, expert_lo=0, input=lambda op, name: routing if name == "routing_indices" else mask)
    got = []
    for w13, n, red in ((True, 4608, 5120), (False, 5120, 2304)):
        x = tensor((k, red) if w13 else (k, 6, red), module.bfloat16)
        out = tensor((k, 6, n), module.bfloat16)
        codes, scale = tensor((384 // world, n, red // 2), module.uint8), tensor((384 // world, n, red // 32), module.uint8)
        wire._moe_packed(w, None, x, (codes, scale, "fp4"), out, w13)
        name, tb = pk.kn_graph.tasks[-1]
        assert name == "v41_moe_packed_sm90"
        assert tb.grid == a.default_grid(k, n)
        got.append(math.prod(tb.grid))
        pk.v41_moe_packed_layer(input=x, weight=codes, scale=scale, moe_routing_indices=routing,
                               moe_mask=mask, output=out, grid_dim=(6 * k, n // 128, 1),
                               block_dim=(128, 1, 1), fmt="fp4", w13=w13)
        assert math.prod(pk.kn_graph.tasks[-1][1].grid) == 6 * k * (n // 128)
    # Shared, router, activation and combine counts use the actual wiring helpers.
    extra = (k + 2 * 128 + wire._linear_tasks(4608) // 2 + wire._linear_tasks(384) + 1
             + k * 6 + k * wire._linear_tasks(5120))
    # The default shared packed task count is 128 for both projections.
    assert wire._packed_rows(4608, 128) == 36
    assert wire._packed_rows(5120, 128) == 40
    assert sum(got) + extra == a.arithmetic(k)["default_tasks"]


def test_real_cpu_router_matches_the_proposed_pair_plan():
    cfg = json.loads((ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json").read_text())["text_config"]
    # Identity weights let independent synthetic logits enter the real CPU routing oracle.
    cfg = cfg | {"hidden_size": 384}
    rng = np.random.default_rng(20261026)
    x = rng.standard_normal((8, 384))
    routed = route_tokens(x, np.eye(384), cfg, correction_bias=np.zeros(384))
    for k in range(1, 9):
        plan = a.plan_routes(routed.indices[:k].tolist())
        assert plan["pairs"] == int((routed.routing_indices[:, :k] > 0).sum()) == 6 * k
        assert plan["bytes"] == int((routed.routing_indices[:, :k] > 0).any(axis=1).sum()) * a.EXPERT
    assert len(a.plan_routes(routed.indices.tolist())["blocks"]) == int(routed.expert_mask[-1])


def test_monte_carlo_is_uniform_synthetic_and_matches_analytic_expectations():
    rows = a.sample()
    for r in rows:
        assert abs(r["unique"] - a.unique(r["k"])) < 0.06
        assert abs(r["local_pairs"] - 0.75 * r["k"]) < 0.04
        assert r["max_unique"] >= r["unique"] / 8
    assert rows[0]["max_unique"] == 2.16155
    assert rows[-1]["max_unique"] == 9.02445
    saved = json.loads((ROOT / "docs/reports/dspark-tiles-worker-a-sample.json").read_text())
    assert rows == saved


@pytest.mark.parametrize("k", range(1, 9))
def test_activation_ledger_against_every_real_builder_stage(k):
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

    cfg = json.loads((ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json").read_text())
    plan = build_v41_graph(cfg, batch=k, seq_len=2048, max_new=8)
    ops = [op for op in plan.ops if op.layer == 0 and op.stage == "moe"]
    assert len(ops) == 10
    total = 0
    for op in ops:
        for name, shape in op.inputs.items():
            size = 4 if name in ("topk_weight", "routing_indices", "moe_mask") else 2
            repeats = 6 if op.name == "experts_w13" and name == "x_norm" else 1
            total += math.prod(shape) * size * repeats
        for name, shape in op.outputs.items():
            total += math.prod(shape) * (4 if name in ("topk_weight", "routing_indices", "moe_mask") else 2)
    assert total == a.arithmetic(k)["activation"] == 465_968 * k + 4_620


@pytest.mark.parametrize("routes", [[], [[0] * 6], [[384, 1, 2, 3, 4, 5]], [list(range(6))] * 9])
def test_policy_refuses_out_of_contract_routes(routes):
    with pytest.raises(ValueError):
        a.plan_routes(routes)


def test_post_commit_reconciliation_matches_archived_worker_b_numbers():
    snapshot = json.loads((ROOT / "docs/reports/dspark-tiles-worker-a-crosscheck.json").read_text())
    result = a.crosscheck_tables(snapshot)
    report = (ROOT / "docs/reports/dspark-tiles-worker-a-crosscheck.md").read_text()
    assert result in report

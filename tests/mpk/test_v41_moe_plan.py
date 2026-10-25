"""Black box: the V4.1 routed-expert plan and its CLI.

Only the public entry points are used: build_moe_block, route_tokens, and the module CLI.
No private helper is imported, no source text is inspected, no kernel name is pinned by hand.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from superinfer.mpk.builders import v41_moe

pytestmark = pytest.mark.portable  # CR-MPKRT-2: needs no device runtime adapter

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"


def config() -> dict:
    return json.loads(CFG.read_text())


@pytest.mark.parametrize("tokens", [1, 8, 32, 128])
def test_plan_builds_for_every_decode_batch(tokens: int) -> None:
    cfg = config()
    plan = v41_moe.build_moe_block(cfg, tokens=tokens, dtype="bf16")

    assert plan.tokens == tokens
    assert plan.ops, "the plan must list ops"
    assert all(op.kernel for op in plan.ops), "every op names a kernel"
    assert plan.weight_bytes > 0
    # every histogram is built over whole token chunks, so its row count is a multiple of the batch
    assert plan.rows_per_expert, "the plan must carry a per-expert histogram"
    bad = {k: h.total_rows for k, h in plan.rows_per_expert.items() if h.total_rows % tokens}
    assert not bad, f"histograms not aligned to {tokens} tokens: {bad}"
    # dims come from the builder's own view of the config, and must be usable
    assert plan.config.n_routed_experts > 0
    assert 0 < plan.config.num_experts_per_tok <= plan.config.n_routed_experts
    assert len(plan.rows_per_expert) <= plan.config.n_routed_experts


def test_cli_prints_a_plan_and_exits_zero() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "superinfer.mpk.builders.v41_moe",
         "--config", str(CFG), "--tokens", "8", "--print-plan"],
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr[-600:]
    assert "expert" in out.stdout.lower()


def test_routing_matches_a_numpy_reference() -> None:
    cfg = config()
    rng = np.random.default_rng(7)
    tokens, experts, hidden = 16, 32, 64
    x = rng.standard_normal((tokens, hidden)).astype(np.float32)
    w = rng.standard_normal((experts, hidden)).astype(np.float32)
    import dataclasses
    plan_cfg = v41_moe.build_moe_block(cfg, tokens=1, dtype="bf16").config
    cfg_small = dataclasses.replace(plan_cfg, hidden_size=hidden, n_routed_experts=experts,
                                    num_experts_per_tok=3)

    got = v41_moe.route_tokens(x, w, cfg_small, correction_bias=np.zeros(experts, dtype=np.float32))
    top_k = got.indices.shape[1]
    ref = np.argsort(-(x @ w.T), axis=1)[:, :top_k]

    # top-k sets agree even when ties break differently
    for row in range(tokens):
        assert set(got.indices[row].tolist()) == set(ref[row].tolist()), f"row {row}"
    # weights are scaled by the config factor, so the row sum is that factor, not 1
    assert np.allclose(got.weights.sum(axis=1), cfg_small.routed_scaling_factor, atol=1e-5)

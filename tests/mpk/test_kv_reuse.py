"""Black-box CPU proof of the proposed reuse arithmetic; no CUDA imports or execution."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.fixture import fixture_config
from superinfer.mpk.builders.kv_reuse import HBM_BYTES_PER_US, PreviousStep, Reads, layer_reads
from superinfer.mpk.builders.v41_attention import V41AttentionShape
from superinfer.mpk.builders.weights import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parents[2]
FULL = json.loads(FIXTURE_CONFIG.read_text())
CONFIGS = {"release": FULL, "smoke": fixture_config(FULL)}


@pytest.fixture(scope="module")
def reuse_traces(tmp_path_factory: pytest.TempPathFactory) -> list[dict]:
    results = []
    for churn in (False, True):
        path = tmp_path_factory.mktemp("kv-reuse") / "trace.json"
        command = [sys.executable, "-m", "superinfer.mpk.builders.kv_reuse", "--json", "--trace", str(path)]
        if churn:
            command.append("--churn")
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60,
                              env={**os.environ, "TMPDIR": "/data/tmp", "CUDA_VISIBLE_DEVICES": "", "SUPERINFER_RUN_GPU": "0"})
        assert done.returncode == 0, done.stderr
        summary, trace = json.loads(done.stdout), json.loads(path.read_text())
        assert summary == {name: {k: v for k, v in r.items() if k != "steps"} for name, r in trace.items()}
        results.append(trace)
    return results


@pytest.mark.portable
@pytest.mark.parametrize("scope, growth, windows, arena, blocks, record_hits, records, block_hits, accesses, reread, no_cache, wired", [
    ("release", 1650, 2703360, 6504960, 260, 9899392, 9911296, 315590, 315616, 21978, 14842608, 14952960),
    ("smoke", 990, 540672, 2821632, 124, 2438144, 2440832, 67178, 67188, 4554, 2880570, 2923008),
])
def test_kv_reuse_black_box_totals_match_the_report(
    reuse_traces: list[dict], scope: str, growth: int, windows: int, arena: int, blocks: int,
    record_hits: int, records: int, block_hits: int, accesses: int, reread: int, no_cache: int, wired: int,
) -> None:
    result = reuse_traces[0][scope]
    assert (result["growth_bytes_per_token"], result["window_bytes"], result["allocated_bytes"], result["allocated_blocks"]) == (
        growth, windows, arena, blocks)
    assert (result["totals"]["record_hits"], result["totals"]["records"]) == (record_hits, records)
    assert (result["totals"]["block_hits"], result["totals"]["blocks"]) == (block_hits, accesses)
    assert (result["mean_reread_bytes"], result["mean_no_cache_bytes"], result["wired_no_cache_bytes_per_step"]) == (
        reread, no_cache, wired)
    assert result["mean_saved_us"] == pytest.approx((no_cache - reread) / HBM_BYTES_PER_US)
    assert result["l2_fit_copies"] == (50 * 1024**2) // arena
    first = result["steps"][0]
    assert result["cold_reread_bytes_total"] == reread * 256 - first["bytes_reread"] + first["bytes_no_cache"]


@pytest.mark.portable
@pytest.mark.parametrize("scope", CONFIGS)
def test_kv_reuse_every_layer_at_all_256_steps_agrees_with_plan_shapes(reuse_traces: list[dict], scope: str) -> None:
    config = CONFIGS[scope]
    shape = V41AttentionShape.from_config(config)
    plan = build_v41_graph(config, seq_len=2048, max_new=256)
    gathers = {op.layer: op for op in plan.ops if op.name == "kv_gather"}
    sources = {op.layer for op in plan.ops if op.name == "index_logits"}
    result = reuse_traces[0][scope]
    assert len(result["steps"]) == 256
    for step, row in enumerate(result["steps"]):
        n = 2048 + step
        assert (row["step"], row["length"]) == (step, n)
        assert len(row["layers"]) == len(gathers)
        for layer in row["layers"]:
            i = layer["layer"]
            gather = gathers[i]
            width = gather.outputs["rows"][1]
            ratio = shape.compress_ratios[i]
            indexed = i in sources
            index_rows = n // ratio if indexed else 0
            old_index_rows = (n - 1) // ratio if indexed else 0
            selected_pages = ((16 if ratio == 2 else 32) if ratio else 0)
            assert layer["records"] == width + index_rows
            assert layer["record_hits"] == width - 1 + old_index_rows
            assert layer["bytes_no_cache"] == width * shape.kv_record_bytes + index_rows * (shape.index_head_dim + 4)
            assert layer["bytes_reread"] == shape.kv_record_bytes + (index_rows - old_index_rows) * (shape.index_head_dim + 4)
            assert layer["blocks"] == 2 + selected_pages + (index_rows + 63) // 64
            assert layer["block_hits"] == 2 + selected_pages + (old_index_rows + 63) // 64
        for key in ("records", "record_hits", "blocks", "block_hits", "bytes_no_cache", "bytes_reread"):
            assert row[key] == sum(layer[key] for layer in row["layers"])


@pytest.mark.portable
@pytest.mark.parametrize("scope, expected_hits, expected_reread", [
    ("release", 4938112, 10254618), ("smoke", 1654784, 1620234),
])
def test_kv_reuse_disjoint_gathers_keep_page_hits_but_lose_record_hits(
    reuse_traces: list[dict], scope: str, expected_hits: int, expected_reread: int,
) -> None:
    stable, churn = (trace[scope] for trace in reuse_traces)
    assert churn["totals"]["blocks"] == stable["totals"]["blocks"]
    assert churn["totals"]["block_hits"] == stable["totals"]["block_hits"]
    assert churn["totals"]["record_hits"] == expected_hits
    assert churn["mean_reread_bytes"] == expected_reread
    sparse_layers = sum(V41AttentionShape.from_config(CONFIGS[scope]).is_sparse(i) for i in range(stable["layers"]))
    assert stable["totals"]["record_hits"] - expected_hits == 255 * sparse_layers * 512
    for a, b in zip(stable["steps"][1:], churn["steps"][1:], strict=True):
        assert b["bytes_reread"] - a["bytes_reread"] == sparse_layers * 512 * 528


@pytest.mark.portable
def test_kv_reuse_ring_writes_and_request_reset_do_not_reuse_stale_records() -> None:
    shape = V41AttentionShape.from_config(FULL)
    policy = PreviousStep()
    policy.access(0, layer_reads(shape, 0, 2048))
    next_step = policy.access(0, layer_reads(shape, 0, 2049))
    assert (next_step["block_hits"], next_step["blocks"]) == (2, 2)
    assert (next_step["record_hits"], next_step["bytes_reread"]) == (127, 528)
    policy.reset()
    cold = policy.access(0, layer_reads(shape, 0, 2049))
    assert cold["record_hits"] == cold["block_hits"] == 0
    assert cold["bytes_reread"] == 128 * 528
    # Different source ownership must not alias even with equal positions/page IDs.
    other = Reads({("compressed", 8, 0): 528}, frozenset({("compressed", 8, 0)}))
    policy.access(2, Reads({("compressed", 2, 0): 528}, frozenset({("compressed", 2, 0)})))
    assert policy.access(2, other)["record_hits"] == 0

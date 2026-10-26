"""scripts/preflight-graph.py on the CPU: the H200 fixture's real fault, one planted violation per constraint."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from superinfer.mpk.builders.deepseek_v4_1 import GraphPlan, build_v41_graph

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/preflight-graph.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("preflight_graph", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pf = _load()


def clean_config() -> dict:
    """The H200 fixture with the three widths that break it widened until every per-task slice is 8 columns."""
    cfg = pf.h200_fixture_config()
    cfg["text_config"] |= {"n_routed_experts": 512, "index_n_heads": 512, "index_head_dim": 512}
    return cfg


@pytest.fixture(scope="module")
def clean() -> GraphPlan:
    plan = build_v41_graph(clean_config(), seq_len=pf.SMOKE_SEQ_LEN, max_new=pf.SMOKE_MAX_NEW)
    assert pf.violations(plan) == []
    return plan


def plant(plan: GraphPlan, name: str, **shapes: dict) -> tuple[GraphPlan, object]:
    """The plan with the first op called `name` given new inputs/outputs; that op."""
    op = next(o for o in plan.ops if o.name == name)
    new = dataclasses.replace(op, **{k: op.__dict__[k] | v for k, v in shapes.items()})
    return dataclasses.replace(plan, ops=[new if o is op else o for o in plan.ops]), new


def test_the_task_types_come_from_the_runtime_header() -> None:
    types = pf.task_types()
    assert types["TASK_LINEAR_SWAPAB_HOPPER"] == 155 and types["TASK_RMS_NORM_HOPPER"] == 154
    assert pf.task_type_of("linear_swapAB_hopper", types) == 155
    assert pf.task_type_of("v41_sparse_mla_split_sm90", types) == types["TASK_V41_SPARSE_MLA_SPLIT_SM90"] == 167


def test_the_h200_fixture_reproduces_the_rented_fault() -> None:
    """The report's fault: task_type 155, output (param 2) bases 2 bytes apart. The first 155 op of the graph with
    one-column slices is layer 0's router_gate: 64 experts over 64 tasks."""
    plan = build_v41_graph(pf.h200_fixture_config(), seq_len=pf.SMOKE_SEQ_LEN, max_new=pf.SMOKE_MAX_NEW)
    lines = pf.violations(plan)
    op = next(o for o in plan.ops if o.name == "router_gate")
    assert lines[0] == (f"router_gate#{op.index} (layer 0) task_type=155 (linear_swapAB_hopper) per-task output slice "
                        "% 8 bf16 columns == 0 (16-byte base): out_dim=64, tasks=64, slice=1 columns = 2 bytes")
    assert all("task_type=155" in line for line in lines)


def test_head_dim(clean: GraphPlan) -> None:
    plan, op = plant(clean, "attend_split", inputs={"q": (1, 8, 128)})
    assert pf.violations(plan) == [
        f"attend_split#{op.index} (layer {op.layer}) task_type=167 (v41_sparse_mla_split_sm90) "
        "HEAD_DIM % 256 == 0: HEAD_DIM=128"]


def test_rmsnorm_bytes_per_thread(clean: GraphPlan) -> None:
    plan, op = plant(clean, "attn_norm", inputs={"x": (1, 768)}, outputs={"x_norm": (1, 768)})
    assert pf.violations(plan) == [
        f"attn_norm#{op.index} (layer {op.layer}) task_type=154 (rmsnorm_hopper) "
        "BYTES_PER_THREAD % 4 == 0: width=768, NUM_THREADS=256, BYTES_PER_THREAD=6"]


def test_rmsnorm_width_that_256_does_not_divide_copies_whole_rows(clean: GraphPlan) -> None:
    """rmsnorm_hopper.cuh:30-33: a width 256 does not divide is copied whole, 2 * width bytes, which % 4 holds."""
    plan, _ = plant(clean, "attn_norm", inputs={"x": (1, 384)}, outputs={"x_norm": (1, 384)})
    assert pf.violations(plan) == []


def test_linear_out_dim_multiple_of_64(clean: GraphPlan) -> None:
    plan, op = plant(clean, "q_b_proj", outputs={"q": (1, 160)})
    assert pf.violations(plan) == [
        f"q_b_proj#{op.index} (layer {op.layer}) task_type=155 (linear_swapAB_hopper) "
        "linear out_dim % 64 == 0: out_dim=160, out_dim % 64=32"]


def test_linear_per_task_slice_keeps_a_16_byte_base(clean: GraphPlan) -> None:
    plan, op = plant(clean, "q_b_proj", outputs={"q": (1, 192)})
    assert pf.violations(plan) == [
        f"q_b_proj#{op.index} (layer {op.layer}) task_type=155 (linear_swapAB_hopper) per-task output slice % 8 bf16 "
        "columns == 0 (16-byte base): out_dim=192, tasks=96, slice=2 columns = 4 bytes"]


def test_rows_divide_into_splits(clean: GraphPlan) -> None:
    plan, op = plant(clean, "attend_split", inputs={"rows": (1, 13, 256)}, outputs={"partial": (1, 2, 8, 256)})
    assert pf.violations(plan) == [
        f"attend_split#{op.index} (layer {op.layer}) task_type=167 (v41_sparse_mla_split_sm90) "
        "rows.dim(1) % splits == 0: rows.dim(1)=13, splits=2, remainder=1"]


def test_exit_status_is_zero_only_without_a_violation(tmp_path: Path) -> None:
    good = tmp_path / "clean.json"
    good.write_text(json.dumps(clean_config()))
    ok = subprocess.run([sys.executable, str(SCRIPT), "--config", str(good)], capture_output=True, text=True)
    assert (ok.returncode, ok.stdout) == (0, "")
    bad = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
    plan = build_v41_graph(pf.h200_fixture_config(), seq_len=pf.SMOKE_SEQ_LEN, max_new=pf.SMOKE_MAX_NEW)
    assert bad.returncode == 1 and bad.stdout.splitlines() == pf.violations(plan) != []

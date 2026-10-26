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
from superinfer.mpk.builders.weights import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/preflight-graph.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("preflight_graph", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pf = _load()
FULL_CONFIG = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"


def pre_fix_tiling(out_dim: int) -> int:
    """main's _linear_tasks before fix/tma-align (cdc21b4): 96 or 64 tasks whatever the slice, the rule that
    handed task_type 155 its 2-byte-stepped bases."""
    if out_dim / 96 > 400 and out_dim % 256 == 0:
        return out_dim // 256
    for n in (96, 64):
        if out_dim % n == 0 and out_dim / n <= 400:
            return n
    raise pf.wire.WiringError(f"MPK wiring: no linear task count divides {out_dim} output columns (96, 64 or /256)")


def tiling_without_256_fallback(out_dim: int) -> int:
    """The tiling union without its last /256 branch: the merge bug, no count for a width past 63 tasks."""
    if out_dim / 96 > 400 and out_dim % 256 == 0:
        return out_dim // 256
    for n in (96, 64, *range(63, 0, -1)):
        if out_dim % n == 0 and out_dim / n <= 400 and out_dim // n % 8 == 0:
            return n
    raise pf.wire.WiringError(f"MPK wiring: no linear task count divides {out_dim} output columns")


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


def test_the_h200_fixture_is_clean_on_the_merged_tiling_and_names_the_rented_fault_on_the_old_one(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The report's fault: task_type 155, output (param 2) bases 2 bytes apart. Under main's pre-fix tiling the first
    155 op with one-column slices is layer 0's router_gate, 64 experts over 64 tasks; the merged tiling has none."""
    plan = build_v41_graph(pf.h200_fixture_config(), seq_len=pf.SMOKE_SEQ_LEN, max_new=pf.SMOKE_MAX_NEW)
    assert pf.violations(plan) == []
    monkeypatch.setattr(pf.wire, "_linear_tasks", pre_fix_tiling)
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
    """An odd width has no 32-bit copy even as a whole row (2 * 767 = 1534 bytes): still refused, the assert stands."""
    plan, op = plant(clean, "attn_norm", inputs={"x": (1, 767)}, outputs={"x_norm": (1, 767)})
    assert pf.violations(plan) == [
        f"attn_norm#{op.index} (layer {op.layer}) task_type=154 (rmsnorm_hopper) "
        "BYTES_PER_THREAD % 4 == 0: width=767, NUM_THREADS=256, BYTES_PER_THREAD=1534"]


@pytest.mark.parametrize("width", [384, 768, 1280])
def test_rmsnorm_width_without_a_4_byte_even_split_copies_whole_rows(clean: GraphPlan, width: int) -> None:
    """rmsnorm_hopper.cuh:32-37: 256 does not divide 384; 768 and 1280 split evenly into 6 and 10 bytes a thread, under
    any copy-async width. All three are copied whole, 2 * width bytes, which % 4 holds."""
    plan, _ = plant(clean, "attn_norm", inputs={"x": (1, width)}, outputs={"x_norm": (1, width)})
    assert pf.violations(plan) == []


def test_the_release_config_and_the_h200_fixture_have_no_violations() -> None:
    """Before the rmsnorm_hopper.cuh:32-34 even-split rule the release config had 40, one q_a_norm (q_lora_rank 1280)
    per layer; the fixture (q_lora_rank 512) had 0."""
    release = build_v41_graph(json.loads(FIXTURE_CONFIG.read_text()), seq_len=2048, max_new=256)
    assert sum(op.name == "q_a_norm" and op.inputs[next(iter(op.inputs))][-1] == 1280 for op in release.ops) == 40
    assert pf.violations(release) == []
    fixture = build_v41_graph(pf.h200_fixture_config(), seq_len=pf.SMOKE_SEQ_LEN, max_new=pf.SMOKE_MAX_NEW)
    assert pf.violations(fixture) == []


def test_linear_task_count_exists(clean: GraphPlan) -> None:
    """36 columns: no count gives slices that are whole multiples of 8, and 256 does not divide it."""
    plan, op = plant(clean, "q_b_proj", outputs={"q": (1, 36)})
    assert pf.violations(plan) == [
        f"q_b_proj#{op.index} (layer {op.layer}) task_type=155 (linear_swapAB_hopper) linear task count exists "
        "(wire.py _linear_tasks): out_dim=36, no task count gives 8-column-multiple slices of at most 400 columns"]


def test_linear_per_task_slice_keeps_a_16_byte_base(clean: GraphPlan, monkeypatch: pytest.MonkeyPatch) -> None:
    """The merged tiling never yields a misaligned slice (24 tasks of 8 for 192), so the regression is planted: main's
    pre-fix rule gives 96 tasks of 2 columns."""
    plan, op = plant(clean, "q_b_proj", outputs={"q": (1, 192)})
    assert pf.violations(plan) == []
    monkeypatch.setattr(pf.wire, "_linear_tasks", pre_fix_tiling)
    assert pf.violations(plan) == [
        f"q_b_proj#{op.index} (layer {op.layer}) task_type=155 (linear_swapAB_hopper) per-task output slice % 8 bf16 "
        "columns == 0 (16-byte base): out_dim=192, tasks=96, slice=2 columns = 4 bytes"]


def test_a_width_past_63_tasks_has_a_finite_aligned_count_and_no_rule_raises(
        clean: GraphPlan, monkeypatch: pytest.MonkeyPatch) -> None:
    """q_b_proj of the real V4.1 config is num_attention_heads * head_dim = 32768 columns: no count of 96, 64 or
    63..1 keeps slices at or under 400, so only the /256 branch tiles it. The merge dropped that branch once."""
    full = build_v41_graph(json.loads(FULL_CONFIG.read_text()), seq_len=2048, max_new=256)
    t = json.loads(FULL_CONFIG.read_text())["text_config"]
    widths = {op.outputs["q"][1] for op in full.ops if op.name == "q_b_proj"}
    assert widths == {t["num_attention_heads"] * t["head_dim"]} == {32768}
    tasks = pf.wire._linear_tasks(32768)
    assert 63 < tasks < float("inf") and 32768 % tasks == 0 and (32768 // tasks) % 8 == 0
    assert [cols for cols in [32768 // tasks] * tasks if cols % 8] == []
    assert not [line for line in pf.violations(full) if line.startswith("q_b_proj#")]
    plan, op = plant(clean, "q_b_proj", outputs={"q": (1, 32768)})
    assert pf.violations(plan) == []
    # the check that catches the merge bug: the rule without /256 is reported, not raised
    monkeypatch.setattr(pf.wire, "_linear_tasks", tiling_without_256_fallback)
    assert pf.violations(plan) == [
        f"q_b_proj#{op.index} (layer {op.layer}) task_type=155 (linear_swapAB_hopper) linear task count exists "
        "(wire.py _linear_tasks): out_dim=32768, no task count gives 8-column-multiple slices of at most 400 columns"]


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
    bad = tmp_path / "narrow.json"
    cfg = clean_config()
    cfg["text_config"]["q_lora_rank"] = 767  # q_a_norm width 767: no 32-bit copy, even as the whole row (1534 bytes)
    bad.write_text(json.dumps(cfg))
    run = subprocess.run([sys.executable, str(SCRIPT), "--config", str(bad)], capture_output=True, text=True)
    plan = build_v41_graph(cfg, seq_len=pf.SMOKE_SEQ_LEN, max_new=pf.SMOKE_MAX_NEW)
    assert run.returncode == 1 and run.stdout.splitlines() == pf.violations(plan) != []

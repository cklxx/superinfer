#!/usr/bin/env python3
"""Preflight the V4.1 task graph on the CPU: the kernel headers' compile- and launch-time rules, before a rental.

    .venv/bin/python scripts/preflight-graph.py                      # the H200 fixture of docs/reports/h200-run-2026-10-26.md
    .venv/bin/python scripts/preflight-graph.py --config config.json --seq-len 2048 --max-new 256

Builds the plan, walks every op through the task the wiring registers for it (`wire.kernel_of`, the grid its
registrar in wire.py passes), and checks what the SM90 headers impose on that task:

* v41_sparse_mla_split: HEAD_DIM % 256 == 0 (tasks/hopper/v41_sparse_mla_hopper.cuh:46), HEAD_DIM = q.dim(2)
* rmsnorm_hopper: BYTES_PER_THREAD % 4 == 0 (tasks/hopper/rmsnorm_hopper.cuh:44), with BYTES_PER_THREAD computed as
  rmsnorm_hopper.cuh:32-37 does for NUM_THREADS = 256 (task_register.cc passes none): (width / 256) * 2 when 256 divides the width
  and that slice is a whole number of 4 bytes, else width * 2 (the whole row)
* linear tasks (linear_swapAB[_with_residual]_hopper, moe_w13/w2_linear_sm90): the wiring finds a task count
  (wire.py _linear_tasks does not raise), and each task's output slice out_dim / tasks is a whole multiple of 8 bf16
  columns, so its TMA base stays 16-byte aligned (the H200 fault: task_type 155 bases 2 bytes apart). A slice under
  64 columns is legal: task_register.cc sizes the output TMA box as min(slice, 64)
* v41_sparse_mla_split: rows.dim(1) % splits == 0 (persistent_kernel.py:2412)

Prints one line per violation (op, task_type, constraint, measured numbers) and exits 0 only when there is none.
CPU only: imports neither torch nor Mirage.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from superinfer.mpk.adapters.mirage import wire  # noqa: E402
from superinfer.mpk.builders.deepseek_v4_1 import SM90_TASKS, GraphPlan, build_v41_graph  # noqa: E402
from superinfer.mpk.builders.weights import synthetic_config  # noqa: E402

RUNTIME_HEADER = ROOT / "superinfer/mpk/adapters/mirage/runtime/include/mirage/persistent_kernel/runtime_header.h"
RMSNORM_THREADS = 256  # rms_norm_hopper_impl's NUM_THREADS default; task_register.cc does not pass one
SPLIT_HEAD_DIM = 256  # v41_sparse_mla_hopper.cuh:46: a lane owns whole 8-element chunks
TMA_ALIGN_BYTES, BF16_BYTES = 16, 2

# The fixture that reached the launch (docs/reports/h200-run-2026-10-26.md "The fixture that got all the way to the
# launch"), over synthetic_config's 4-layer cut of the checkpoint config. kv_lora_rank is not a V4.1 key: the plan
# derives it as head_dim. Keys the report does not name keep the checkpoint's value.
H200_LAYERS, H200_EXPERTS = 4, 64
H200_WIDTHS = {"hidden_size": 2048, "num_attention_heads": 8, "head_dim": 256, "qk_rope_head_dim": 64,
               "q_lora_rank": 512, "o_lora_rank": 512, "moe_intermediate_size": 512, "index_n_heads": 64,
               "index_head_dim": 128, "index_topk": 64, "sliding_window": 64}
# wire.py --smoke's defaults: the prompt "0" and 8 tokens
SMOKE_SEQ_LEN, SMOKE_MAX_NEW = 1, 8

LINEAR_KERNELS = {SM90_TASKS[m].register_name for m in
                  ("linear_layer", "linear_with_residual_layer", "moe_w13_linear_layer", "moe_w2_linear_layer")}


def h200_fixture_config() -> dict[str, Any]:
    cfg = synthetic_config(H200_LAYERS, H200_EXPERTS)
    t = cfg["text_config"]
    t |= H200_WIDTHS
    if t["num_attention_heads"] % t["o_groups"]:
        t["o_groups"] = t["num_attention_heads"]  # the report names no o_groups; the checkpoint's 8 divides 8 heads
    return cfg


def task_types(header: Path = RUNTIME_HEADER) -> dict[str, int]:
    """TaskType enumerator -> value, from runtime_header.h (every enumerator there carries its value)."""
    return {name: int(value) for name, value in re.findall(r"^\s*(TASK_\w+)\s*=\s*(\d+)", header.read_text(), re.M)}


def task_type_of(kernel: str, types: dict[str, int]) -> int | None:
    """The TaskType the native registration emits for a register name: the builder's table names it, a glue task's
    enumerator is TASK_ + its register name upper-cased (patches 0001/0002, moe_mul_sum_add_sm100, argmax_*)."""
    named = next((t.task_type for t in SM90_TASKS.values() if t.register_name == kernel), None)
    return types.get(named or f"TASK_{kernel.upper()}")


def _linear_out_dims(op: Any) -> list[int]:
    """Output columns of each linear task group the registrar registers: the per-o_group slice for a repeated op."""
    (out,) = op.outputs.values()
    return [out[-1] // op.repeat] * op.repeat if op.repeat > 1 else [out[-1]]


def _check_linear(op: Any) -> Iterator[str]:
    for out_dim in dict.fromkeys(_linear_out_dims(op)):
        try:
            tasks = wire._linear_tasks(out_dim)
        except wire.WiringError:
            yield (f"linear task count exists (wire.py _linear_tasks): out_dim={out_dim}, no task count gives "
                   f"{TMA_ALIGN_BYTES // BF16_BYTES}-column-multiple slices of at most 400 columns")
            continue
        cols, rest = divmod(out_dim, tasks)
        if rest or cols % (TMA_ALIGN_BYTES // BF16_BYTES):
            yield (f"per-task output slice % {TMA_ALIGN_BYTES // BF16_BYTES} bf16 columns == 0 (16-byte base): "
                   f"out_dim={out_dim}, tasks={tasks}, slice={out_dim / tasks:g} columns = "
                   f"{out_dim / tasks * BF16_BYTES:g} bytes")


def _check_rmsnorm(op: Any) -> Iterator[str]:
    (shape,) = op.inputs.values()
    width = shape[-1]
    even = width % RMSNORM_THREADS == 0 and width // RMSNORM_THREADS * BF16_BYTES % 4 == 0  # rmsnorm_hopper.cuh:32-34
    per_thread = (width // RMSNORM_THREADS if even else width) * BF16_BYTES
    if per_thread % 4:
        yield (f"BYTES_PER_THREAD % 4 == 0: width={width}, NUM_THREADS={RMSNORM_THREADS}, "
               f"BYTES_PER_THREAD={per_thread}")


def _check_split(op: Any) -> Iterator[str]:
    head_dim = op.inputs["q"][2]
    if head_dim % SPLIT_HEAD_DIM:
        yield f"HEAD_DIM % {SPLIT_HEAD_DIM} == 0: HEAD_DIM={head_dim}"
    rows, splits = op.inputs["rows"][1], op.outputs["partial"][1]
    if rows % splits:
        yield f"rows.dim(1) % splits == 0: rows.dim(1)={rows}, splits={splits}, remainder={rows % splits}"


CHECKS: dict[str, Callable[[Any], Iterator[str]]] = {
    **{k: _check_linear for k in LINEAR_KERNELS},
    SM90_TASKS["rmsnorm_layer"].register_name: _check_rmsnorm,
    wire.GLUE_KERNELS["attend_split"]: _check_split,
}


def violations(plan: GraphPlan, types: dict[str, int] | None = None) -> list[str]:
    """One line per violated constraint, in plan order: op name#index (layer), task_type, constraint, numbers."""
    types = task_types() if types is None else types
    lines = []
    for op in plan.ops:
        kernel = wire.kernel_of(op)
        check = CHECKS.get(kernel or "")
        if check is None:
            continue
        layer = "-" if op.layer is None else op.layer
        for why in check(op):
            lines.append(f"{op.name}#{op.index} (layer {layer}) task_type={task_type_of(kernel, types)} ({kernel}) "
                         f"{why}")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, help="config.json (default: the H200 fixture of the 2026-10-26 report)")
    p.add_argument("--seq-len", type=int, default=SMOKE_SEQ_LEN)
    p.add_argument("--max-new", type=int, default=SMOKE_MAX_NEW)
    a = p.parse_args(argv)
    cfg = json.loads(a.config.read_text()) if a.config else h200_fixture_config()
    plan = build_v41_graph(cfg, seq_len=a.seq_len, max_new=a.max_new, hc=False)  # the device plan
    lines = violations(plan)
    for line in lines:
        print(line)
    checked = sum(1 for op in plan.ops if wire.kernel_of(op) in CHECKS)
    print(f"preflight: {len(plan.ops)} ops, {checked} checked, {len(lines)} violations", file=sys.stderr)
    return 1 if lines else 0


if __name__ == "__main__":
    raise SystemExit(main())

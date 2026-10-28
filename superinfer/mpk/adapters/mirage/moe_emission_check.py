"""Check MoE task geometry at the emitted CUDA + task-graph boundary, without a device.

    python -m superinfer.mpk.adapters.mirage.moe_emission_check DIR --layout tp --split 1 --rows 6 --width grid

DIR must be a fresh wire --compile-to output (graph-only emission also suffices). Checks every
MoE instance, including draft layers. No native import, source inspection or kernel launch.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def check(directory: Path, layout: str, split: bool, target_rows: int, width: str) -> str:
    source = (directory / "test_rank0.cu").read_text()
    graph = json.loads((directory / "task_graph_rank0.json").read_text())
    variants = {}
    for match in re.finditer(
        r"task_desc->task_type == TASK_V41_MOE_PACKED_SM90 && task_desc->variant_id == (\d+)\)\s*\{"
        r"\s*kernel::(v41_moe_(?:packed|w2_combine)_hopper_impl)<([^>]+)>",
        source,
    ):
        variant = int(match[1])
        args = [x.strip() for x in match[3].split(",")]
        if args.pop(0) != "bfloat16":
            raise ValueError(f"variant {variant}: expected bfloat16")
        values = [int(x) if x not in ("true", "false") else int(x == "true") for x in args]
        if variant in variants:
            raise ValueError(f"duplicate emitted variant {variant}")
        variants[variant] = (match[2], values)
    if not variants:
        raise ValueError("no emitted MoE variants")
    groups = defaultdict(list)
    for task in graph["all_tasks"]:
        if task["task_type"] == 177:
            outputs = task.get("outputs") or []
            if len(outputs) != 1:
                raise ValueError("MoE task needs exactly one output")
            groups[(task["variant_id"], outputs[0]["base_ptr"])].append(task)
    if not groups:
        raise ValueError("no MoE graph tasks")
    used, batches, total, w13_count, split_count = set(), set(), 0, 0, 0
    for (variant, name), tasks in groups.items():
        if variant not in variants:
            raise ValueError(f"{name}: missing emitted variant {variant}")
        kind, params = variants[variant]
        used.add(variant)
        first = tasks[0]
        inputs, output = first["inputs"], first["outputs"][0]
        if len(inputs) not in (5, 8):
            raise ValueError(f"{name}: unexpected input count {len(inputs)}")
        experts, batch = inputs[3]["dims"]
        local = inputs[1]["dims"][0]
        if not name.startswith("p"):
            batches.add(batch)
        topk = output["dims"][1] if len(inputs) == 5 else inputs[4]["dims"][1]
        out_width = output["strides"][-2]
        if layout == "tp" and local != experts:
            raise ValueError(f"{name}: TP holds {local}/{experts} experts")
        if layout == "ep" and local * 4 != experts:
            raise ValueError(f"{name}: EP4 holds {local}/{experts} experts")
        if kind == "v41_moe_packed_hopper_impl":
            if len(inputs) != 5 or len(params) not in (13, 15):
                raise ValueError(f"{name}: unsupported W13 signature {params}")
            params = params + [0] * (15 - len(params))
            b, rows, k, fmt, n, e, top, stride, w13, lo, held, act, aq, fp8, active = params
            expected_stride = min(experts, batch * topk)
            slots = max(1, 128 * experts // (expected_stride * local))
            want = max(8, math.ceil(out_width / slots))
            expected_rows = next(d for d in range(want, out_width + 1) if out_width % d == 0)
            expected_split = int(split and expected_stride > 6 and expected_rows % 32 == 0)
            selected_width = width
            if width == "default":
                selected_width = "grid" if (batch, out_width, expected_stride, expected_rows) == (6, 576, 36, 192) else "whole"
            selected_rows = out_width if expected_split and selected_width == "whole" else expected_rows
            expected = [
                batch,
                selected_rows,
                inputs[0]["dims"][-1],
                1,
                2 * out_width,
                experts,
                topk,
                expected_stride,
                1,
                lo,
                local,
                1,
                0,
                0,
                expected_split,
            ]
            if params != expected:
                raise ValueError(f"{name} variant {variant}: emitted {params}, expected {expected}")
            if inputs[1]["dims"][1] != n or not 0 <= lo <= experts - local:
                raise ValueError(f"{name}: weight shape or expert range mismatch")
            columns = out_width // expected_rows
            expected_pairs = {(x, y) for x in range(expected_stride) for y in range(columns)}
            pairs = [(t["expert_offset"], t["merge_task_offset"]) for t in tasks]
            if len(pairs) != len(expected_pairs) or set(pairs) != expected_pairs:
                raise ValueError(f"{name}: graph grid does not match {expected_stride} x {columns}")
            if active:
                budget = expected_stride if selected_width == "whole" else len(tasks)
                if stride * (out_width // rows) != budget:
                    raise ValueError(f"{name}: split budget differs from selected {width} width")
            for task in tasks:
                view = task["outputs"][0]
                expected_width = out_width if active else rows
                expected_offset = 0 if active else task["merge_task_offset"] * rows * 2
                if view["dims"] != [batch, topk, expected_width] or view["offset"] != expected_offset:
                    raise ValueError(f"{name}: output view does not match emitted ROWS/SPLIT")
            w13_count += 1
            split_count += active
        else:
            if len(inputs) != 8 or len(params) not in (10, 11):
                raise ValueError(f"{name}: unsupported combine signature {params}")
            params = params + [0] * (11 - len(params))
            # Emitted parameters after the type: B,ROWS,K,N,KS,E,TOP,LO,LOCAL,AQ[,FP8].
            expected = [batch, 40, inputs[0]["dims"][-1], out_width, inputs[5]["dims"][-1], experts, topk, params[7], local, 0, 0]
            if params != expected or not 0 <= params[7] <= experts - local:
                raise ValueError(f"{name} variant {variant}: emitted {params}, expected {expected}")
            if len(tasks) != out_width // 40 or {t["expert_offset"] for t in tasks} != set(range(out_width // 40)):
                raise ValueError(f"{name}: combine grid does not cover output")
        total += len(tasks)
    if set(variants) != used or batches != {target_rows} or not w13_count:
        raise ValueError(f"incomplete graph: emitted {set(variants)}, used {used}, target rows {batches}")
    return f"{layout} split={int(split)} width={width} R{target_rows}: {total} tasks, {w13_count} W13 instances ({split_count} split)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=("tp", "ep"), required=True)
    parser.add_argument("--split", type=int, choices=(0, 1), required=True)
    parser.add_argument("--rows", type=int, choices=(1, 5, 6), required=True)
    parser.add_argument("--width", choices=("default", "whole", "grid"), required=True)
    args = parser.parse_args()
    try:
        result = check(args.directory, args.layout, bool(args.split), args.rows, args.width)
    except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration) as exc:
        print(f"MOE-EMISSION-CHECK: FAIL {args.directory}: {exc}")
        return 1
    print(f"MOE-EMISSION-CHECK: PASS {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

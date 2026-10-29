"""Check emitted draft row scopes; optionally replay the emitted final HC task on a GPU.

The device replay uses identical current inputs and different prior output bytes. It
is not a full DSpark acceptance test. --baseline checks graph bytes and every task
body, normalizing only the task-local qo pointer spelling. --non-dspark requires
both the complete emitted source and graph to be byte-identical.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
POINTER = "runtime_config.qo_indptr_buffer"
LOCAL = "task_qo_indptr"
BODY = re.compile(
    r"(?:else )?if \(task_desc->task_type == (\w+) && task_desc->variant_id == (\d+)\) \{\n(.*?)\n  \}",
    re.S,
)


def artifacts(directory: Path) -> tuple[str, str]:
    return (
        (directory / "test_rank0.cu").read_text(),
        (directory / "task_graph_rank0.json").read_text(),
    )


def bodies(source: str) -> dict[tuple[str, int], str]:
    # Only the dispatcher, not the later prefetch dispatcher with the same keys.
    source = source.split("void _execute_task(", 1)[1].split("void _prefetch_task(", 1)[0]
    result = {(name, int(variant)): body for name, variant, body in BODY.findall(source)}
    if not result:
        raise ValueError("no emitted task bodies")
    return result


def check(directory: Path, baseline: Path | None, non_dspark: bool) -> tuple[str, dict, list[int], int]:
    source, graph_text = artifacts(directory)
    if baseline is not None:
        old, old_graph = artifacts(baseline)
        if old_graph != graph_text:
            raise ValueError("graph JSON changed")
        if non_dspark:
            if old != source:
                raise ValueError("non-DSpark emission changed")
            return source, json.loads(graph_text), [], 0
        before, after = bodies(old), bodies(source)
        if before.keys() != after.keys():
            raise ValueError("task variant identities changed")
        for key, body in after.items():
            if body.replace(LOCAL, POINTER) != before[key]:
                raise ValueError(f"non-pointer task body change: {key}")
    elif non_dspark:
        raise ValueError("--non-dspark requires --baseline")
    graph = json.loads(graph_text)
    tasks = graph["all_tasks"]
    match = re.search(r"mpk_draft_row_bits\[(\d+)\] = \{([0-9,]+)\}", source)
    rows = re.search(r"mpk_draft_qo_indptr\[2\] = \{0,(\d+)\}", source)
    if match is None or rows is None:
        raise ValueError("missing emitted draft row metadata")
    words = [int(x) for x in match[2].split(",")]
    k = int(rows[1])
    if k < 1 or len(words) != int(match[1]) or len(words) != (len(tasks) + 31) // 32:
        raise ValueError("invalid row metadata dimensions")
    embedding_rows = {
        view["dims"][0]
        for task in tasks
        for view in task.get("outputs") or []
        if view["base_ptr"].startswith("p2_") and view["base_ptr"].endswith("_embedding_x")
    }
    if embedding_rows != {k}:
        raise ValueError(f"draft rows {k} disagree with draft embedding shape {embedding_rows}")
    expected = []
    actual = [i for i in range(len(words) * 32) if (words[i >> 5] >> (i & 31)) & 1]
    for i, task in enumerate(tasks):
        names = [view["base_ptr"] for view in task.get("outputs") or []]
        if any(name.startswith("p2_") for name in names):
            if not all(name.startswith("p2_") for name in names):
                raise ValueError(f"mixed draft/other outputs at task {i}")
            expected.append(i)
    if not expected or expected != actual:
        raise ValueError("draft bitset does not select exactly all p2 tasks")
    task_bodies = bodies(source)
    if not any(LOCAL in body for body in task_bodies.values()):
        raise ValueError("dispatcher does not consume task-local row metadata")
    if any(POINTER in body for body in task_bodies.values()):
        raise ValueError("a task still reads global target row metadata")
    print(f"DRAFT-ROWS: {len(expected)}/{len(tasks)} tasks use {{0,{k}}}; all others retain target rows")
    if baseline is not None:
        print(f"DRAFT-ROWS: graph bytes identical; {len(task_bodies)} bodies identical after pointer-only normalization")
    return source, graph, words, k


def replay(source: str, graph: dict, words: list[int], k: int, out: Path, arch: str, mutant: bool) -> None:
    import numpy as np
    import torch

    from .hc_device_check import nvcc

    # Torch only supplies host BF16 storage; the checked CUDA harness owns the device.
    compiler = nvcc()
    if compiler is None:
        raise ValueError("device replay requires nvcc")
    # The release-shaped final hidden projection, not an invented task body.
    tasks = graph["all_tasks"]
    selected = [
        (i, task)
        for i, task in enumerate(tasks)
        if any(v["base_ptr"].startswith("p2_") and "hc_pre_apply_x" in v["base_ptr"] for v in task.get("outputs") or [])
    ]
    if len(selected) != k or sorted(t["merge_task_offset"] for _, t in selected) != list(range(k)):
        raise ValueError("replay requires the k row-split final draft HC tasks")
    variants = {t["variant_id"] for _, t in selected}
    if len(variants) != 1:
        raise ValueError("final draft HC tasks have different variants")
    body = bodies(source)[("TASK_V41_HC_PRE_APPLY_SM90", variants.pop())]
    if "v41_hc_pre_apply_hopper_impl<bfloat16, 1, 4, 5120>" not in body:
        raise ValueError("replay requires release HC=4, hidden=5120")
    selected.sort(key=lambda pair: pair[1]["merge_task_offset"])
    template = (HERE / "draft_rows_harness.cu").read_text()
    replacements = {
        "@BODY@": body,
        "@ROWS@": str(k),
        "@BITS@": ",".join(map(str, words)),
        "@POSITIONS@": ",".join(str(i) for i, _ in selected),
        "@SELECTOR@": "target_qo" if mutant else "mpk_task_qo_indptr(pos, bits, draft_qo, target_qo)",
    }
    for key, value in replacements.items():
        template = template.replace(key, value)
    out.mkdir(parents=True, exist_ok=True)
    cu, so = out / "draft_rows.cu", out / "draft_rows.so"
    cu.write_text(template)
    include = HERE / "runtime/include/mirage/persistent_kernel"
    tasks_dir = HERE / "runtime/tasks"
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", f"-arch=sm_{arch}"]
    host = os.environ.get("NVCC_CCBIN") or shutil.which("g++-14")
    if host:
        cmd += ["-ccbin", host]
    cmd += [f"-I{HERE}", f"-I{include}", f"-I{tasks_dir / 'hopper'}", f"-I{tasks_dir / 'common'}", str(cu), "-o", str(so)]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so.resolve()))
    lib.replay.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int]
    lib.replay.restype = ctypes.c_int
    rng = np.random.default_rng(41)
    trunk = torch.from_numpy(rng.normal(size=(k, 4, 5120)).astype(np.float32)).to(torch.bfloat16).contiguous()
    pre = torch.from_numpy(rng.normal(size=(k, 4)).astype(np.float32)).contiguous()
    arrays = {"trunk_bf16": trunk.view(torch.uint16).numpy(), "pre_fp32": pre.numpy()}
    failures = []
    cases = 0
    for live in range(1, k + 2):
        for draft in (False, True):
            results = []
            for poison in (2, -3):
                repeats = []
                for _ in range(2):
                    hidden = torch.full((k, 5120), poison, dtype=torch.bfloat16)
                    rc = lib.replay(
                        ctypes.c_void_p(trunk.data_ptr()),
                        ctypes.c_void_p(pre.data_ptr()),
                        ctypes.c_void_p(hidden.data_ptr()),
                        live,
                        int(draft),
                    )
                    if rc:
                        raise ValueError(f"CUDA replay error {rc}")
                    repeats.append(hidden.view(torch.uint16).numpy().copy())
                if not np.array_equal(*repeats):
                    raise ValueError(f"same-mode repeats differ: live={live} draft={draft}")
                results.append(repeats[0])
            changed = np.flatnonzero(np.any(results[0] != results[1], axis=1)).tolist()
            expected = [] if draft else list(range(min(live, k), k))
            if changed != expected:
                failures.append(f"live={live} draft={draft}: stale rows {changed}, expected {expected}")
            arrays[f"live{live}_draft{int(draft)}_priorA"] = results[0]
            arrays[f"live{live}_draft{int(draft)}_priorB"] = results[1]
            cases += 1
    np.savez(out / "draft-hidden.npz", **arrays)
    if failures:
        raise ValueError("; ".join(failures))
    print(f"DRAFT-ROWS: MEASURED {cases} HC replay cases, sm{arch}, H5120/HC4/k{k}, 2 repeats per poison")
    print("DRAFT-ROWS: isolated emitted HC task/row selector only; full-step acceptance not verified")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="directory containing test_rank0.cu and task_graph_rank0.json")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--non-dspark", action="store_true")
    parser.add_argument("--device", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arch", default="89")
    parser.add_argument("--mutant-runtime-rows", action="store_true")
    args = parser.parse_args()
    try:
        source, graph, words, k = check(args.graph, args.baseline, args.non_dspark)
        if args.device:
            if args.non_dspark or args.out is None:
                raise ValueError("--device needs a DSpark graph and --out")
            replay(source, graph, words, k, args.out, args.arch, args.mutant_runtime_rows)
        elif args.mutant_runtime_rows:
            raise ValueError("--mutant-runtime-rows requires --device")
        print("DRAFT-ROWS: PASS")
        return 0
    except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError) as exc:
        print(f"DRAFT-ROWS: FAIL {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

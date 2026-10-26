#!/usr/bin/env python3
"""Count the fixed smoke's requested bytes on CPU; never report a measured CUDA peak.

Uses the real fixture headers, fused loader layout, packed views, registrars and
native emitter. Untouched CPU buffers carry weight shapes; no CUDA API is mocked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # This audit must neither discover nor initialize a GPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.adapters.mirage.bind import HBM_FRACTION, device_weight_bytes
    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm
    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_scheduler
    from superinfer.mpk.adapters.mirage.single_card import PROTOCOL
    from superinfer.mpk.builders import fixture, packed, weights
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
    from superinfer.mpk.builders.packed_weight import PackedWeight

    cfg = fixture.fixture_config()
    plan = build_v41_graph(cfg, batch=PROTOCOL.batch, seq_len=PROTOCOL.prompt, max_new=PROTOCOL.out)
    pmap = weights.map_parameters(fixture.fixture_index(cfg), plan, packed_weights=True)
    assert not pmap.unmapped_ops
    slots, sizes = weights.fused_layout(pmap)
    buffers = {key: torch.empty(size, dtype=torch.uint8) for key, size in sizes.items()}
    fused = {}
    dtype_bytes = Counter()
    for slot in slots.values():
        dtype_bytes[slot.target if slot.part == "plain" else slot.dtype] += slot.nbytes
    for group, part in sizes:
        if part == "scale":
            continue
        op, key = plan.ops[group[0]], group[1]
        shape = tuple(op.weights[key])
        shape = (op.repeat * shape[0], *shape[1:])
        if part == "codes":
            first = next(n for n, s in slots.items() if s.group == group and s.part == "codes")
            fused[group] = PackedWeight.from_fused(pmap.packed[first].fmt, buffers[(group, "codes")],
                                                   buffers[(group, "scale")], shape)
        else:
            dtype = torch.float32 if key in weights._FP32_WEIGHTS else torch.bfloat16
            fused[group] = buffers[(group, part)].view(dtype).reshape(shape)
    weights._add_computed_weights(plan, pmap, fused)
    length = PROTOCOL.prompt + PROTOCOL.out
    pages = -(-length // wire.PAGE_SIZE)
    meta = wire._meta_tensors(torch, length, pages, "cpu")
    # H200's 132 SM target and its production scheduler rule, with no discovery.
    workers, schedulers = 128, get_scheduler(132, 128)
    params = pkm.PersistentKernel.get_default_init_parameters()
    params.update(mode="offline", num_workers=workers, num_local_schedulers=schedulers,
                  num_remote_schedulers=0, max_seq_length=length, max_num_batched_requests=PROTOCOL.batch,
                  max_num_batched_tokens=1, max_num_pages=pages, page_size=wire.PAGE_SIZE,
                  meta_tensors=meta, target_cc=90)
    pk = pkm.PersistentKernel(**params)
    wiring = wire._Wiring(pk, pkm, torch, plan, fused, meta)
    for op, _, register in wire.resolve(plan):
        register(wiring, op)
    emitted = pk.kn_graph.generate_task_graph(1, 0)
    graph = json.loads(emitted["json_file"])
    source = emitted["cuda_code"]

    # Query the actual runtime ABI with the same SM90/TMA defines as its build.
    runtime = Path(pkm.__file__).parent
    abi_source = '''#include <cuda.h>
#include <iostream>
#include "mirage/persistent_kernel/runtime_header.h"
int main() {
  using namespace mirage::runtime;
  std::cout << "{\\\"TaskDesc\\\":" << sizeof(TaskDesc)
    << ",\\\"EventDesc\\\":" << sizeof(EventDesc)
    << ",\\\"TaskId\\\":" << sizeof(TaskId)
    << ",\\\"EventId\\\":" << sizeof(EventId)
    << ",\\\"EventCounter\\\":" << sizeof(EventCounter)
    << ",\\\"pointer\\\":" << sizeof(void*)
    << ",\\\"int\\\":" << sizeof(int)
    << ",\\\"CUtensorMap\\\":" << sizeof(CUtensorMap) << "}";
}
'''
    nvcc = Path(shutil.which("nvcc") or "/opt/cuda/bin/nvcc").resolve()
    with tempfile.TemporaryDirectory(prefix="smoke-memory-abi-") as temp:
        cpp, exe = Path(temp) / "sizes.cpp", Path(temp) / "sizes"
        cpp.write_text(abi_source)
        command = ["g++", "-std=c++17", "-DMPK_TARGET_CC=90", "-DMPK_ENABLE_TMA",
                   "-DMIRAGE_GRACE_HOPPER", "-DMIRAGE_BACKEND_USE_CUDA",
                   f"-I{nvcc.parent.parent / 'include'}", f"-I{runtime / 'include'}", str(cpp), "-o", str(exe)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        abi = json.loads(subprocess.check_output([str(exe)], text=True))

    # Each generated cudaMalloc belongs to exactly one row in this ledger.
    allocations = {name: int(size) for name, size in re.findall(r"cudaMalloc\(&([\w]+), (\d+)\)", source)}
    allocation_rows = {}
    rows = Counter()
    for name, size in allocations.items():
        if name.endswith("_swa_cache"):
            kind = "KV: sliding windows"
        elif "_kv_compress_kv_cache_c" in name:
            kind = "KV: compressed records"
        elif re.search(r"_index_k_store_k(?:_scale)?$", name):
            kind = "KV: index codes and scales"
        elif "shared_experts_w13_" in name:
            kind = "Workspace: gate/up shuffle copies"
        else:
            kind = "Workspace: activations and scratch"
        rows[kind] += size
        allocation_rows[name] = kind
    rows.update({"Weights: FP4 codes": dtype_bytes["I8"], "Weights: FP8 codes": dtype_bytes["F8_E4M3"],
                 "Weights: fused UE8M0 scale grids": dtype_bytes["F8_E8M0"],
                 "Weights: BF16 fuse slots": dtype_bytes["BF16"], "Weights: F32 fuse slots": dtype_bytes["F32"]})

    # Count storage identities, not tensor views (including old/new meta aliases).
    def storages(tensors: Iterable[Any]) -> dict[int, int]:
        return {t.untyped_storage()._cdata: t.untyped_storage().nbytes() for t in tensors}

    buffer_storage = storages(buffers.values())
    computed = [t for (_, key), t in fused.items() if key in weights.COMPUTED_WEIGHTS]
    rope_storage = storages(computed)
    meta_storage = storages(meta.values())
    known = buffer_storage.keys() | rope_storage.keys() | meta_storage.keys()
    extra = {k: v for k, v in storages(pk._torch_tensor_refs).items() if k not in known}
    expected_scale_rows = sum(t.codes.numel() // packed.BLOCK for t in fused.values()
                              if isinstance(t, PackedWeight) and t.fmt == packed.FP8)
    assert sum(extra.values()) == expected_scale_rows, "unexpected additional attached storage"
    rows["Weights: expanded FP8 row scales (grids retained)"] = sum(extra.values())
    rows["RoPE: computed F32 tables"] = sum(rope_storage.values())
    rows["Metadata: tokens, steps, page indices"] = sum(meta_storage.values())

    nt, ne, nf = (len(graph[k]) for k in ("all_tasks", "all_events", "first_tasks"))
    rows["Runtime: task table"] = nt * abi["TaskDesc"]
    rows["Runtime: events and counters"] = ne * (abi["EventDesc"] + abi["EventCounter"] + abi["int"])
    runtime_source = (runtime / "include/mirage/persistent_kernel/persistent_kernel.cuh").read_text()
    qw = int(re.search(r"per_worker_queue_len = (\d+)", runtime_source)[1])
    qs = int(re.search(r"per_sched_queue_len = (\d+)", runtime_source)[1])
    rows["Runtime: worker/scheduler queues and pointers"] = (
        workers * 2 * (qw * abi["TaskId"] + abi["pointer"] + abi["TaskId"])
        + (schedulers + 1) * (qs * abi["EventId"] + abi["pointer"] + 2 * abi["EventId"]))
    rows["Runtime: request/page queues and first tasks"] = (
        (PROTOCOL.batch + 1 + 1 + pages + 1 + 1) * abi["int"] + nf * abi["TaskId"])
    header = (runtime / "include/mirage/persistent_kernel/runtime_header.h").read_text()
    task_names = {int(v): k for k, v in re.findall(r"\b(TASK_\w+)\s*=\s*(\d+)", header)}
    task_counts = Counter(task_names[t["task_type"]] for t in graph["all_tasks"])
    # The emitted packed SM90 tasks use no TMA. Its only TMA cases here are
    # swapAB linears; tma.cuh's first case block allocates once per operand.
    tma_source = (runtime / "include/mirage/persistent_kernel/tma.cuh").read_text()
    tma_body = tma_source[tma_source.index("__host__ inline void create_tma_desc_by_task("):]
    tma_cases = {}
    for labels, body in re.findall(r"((?:\s*case TASK_\w+:)+)\s*\{(.*?)\n    \}", tma_body, re.S):
        tma_cases.update(dict.fromkeys(re.findall(r"TASK_\w+", labels), body))
    tma_count = 0
    for task in graph["all_tasks"]:
        body = tma_cases.get(task_names[task["task_type"]], "")
        if "create_tma_desc_for_tensor" not in body:
            continue
        assert "param_id < task_desc.num_inputs + task_desc.num_outputs" in body, "new TMA case needs accounting"
        tma_count += len(task["inputs"]) + len(task["outputs"])
    rows["Runtime: TMA descriptors"] = tma_count * abi["CUtensorMap"]
    fifo = re.search(r"cudaLimitPrintfFifoSize, (\d+) \* (\d+) \* (\d+)", runtime_source)
    rows["Runtime: requested CUDA printf FIFO"] = int(fifo[1]) * int(fifo[2]) * int(fifo[3])
    assert sum(buffer_storage.values()) == sum(sizes.values()) == sum(dtype_bytes.values())
    assert not torch.cuda.is_initialized()
    total = sum(rows.values())
    budget = round(HBM_FRACTION * 141 * 10**9)
    result = {"protocol": vars(PROTOCOL), "fixture_config": cfg, "plan_ops": len(plan.ops),
              "slots": len(slots), "fuse_buffers": len(sizes), "generated_allocations": len(allocations),
              "generated_bytes": sum(allocations.values()), "runtime_abi": abi, "task_counts": dict(task_counts),
              "tasks": nt, "events": ne, "first_tasks": nf, "tma_descriptors": tma_count,
              "workers": workers, "schedulers": schedulers, "rows_bytes": dict(rows),
              "static_requested_bytes": total, "budget_bytes": budget, "static_headroom_bytes": budget - total,
              "device_weight_bytes_helper": device_weight_bytes(plan, pmap),
              "cuda_context_and_modules_bytes": None, "allocator_and_driver_overhead_bytes": None,
              "measured_peak_bytes": None, "cuda_initialized": torch.cuda.is_initialized(),
              "native_source_sha256": hashlib.sha256(source.encode()).hexdigest()}
    result["source_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), Path(weights.__file__), Path(fixture.__file__), Path(wire.__file__),
        runtime / "persistent_kernel.py", runtime / "include/mirage/persistent_kernel/runtime_header.h",
        runtime / "include/mirage/persistent_kernel/persistent_kernel.cuh",
        runtime / "include/mirage/persistent_kernel/tma.cuh")}
    result["torch_version"] = torch.__version__
    result["cuda_sdk_version"] = torch.version.cuda
    result["git_revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.out / "fuse-buffers.tsv").open("w") as out:
        out.write("op\tname\tweight\tpart\tbytes\n")
        for ((index, key), part), size in sizes.items():
            out.write(f"{index}\t{plan.ops[index].name}\t{key}\t{part}\t{size}\n")
    with (args.out / "native-allocations.tsv").open("w") as out:
        out.write("name\tcomponent\tbytes\n")
        for name, size in allocations.items():
            out.write(f"{name}\t{allocation_rows[name]}\t{size}\n")
    print("| Component | Bytes | GB (decimal) |")
    print("|---|---:|---:|")
    for name, size in rows.items():
        print(f"| {name} | {size:,} | {size / 1e9:.9f} |")
    print(f"| **Static requested total** | **{total:,}** | **{total / 1e9:.9f}** |")
    print("| CUDA context, modules and other driver state | unmeasured | unmeasured |")
    print("| Allocator reserve, fragmentation and allocation rounding | unmeasured | unmeasured |")
    print(f"| **Complete peak** | **{total:,} + unknown** | **{total / 1e9:.9f} + unknown** |")
    print(f"| Budget | {budget:,} | {budget / 1e9:.9f} |")
    print(f"| Headroom for unmeasured terms | {budget - total:,} | {(budget - total) / 1e9:.9f} |")
    print(f"CUDA initialized: {torch.cuda.is_initialized()}; {nt} native tasks, {ne} events; "
          f"{len(sizes)} fused buffers; {len(allocations)} generated allocations")


if __name__ == "__main__":
    main()

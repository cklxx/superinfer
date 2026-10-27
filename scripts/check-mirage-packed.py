"""Exercise packed fixture dispatch through the installed native core, without a GPU.

From the repo root: "$PY" - --dry-run < scripts/check-mirage-packed.py
Add --output-dir DIR to retain CUDA/JSON, --fixture DIR|CONFIG for a specific
fixture, or --compile-only to also build an SM90a launcher (never load/launch).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sysconfig
from collections import Counter
from pathlib import Path

import torch

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm
from superinfer.mpk.builders import fixture, weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

PACKED_CALLS = {176: "v41_linear_packed_hopper_impl", 177: "v41_moe_packed_hopper_impl"}


def emit(config: dict):
    plan = build_v41_graph(config, seq_len=2048, max_new=256, argmax_tasks=1)
    index = fixture.fixture_index(config)
    pmap = weights.map_parameters(index, plan)
    length, pages = 2304, 36
    meta = {key: torch.empty((1, length if key == "tokens" else 1), dtype=torch.int64, device="meta")
            for key in ("tokens", "input_tokens", "output_tokens")}
    for key, size in {"qo_indptr_buffer": 2, "paged_kv_indptr_buffer_0": 2,
                      "paged_kv_indices_buffer_0": pages, "paged_kv_indices_snapshot_0": pages,
                      "paged_kv_last_page_len_buffer_0": 1, "num_new_tokens": 1, "prompt_lengths": 1}.items():
        meta[key] = torch.empty(size, dtype=torch.int32, device="meta")
    params = pkm.PersistentKernel.get_default_init_parameters()
    params.update(meta_tensors=meta, target_cc=90, max_seq_length=length, max_num_pages=pages,
                  page_size=wire.PAGE_SIZE)
    pk = pkm.PersistentKernel(**params)
    # Production placeholder construction and registrars, with shapes/dtypes
    # from the fixture header index. No checkpoint values or device allocation.
    with torch.device("meta"):
        fused = wire._placeholder_weights(torch, plan, pmap)
        wiring = wire._Wiring(pk, pkm, torch, plan, fused, meta)
        for op, _, register in wire.resolve(plan):
            register(wiring, op)
    graph = pk.kn_graph.generate_task_graph(1, 0)
    source = graph["cuda_code"]
    counts = Counter(t["task_type"] for t in json.loads(graph["json_file"])["all_tasks"])
    for task, symbol in PACKED_CALLS.items():
        if not counts[task] or f"kernel::{symbol}<" not in source:
            raise RuntimeError(f"packed fixture failed to emit task {task}: kernel::{symbol}<")
    if "asm volatile(\"trap;\")" in source:
        raise RuntimeError("packed fixture emitted a build-only trap task")
    print(f"native codegen emitted {' '.join(PACKED_CALLS.values())}; "
          f"{len(plan.ops)} fixture ops, packed tasks {counts[176]} linear / {counts[177]} MoE "
          "(meta tensors, target_cc=90)")
    return pk, graph


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="emit CUDA/JSON only (the default); no GPU")
    parser.add_argument("--fixture", type=Path, help="fixture directory or config.json; reads headers only")
    parser.add_argument("--output-dir", type=Path, help="save test_rank0.cu and task_graph_rank0.json")
    parser.add_argument("--compile-only", action="store_true", help="also compile the emitted SM90a launcher")
    args = parser.parse_args()
    if args.dry_run and args.compile_only:
        parser.error("--dry-run and --compile-only are mutually exclusive")
    if args.compile_only and args.output_dir is None:
        parser.error("--compile-only requires --output-dir")
    config_path = args.fixture / "config.json" if args.fixture and args.fixture.is_dir() else args.fixture
    config = json.loads(config_path.read_text()) if config_path else fixture.fixture_config()
    pk, graph = emit(config)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        source = args.output_dir / "test_rank0.cu"
        source.write_text(graph["cuda_code"] + pkm.HARD_CODE)
        (args.output_dir / "task_graph_rank0.json").write_text(graph["json_file"])
        if args.compile_only:
            import shutil

            nvcc = shutil.which("nvcc")
            if nvcc is None:
                raise RuntimeError("--compile-only requires nvcc on PATH")
            runtime_root, include_path, deps_path = pkm.get_key_paths()
            launcher = args.output_dir / ("mpk_launcher_rank0" + sysconfig.get_config_var("EXT_SUFFIX"))
            cmd = pkm.get_compile_command(
                mpk=pk, target_cc=90, cc=nvcc, file_name=str(source),
                py_include_dir=sysconfig.get_path("include"), mirage_home_path=runtime_root,
                mirage_inc_path=include_path, mirage_deps_path=deps_path,
                nvshmem_inc_path=None, nvshmem_lib_path=None, mpi_inc_path=None, mpi_lib_path=None,
                py_so_path=str(launcher), profiling=False, use_nvshmem=False,
                num_workers=pk.num_workers, num_local_schedulers=pk.num_local_schedulers,
                num_remote_schedulers=pk.num_remote_schedulers, use_cutlass_kernel=pk.use_cutlass_kernel,
                test_mode=pk.test_mode)
            subprocess.run(cmd, check=True)
            print(f"COMPILE-ONLY PASS: {launcher} ({launcher.stat().st_size} bytes; never loaded or launched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

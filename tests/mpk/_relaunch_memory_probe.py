"""GPU-ONLY probe for test_relaunch_memory.py: device memory across WiredKernel launches in one process.

Usage: python _relaunch_memory_probe.py WORKDIR [--load-fixture EXPERTS [--old]] (the load mode: `load_fixture`).
Without --load-fixture, prints one JSON object per line:
  {"event": "compiled", "generated_bytes": B, "used": U}    after wire_plan (nvcc + the first init_func)
  {"event": "launch", "i": i, "used": U}                    after each of three generate() calls
  {"event": "init_func", "i": i, "used": U}                 after each of two extra init_func calls (the old re-init)

`used` is cudaMemGetInfo total - free: every cudaMalloc the generated launcher makes, which bypasses torch's
allocator. `generated_bytes` sums the cudaMalloc sizes of the generated _init_persistent_kernel source.

The plan is the tiny packed V4.1 synthetic, compiled for sm_90a with the device properties stubbed to sm_90 (the
plan's Hopper tasks have no SM89 build). On an SM89 card the launcher loads and every host-side CUDA call runs (each
init_func and init_request_func and their allocations, the launch's stream and event calls), but no kernel image
exists for the device, so the persistent kernel's tasks do not execute. On an SM90 card the same probe runs them.
"""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path


def main(work: Path) -> None:
    import torch

    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.builders import weights
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

    real = torch.cuda.get_device_properties(0)
    if real.major < 9:  # stub sm_90 so PersistentKernel targets the plan's Hopper tasks; keep the real SM count
        props = types.SimpleNamespace(major=9, minor=0, multi_processor_count=real.multi_processor_count,
                                      name=f"{real.name} as sm_90", total_memory=real.total_memory)
        torch.cuda.get_device_properties = lambda *a, **k: props

    # tiny, but the release attention widths: v41_sparse_mla_hopper.cuh asserts head_dim % 256 == 0
    root = weights.write_synthetic(work / "DeepSeek-V4.1-Flash", layers=2, tiny=True, quant="packed",
                                   widths={"head_dim": 512, "qk_rope_head_dim": 64})
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=16, max_new=16)
    rt = bind_runtime(plan, device="mirage", max_batch_size=1, max_model_len=32,
                      weights=weights.map_parameters(index, plan, packed_weights=True), config=index.config)
    load_checkpoint(root, rt.load_weight)

    def used() -> int:
        free, total = torch.cuda.mem_get_info(0)
        return int(total - free)

    def emit(**row: object) -> None:
        print(json.dumps(row), flush=True)

    wired = rt.kernel()  # fuse, register, nvcc, load, and the one init_func
    torch.cuda.synchronize()
    source = next(p for name in ("test_rank0.cu", "test.cu") if (p := Path(wired.output_dir) / name).is_file())
    generated = sum(int(n) for n in re.findall(r"cudaMalloc\(&\w+, (\d+)\)", source.read_text()))
    emit(event="compiled", generated_bytes=generated, used=used())
    prompt = [1, 2, 3, 4]
    for i in range(3):
        wired.generate(prompt)
        torch.cuda.synchronize()
        emit(event="launch", i=i, used=used(), launches=wired.launches)
    pk = wired.pk  # the re-init the launches used to run, for the before/after evidence
    order = ["step", "tokens", "input_tokens", "output_tokens", "num_new_tokens", "prompt_lengths",
             "qo_indptr_buffer"]
    for g in range(len(pk.kv_groups)):
        order += [f"paged_kv_indptr_buffer_{g}", f"paged_kv_indices_buffer_{g}",
                  f"paged_kv_last_page_len_buffer_{g}", f"paged_kv_indices_snapshot_{g}"]
    for i in range(2):
        pk.init_func([pk.meta_tensors[k].data_ptr() for k in order], 0, pk.mpi_rank, pk.num_workers,
                     pk.num_local_schedulers, pk.num_remote_schedulers, pk.max_seq_length, pk.total_num_requests,
                     pk.eos_token_id, pk.allocate_nvshmem_teams, list(pk._model_tensors),
                     [t.data_ptr() for t in pk._model_tensors.values()],
                     str(Path(wired.output_dir) / f"task_graph_rank{pk.mpi_rank}.json"),
                     [g.block_size for g in pk.kv_groups], [g.window_size for g in pk.kv_groups])
        torch.cuda.synchronize()
        emit(event="init_func", i=i, used=used())


def load_fixture(work: Path, experts: int, old: bool) -> None:
    """The G3 fixture (release widths and dtypes, `experts` routed experts per layer instead of 384) bound on the
    local card at the protocol's 2048 + 256, loaded and compiled (no launch). Prints:
      {"event": "loaded", ...}     after load_checkpoint: device bytes in use, torch reserved/allocated, the plan's
                                   device weight bytes, and torch's peak reserved so far
      {"event": "fused", ...}      the plan weights built from the buffers, FP8 row scales expanded (the wiring's
                                   operands), RoPE tables: what fusion holds
      {"event": "compiled", ...}   after registration, nvcc and init_func (or "compile_refused" with the reason)
    `old`: the path before FusedLoader, for comparison: every tensor uploaded on its own, then weights.fuse_weights."""
    import torch

    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
    from superinfer.mpk.builders import fixture, weights
    from superinfer.mpk.builders.bind import bind_runtime
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

    real = torch.cuda.get_device_properties(0)
    if real.major < 9:
        props = types.SimpleNamespace(major=9, minor=0, multi_processor_count=real.multi_processor_count,
                                      name=f"{real.name} as sm_90", total_memory=real.total_memory)
        torch.cuda.get_device_properties = lambda *a, **k: props
    root = work / f"fixture-{experts}"
    if not (root / "config.json").exists():
        fixture.write_fixture(root, experts=experts)
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=2048, max_new=256)
    pmap = weights.map_parameters(index, plan)
    rt = bind_runtime(plan, device="mirage", max_batch_size=1, max_model_len=2048 + 256, weights=pmap,
                      config=index.config)

    def used() -> int:
        free, total = torch.cuda.mem_get_info(0)
        return int(total - free)

    def emit(event: str, **row: object) -> None:
        print(json.dumps({"event": event, "experts": experts, "old": old, "used": used(),
                          "torch_reserved": torch.cuda.memory_reserved(0),
                          "torch_allocated": torch.cuda.memory_allocated(0),
                          "torch_peak_reserved": torch.cuda.max_memory_reserved(0), **row}), flush=True)

    torch.cuda.synchronize()
    emit("before_load", weight_bytes=device_weight_bytes(plan, pmap))
    if old:
        dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.uint8, "I8": torch.uint8,
                  "F8_E8M0": torch.uint8}
        tensors = {}

        def upload(name: str, dtype: str, shape: tuple[int, ...], data: memoryview) -> None:
            if name in pmap.entries or name in pmap.scale_of:
                tensors[name] = torch.frombuffer(data, dtype=dtypes[dtype]).reshape(shape).to("cuda:0")

        load_checkpoint(root, upload)
        fused = wire.fuse_weights(plan, pmap, tensors)
        torch.cuda.synchronize()
        emit("loaded", weight_bytes=device_weight_bytes(plan, pmap), fused=len(fused))
        return
    load_checkpoint(root, rt.load_weight)
    torch.cuda.synchronize()
    buffers = sum(rt._loader.sizes.values())
    emit("loaded", weight_bytes=device_weight_bytes(plan, pmap), buffer_bytes=buffers)
    # fusion as the wiring sees it: the plan weights (views of the buffers), the RoPE tables, and every packed
    # weight's row scales (FP8's 32x32 grid expanded per row, the scale operand `_Wiring.packed` attaches)
    fused = wire.fuse_loaded(plan, pmap, rt._loader.buffers, rt._loader.written)
    operands = [w.row_scales() for w in fused.values() if hasattr(w, "row_scales")]
    torch.cuda.synchronize()
    emit("fused", weight_bytes=device_weight_bytes(plan, pmap), buffer_bytes=buffers, scale_operands=len(operands))
    del fused, operands
    try:
        wired = rt.kernel()
    except wire.WiringError as exc:  # e.g. 2 experts: a 2-column router linear has no task split
        emit("compile_refused", reason=str(exc))
        return
    torch.cuda.synchronize()
    source = next(p for name in ("test_rank0.cu", "test.cu") if (p := Path(wired.output_dir) / name).is_file())
    generated = sum(int(n) for n in re.findall(r"cudaMalloc\(&\w+, (\d+)\)", source.read_text()))
    emit("compiled", generated_bytes=generated)


if __name__ == "__main__":
    if "--load-fixture" in sys.argv:
        at = sys.argv.index("--load-fixture")
        load_fixture(Path(sys.argv[1]), int(sys.argv[at + 1]), "--old" in sys.argv)
    else:
        main(Path(sys.argv[1]))

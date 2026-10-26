"""GPU-ONLY probe for test_relaunch_memory.py: device memory across WiredKernel launches in one process.

Usage: python _relaunch_memory_probe.py WORKDIR. Prints one JSON object per line:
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


if __name__ == "__main__":
    main(Path(sys.argv[1]))

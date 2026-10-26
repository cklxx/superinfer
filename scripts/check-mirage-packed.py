"""Emit both packed tasks through the installed native core, on meta tensors only.

Run from the repo root with the node Python: "$PY" - < scripts/check-mirage-packed.py
No CUDA discovery, device allocation, compilation or launch is needed.
"""

import torch

from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm

meta = {key: torch.empty((1, 1), dtype=torch.int64, device="meta")
        for key in ("tokens", "input_tokens", "output_tokens")}
for key, size in {"qo_indptr_buffer": 2, "paged_kv_indptr_buffer_0": 2,
                  "paged_kv_indices_buffer_0": 1, "paged_kv_indices_snapshot_0": 1,
                  "paged_kv_last_page_len_buffer_0": 1, "num_new_tokens": 1, "prompt_lengths": 1}.items():
    meta[key] = torch.empty(size, dtype=torch.int32, device="meta")
params = pkm.PersistentKernel.get_default_init_parameters()
params.update(meta_tensors=meta, target_cc=90)
pk = pkm.PersistentKernel(**params)


def attach(name, shape, dtype):
    return pk.attach_input(torch.empty(shape, dtype=dtype, device="meta"), name)


x = attach("x", (1, 32), torch.bfloat16)
pk.v41_linear_packed_layer(
    input=x, weight=attach("linear_codes", (8, 32), torch.uint8),
    scale=attach("linear_scale", (8, 1), torch.uint8),
    output=pk.new_tensor(dims=(1, 8), dtype=pkm.bfloat16, name="linear_out"),
    grid_dim=(1, 1, 1), block_dim=(128, 1, 1), fmt="fp8")
pk.v41_moe_packed_layer(
    input=x, weight=attach("moe_codes", (2, 8, 16), torch.uint8),
    scale=attach("moe_scale", (2, 8, 1), torch.uint8),
    moe_routing_indices=attach("routing", (2, 1), torch.int32),
    moe_mask=attach("mask", (3,), torch.int32),
    output=pk.new_tensor(dims=(1, 1, 8), dtype=pkm.bfloat16, name="moe_out"),
    grid_dim=(1, 1, 1), block_dim=(128, 1, 1), fmt="fp4", w13=True)
code = pk.kn_graph.generate_task_graph(1, 0)["cuda_code"]
symbols = ("v41_linear_packed_hopper_impl", "v41_moe_packed_hopper_impl")
missing = [symbol for symbol in symbols if f"kernel::{symbol}<" not in code]
if missing:
    raise SystemExit(f"missing emitted codegen symbol(s): {', '.join(missing)}")
print(f"native codegen emitted {' '.join(symbols)} (meta tensors, target_cc=90)")

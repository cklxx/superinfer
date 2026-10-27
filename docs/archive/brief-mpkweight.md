# Brief — load the V4.1 checkpoint into the plan's parameters (worker MPKWEIGHT)

Deliver `superinfer/mpk/builders/weights.py`:

1. `open_checkpoint(path) -> CheckpointIndex`: reads `config.json`, indexes every `*.safetensors` shard without loading
   tensors, and exposes `shards`, `dtype`, `total_bytes`, `tensor_names(prefix)`.
2. `map_parameters(index, plan) -> ParameterMap`: for each op in the GraphPlan that owns weights, find the checkpoint
   tensors by the V4.1 naming scheme (MLA `kv_a_proj_with_mqa`, `q_b_proj`, `o_proj`; MoE `experts.<i>.w1/w2/w3`;
   router `gate.weight`; norms) and record the mapping. Unmapped ops are listed, never silently skipped.
3. `load_shard(index, shard, device="cpu") -> dict[str, np.ndarray]` for one shard at a time, so a 1103 GB model never has
   to fit twice. On CPU return numpy; on CUDA hand back torch tensors without copying twice.
4. Errors name the missing piece: absent shard, unmapped op, dtype mismatch.

Also write `docs/checkpoint-v41.md`: the tensor-name scheme, the expected shard count and total bytes for
DeepSeek-V4.1-Flash, and the exact `hf download` command with the domestic mirror first.

Tests, black box, at most three, buildable on CPU from a tiny synthetic checkpoint you create in a tmp dir inside the test:
index sees two shards; the parameter map covers the MLA and MoE ops; an absent shard raises with its name in the message.

Rules: no network in tests. Do not edit `deepinfer/` or `superinfer/mpk/runtime/`. Branch `mpk-weight`. Commit small.
Do not push, do not merge.

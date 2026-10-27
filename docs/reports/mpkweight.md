# MPKWEIGHT — summary

Branch `mpk-weight`, from `6fdaabd`. Nothing pushed or merged. Brief: `docs/archive/brief-mpkweight.md`. Where the brief
and the lead's interface section (`docs/mpk-v41-run.md` §10 I-2, on branch `lead3`) disagree, the lead's section
was followed, as the lead instructed during the run.

## Delivered

- `superinfer/mpk/builders/weights.py` contains:
  - `open_checkpoint(path) -> CheckpointIndex`, with `.shards: list[str]`, `.dtype`, `.total_bytes` and
    `.tensor_names(prefix)`. It reads `config.json` and the shard headers only.
  - `map_parameters(index, plan) -> ParameterMap`, with `.entries {tensor: (op_index, weight_key)}`,
    `.unmapped_ops` and `.unused_tensors`, plus `.reasons`, `.covers(op_index)` and `.require_complete()`.
  - `load_shard(index, shard, device="cpu")`. On CPU it returns zero-copy read-only numpy views; on CUDA, one copy
    per tensor. It is for inspection and tests only, and serving stays on `_safetensors.load_checkpoint`.
  - `python -m superinfer.mpk.builders.weights --synthetic DIR [--layers 2 --experts 8 --seed 0]`, which writes a
    BF16 checkpoint with the released names plus a `tokenizer.json`.
- Errors name the missing piece. `MissingShardError` names the shard path and the count missing. `UnmappedOpError`
  names the op, its weight key and the absent tensor. `DtypeMismatchError` names the tensor, its checkpoint dtype
  and the plan dtype.
- `docs/checkpoint-v41.md` covers the name scheme, the shard count and bytes with their source, the on-disk vs
  BF16 sizes, the synthetic checkpoint, and the mirror-first `hf download`.
- `tests/mpk/test_v41_weights.py` has 3 CPU black-box tests: the index sees two shards and the map reports FP8
  against BF16; the synthetic checkpoint maps every MLA and MoE op with empty `unmapped_ops`; an absent shard is
  named.

## Decisions

1. **The name scheme is the release's, not the brief's.** The brief named `kv_a_proj_with_mqa`, `q_b_proj` and
   `o_proj`, which are DeepSeek-V3 HF names. The real index (`layers.{L}.attn.wq_a/wq_b/wkv/wo_a/wo_b`,
   `ffn.experts.{e}.w1/w2/w3`, `embed.weight`, `head.weight`) and `deepinfer/hugging_face/names.py` use V4.1's own
   names. The V3 names are kept as aliases.
2. **The real checkpoint is reported, not mapped silently.** It is FP8 and FP4 with UE8M0 scales, and
   `map_parameters` raises `DtypeMismatchError` on it (lead's instruction). F32 storage, such as `gate.bias`, is
   accepted as wider than the plan.
3. **The synthetic checkpoint keeps the real hidden size and vocab.** The lead's rule was "only layers and experts
   reduced". Tensors over 1 MiB are file holes: 4.44 GB of payload, about 4 MB on disk, about 2 s to write.

## Numbers

- Real checkpoint, `DeepSeek-V4.1-Flash-1017` @ `1bae0e10…`: **48 shards, 510,286,023,000 bytes, 96,085 tensors**.
  Source: `model.safetensors.index.json` (`metadata.total_size`, `weight_map`), fetched from hf-mirror.com on
  2026-10-25, sha256 `74b0686a…`.
- BF16 plan: 1,102,929,899,520 bytes, or 1,131,399,686,400 with MTP.
- Mapping rules against the real names: the default plan has 0 unmapped ops; with MTP, 11 are unmapped.
- `.venv/bin/python -m pytest -q tests` gives **69 passed, 21 skipped**. The baseline was 66 passed and 21 skipped.

## Device-only (not run here)

- `load_shard(..., device="cuda")` was never executed on a GPU. The command to exercise it on the node is:
  `CUDA_VISIBLE_DEVICES=0 $PY -c "from superinfer.mpk.builders.weights import open_checkpoint as o, load_shard as l; i=o('$M'); t=l(i, i.shards[1], 'cuda'); print(len(t), next(iter(t.values())).device)"`.
- `open_checkpoint($M)` on the real 48 shards should print `48 510286023000`; the command is in
  `docs/checkpoint-v41.md`.

## Open for others

- MPKBIND: in step 4 of the engine order, the real checkpoint stops with `DtypeMismatchError`. It does not reach the
  `unmapped_ops` check. A real-checkpoint run needs a dequantizing load path or FP8/FP4 SM90 tasks.
- MPKBIND: the synthetic checkpoint's `embed.weight` and `head.weight` are 1.3 GB each. They cost nothing on disk,
  but a `load_weight` that copies them allocates 2.6 GB. `unused_tensors` (`hc_*`, `attn_sink`, `kv_norm` on the
  sparse path, `gate.bias_vl`) reach `load_weight` through the streamer and must be skipped, not raised on.

## Follow-up after the lead3 merge (tokenizer)

`--engine mpk` loads the V4.1 tokenizer through `deepinfer_adapter.load_tokenizer`, which applies the release fixups.
The synthetic tokenizer failed there because `LlamaTokenizerFast` added a default `<unk>`, making `len` 129281.
`tokenizer_config.json` now sets `unk_token: null`. The 21 multimodal spans land at 129280..129300, and the synthetic
test asserts the load. With the lead's repro command (`SUPERINFER_MPK_RUNTIME=fake ... --engine mpk --model <synthetic>`),
the tokenizer stage passes. Startup then stops in MPKBIND's `bind.py` `load_weight`:
`KeyError: ... layers.0.attn.kv_norm.weight is not in the parameter map`. That tensor is in `unused_tensors`.
On lead3 + this fix, `pytest -q tests` gives 67 passed, 5 failed and 21 skipped. The 5 failures (`test_bind.py` ×3,
`test_serve_path.py` ×2) are identical on lead3 `3823a82` without this change.

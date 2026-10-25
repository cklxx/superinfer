# Brief — V4.1 builder for MPK (worker V41BUILD)

Goal: make it possible to build a Mirage persistent-kernel graph for **DeepSeek-V4.1-Flash decode, batch 1**, so that later a single command can run that graph on one H200 and emit tokens.

Why: MPK today runs only Qwen3. Mirage ships `demo/deepseek_v3/demo.py` (975 lines) and two builder packages
(`python/mirage/mpk/models/glm4_moe/builder.py`, `models/inkling/builder.py`). No V4.1 builder exists.

Read first, in this order:
1. `tests/server/models/checkpoints/deepseek_v4_1/config.json` — the only authority on shapes.
2. `third_party/mirage_mpk/python/mirage/mpk/models/glm4_moe/builder.py` — the builder shape to follow.
3. `third_party/mirage_mpk/python/mirage/mpk/persistent_kernel.py` — `target_cc == 90` picks `compute_90a`.
4. `docs/vocabulary.md` — terminology. `role` means one row in `deepinfer/kernels.toml`.

Deliverable: `third_party/mirage_mpk/builders/deepseek_v4_1.py`

- Signature: `build_v41_graph(cfg: dict, *, batch: int = 1, seq_len: int, max_new: int, dtype: str = "bf16", device: str = "cpu") -> GraphPlan`
- Every dimension read from the config dict, never hardcoded: hidden size, layer count, MLA dims (`qk_nope_head_dim`,
  `qk_rope_head_dim`, `kv_lora_rank`, `v_head_dim`), MoE (`n_routed_experts`, `num_experts_per_tok`, `moe_intermediate_size`),
  dense/MoE layer split, `num_nextn_predict_layers`.
- Emit the full decode token path once per layer: embedding → norm → MLA q/kv projections → paged attention →
  o_proj → residual → norm → router → top-k experts → expert MLP → combine → residual.
- MTP draft heads: build them behind a flag `include_mtp: bool = False`, default off. They are not part of the first run.
- The sparse indexer (DSA top-k) is **out of scope here**; worker V41INDEX owns it. Import its entry point if it exists,
  otherwise take a `attention_impl` callable parameter and default to the dense path.
- `GraphPlan` must be a plain dataclass: ordered list of ops, per-op kernel name, shapes, dtype, param bytes, peak activation
  bytes estimate, and the kernel names it resolved. No CUDA calls at build time.

Acceptance, all runnable without a GPU:

```sh
# 1. the graph builds and prints a plan
.venv/bin/python -m third_party.mirage_mpk.builders.deepseek_v4_1 \
  --config tests/server/models/checkpoints/deepseek_v4_1/config.json --seq-len 2048 --max-new 256 --print-plan
# 2. tests derive expectations from the config, not from constants
.venv/bin/python -m pytest -q tests/mpk/test_v41_builder.py
# 3. every op name it emits exists in the vendored Mirage task headers
.venv/bin/python -m pytest -q tests/mpk/test_v41_kernel_names.py
```

Rules:
- Do not edit `deepinfer/`. If you need a change there, write it in `docs/CHANGE-REQUESTS.md` with file:line.
- No test may hardcode a kernel name or a shape that the config already states.
- Commit on branch `v41-builder`, small commits, message names the piece you decided.
- Do not push, do not merge.
- GPU-only steps: write them as a documented command in `docs/mpk-v41-run.md` and mark tests `@pytest.mark.gpu`.
